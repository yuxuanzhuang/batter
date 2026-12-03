from __future__ import annotations

from pathlib import Path
from typing import Iterable, List
import re

from loguru import logger

from batter.config.simulation import SimulationConfig
from batter._internal.ops.helpers import rewrite_prmtop_reference
from batter.utils.components import COMPONENTS_DICT
from batter.utils.slurm_templates import render_slurm_with_header_body, render_slurm_body

# Amber gates MBAR collection with mod(nstep + 1, bar_intervall), and PMEMD
# resets nstep at each REMD exchange block. Keep this no larger than the
# default REMD nstlim so each block can emit MBAR samples.
BAR_INTERVAL_DEFAULT = 1000
REMD_DUMPFREQ_MAX = 1000


def _prefix_path(value: str, prefix: str) -> str:
    """
    Prefix ``value`` with ``prefix`` unless it is already absolute or prefixed.
    """
    clean = value.strip()
    if not clean:
        return clean
    if clean.startswith(("/", "./", "../", f"{prefix}/")):
        return clean
    return f"{prefix}/{clean}"


def _rewrite_path_line(line: str, key: str, prefix: str) -> tuple[str, bool]:
    """
    Rewrite file path parameters (cv_file/output_file/DISANG) to live under ``prefix``.
    """
    lower = line.lower()
    if key not in lower:
        return line, False

    before, sep, after = line.partition("=")
    if not sep:
        return line, False

    leading_space = " " if after.startswith(" ") else ""
    tail = after.strip()
    suffix = "," if tail.endswith(",") else ""
    raw_value = tail.rstrip(",").strip()
    quoted = raw_value.startswith("'") or raw_value.startswith('"')
    value = raw_value.strip("'\"")

    new_value = _prefix_path(value, prefix)
    if new_value == value:
        return line, False

    val_text = f"'{new_value}'" if quoted else new_value
    new_line = f"{before}{sep}{leading_space}{val_text}{suffix}\n"
    return new_line, True


def _inject_numexchg(
    lines: List[str], numexchg: int | None, bar_interval: int
) -> tuple[List[str], bool]:
    """
    Insert numexchg/bar_intervall into the &cntrl block if missing.
    """
    if numexchg is None:
        return lines, False
    out: List[str] = []
    in_cntrl = False
    found_numexchg = False
    found_bar_interval = False
    changed = False
    num_val = numexchg

    for line in lines:
        lower = line.lower().strip()
        if lower.startswith("&cntrl"):
            in_cntrl = True
        if "numexchg" in lower:
            found_numexchg = True
        if "bar_intervall" in lower:
            found_bar_interval = True

        if in_cntrl and lower == "/":
            if not found_numexchg:
                out.append(f"  numexchg = {num_val},\n")
                changed = True
            if not found_bar_interval:
                out.append(f"  bar_intervall = {bar_interval},\n")
                changed = True
            in_cntrl = False

        out.append(line)

    return out, changed


def _rewrite_dumpfreq_line(line: str, dumpfreq: int) -> tuple[str, bool]:
    """
    Rewrite a DUMPFREQ wt line to use ``dumpfreq`` as istep1.
    """
    if "dumpfreq" not in line.lower():
        return line, False
    if not re.search(r"istep1\s*=", line, flags=re.IGNORECASE):
        return line, False
    new_line = re.sub(
        r"istep1\s*=\s*[^,/\s]+",
        f"istep1={dumpfreq}",
        line,
        flags=re.IGNORECASE,
    )
    return new_line, new_line != line


def _bounded_remd_interval(remd_nstlim: int | None, maximum: int) -> int:
    """
    Keep output intervals inside each REMD exchange block.
    """
    if remd_nstlim is None or remd_nstlim <= 0:
        return maximum
    return max(1, min(maximum, remd_nstlim))


def patch_mdin_file(
    mdin_path: Path,
    prefix: str,
    *,
    add_numexchg: bool,
    remd_nstlim: int | None = None,
    remd_numexchg: int | None = None,
    remd_bar_interval: int | None = None,
    remd_dumpfreq: int | None = None,
) -> bool:
    """
    Update mdin-like files so embedded file paths are relative to ``prefix``.

    When ``add_numexchg`` is True, numexchg/bar_intervall are injected into
    the &cntrl block if not already present. When ``remd_nstlim`` is set,
    override nstlim to this value.
    """
    try:
        lines = mdin_path.read_text().splitlines(keepends=True)
    except FileNotFoundError:
        return False

    changed = False
    new_lines: List[str] = []

    for line in lines:
        lower = line.lower().strip()
        if "cv_file" in lower:
            line, did_change = _rewrite_path_line(line, "cv_file", prefix)
            changed = changed or did_change
        elif "output_file" in lower:
            line, did_change = _rewrite_path_line(line, "output_file", prefix)
            changed = changed or did_change
        elif lower.startswith("disang"):
            line, did_change = _rewrite_path_line(line, "disang", prefix)
            changed = changed or did_change
        elif remd_numexchg is not None and "numexchg" in lower:
            line = f"  numexchg = {remd_numexchg},\n"
            changed = True
        elif remd_bar_interval is not None and "bar_intervall" in lower:
            line = f"  bar_intervall = {remd_bar_interval},\n"
            changed = True
        elif remd_nstlim is not None and "nstlim" in lower:
            line = f"  nstlim = {remd_nstlim},\n"
            changed = True
        elif remd_dumpfreq is not None and "dumpfreq" in lower:
            line, did_change = _rewrite_dumpfreq_line(line, remd_dumpfreq)
            changed = changed or did_change
        new_lines.append(line)

    if add_numexchg:
        bar_interval = remd_bar_interval or BAR_INTERVAL_DEFAULT
        new_lines, inserted = _inject_numexchg(
            new_lines, remd_numexchg, bar_interval
        )
        changed = changed or inserted

    if changed:
        mdin_path.write_text("".join(new_lines))
    return changed


def _component_window_dirs(comp_dir: Path, comp: str) -> Iterable[Path]:
    """
    Yield window directories under a component folder (comp-1, comp00, comp01, ...).
    """
    if not comp_dir.exists():
        return []
    for p in sorted(comp_dir.iterdir()):
        if not p.is_dir():
            continue
        name = p.name
        if name == f"{comp}-1":
            yield p
            continue
        if not name.startswith(comp):
            continue
        tail = name[len(comp) :].lstrip("-")
        if tail.isdigit():
            yield p


def patch_component_inputs(
    comp_dir: Path,
    comp: str,
    sim: SimulationConfig,
    *,
    add_numexchg: bool,
) -> List[Path]:
    """
    Prepare REMD-specific mdin copies:
      - mdin-template → mdin-remd-template (runtime REMD template with total_steps)

    Only production windows (comp00, comp01, ...) are touched; the scaffold
    window (comp-1) is left intact.
    """
    patched: List[Path] = []
    comp_total_steps = 0
    try:
        comp_total_steps = int(getattr(sim, "dic_n_steps", {}).get(comp, 0))
    except Exception:
        comp_total_steps = 0

    def _extract_total_steps(text: str) -> int | None:
        total = None
        for line in text.splitlines():
            m = re.match(r"^[!#]\s*total_steps\s*=\s*([0-9]+)", line)
            if m:
                total = int(m.group(1))
        return total

    def _with_total_steps_marker(text: str, total_steps: int) -> str:
        lines = [
            line
            for line in text.splitlines()
            if not re.match(r"^[!#]\s*total_steps\s*=", line)
        ]
        return f"! total_steps={total_steps}\n" + "\n".join(lines) + "\n"

    for window_dir in _component_window_dirs(comp_dir, comp):
        if window_dir.name == f"{comp}-1":
            continue
        prefix = window_dir.relative_to(comp_dir).as_posix()
        nstlim = getattr(sim, "remd_nstlim", None)
        nstlim_val = int(nstlim) if nstlim else None
        base_template = window_dir / "mdin-template"
        tmpl = window_dir / "mdin-remd-template"
        if base_template.exists():
            tmpl.write_text(base_template.read_text())
            total_steps = comp_total_steps or _extract_total_steps(
                base_template.read_text()
            )
            remd_exchg = None
            if total_steps and nstlim_val:
                remd_exchg = (total_steps + nstlim_val - 1) // nstlim_val
            changed = patch_mdin_file(
                tmpl,
                prefix,
                add_numexchg=add_numexchg,
                remd_nstlim=nstlim_val,
                remd_numexchg=remd_exchg,
                remd_bar_interval=_bounded_remd_interval(
                    nstlim_val, BAR_INTERVAL_DEFAULT
                ),
                remd_dumpfreq=_bounded_remd_interval(
                    nstlim_val, REMD_DUMPFREQ_MAX
                ),
            )
            if not total_steps:
                total_steps = nstlim_val or 0
            if total_steps:
                tmpl.write_text(_with_total_steps_marker(tmpl.read_text(), total_steps))
                changed = True
            if changed:
                patched.append(tmpl)
        else:
            logger.warning(
                f"[remd] Missing mdin-template under {window_dir}; cannot write remd template."
            )

    if patched:
        logger.debug(f"[remd] Patched {len(patched)} mdin files under {comp_dir}")
    return patched


def patch_batch_component_inputs(comp_dir: Path, comp: str) -> List[Path]:
    """
    Prepare batch-specific mdin copies:
      - mdin-template → mdin-batch-template (paths rewritten relative to comp_dir)

    Only production windows (comp00, comp01, ...) are touched; the scaffold
    window (comp-1) is left intact.
    """
    patched: List[Path] = []
    for window_dir in _component_window_dirs(comp_dir, comp):
        if window_dir.name == f"{comp}-1":
            continue
        prefix = window_dir.relative_to(comp_dir).as_posix()
        base_template = window_dir / "mdin-template"
        tmpl = window_dir / "mdin-batch-template"
        if not tmpl.exists() and base_template.exists():
            tmpl.write_text(base_template.read_text())
            changed = patch_mdin_file(tmpl, prefix, add_numexchg=False)
            if changed:
                patched.append(tmpl)
        elif not tmpl.exists():
            logger.warning(
                f"[batch] Missing mdin-template under {window_dir}; cannot write batch template."
            )

    if patched:
        logger.debug(f"[batch] Patched {len(patched)} mdin files under {comp_dir}")
    return patched


def _write_groupfile(path: Path, n_windows: int, builder) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for idx in range(n_windows):
            f.write(f"# remd {path.stem} window {idx}\n")
            f.write(builder(idx))


def write_remd_groupfiles(
    comp_dir: Path, comp: str, sim: SimulationConfig, n_windows: int
) -> List[Path]:
    """
    Emit REMD groupfiles for minimisation and FE production under ``comp_dir``.
    """
    if n_windows <= 0:
        return []

    group_dir = comp_dir / "remd"
    prmtop_path = f"{comp}-1/full_merged.prmtop"
    eq_restart = f"{comp}-1/eqnpt04.rst7"
    allow_small_box = " -AllowSmallBox" if comp == "m" else ""

    def _window_name(idx: int) -> str:
        return f"{comp}{idx:02d}"

    def mini_line(idx: int) -> str:
        win = _window_name(idx)
        return (
            f"-O -i {win}/mini.in -p {prmtop_path} -c {eq_restart} "
            f"-o {win}/mini.in.out -r {win}/mini.in.rst7 -x {win}/mini.in.nc "
            f"-ref {eq_restart} -inf {win}/mini.in.mdinfo -l {win}/mini.in.log "
            f"-e {win}/mini.in.mden{allow_small_box}\n"
        )

    out_files: List[Path] = []
    mini_path = group_dir / "mini.in.remd.groupfile"
    _write_groupfile(mini_path, n_windows, mini_line)
    out_files.append(mini_path)

    logger.debug(f"[remd] Wrote {len(out_files)} groupfiles under {group_dir}")
    return out_files


def write_remd_run_scripts(
    comp_dir: Path,
    comp: str,
    sim: SimulationConfig,
    n_windows: int,
    *,
    partition: str | None = None,
) -> List[Path]:
    """
    Write REMD run helper scripts (local + SLURM) into the component folder.
    """
    out: List[Path] = []
    comp_dir.mkdir(parents=True, exist_ok=True)

    gpus = n_windows if n_windows > 0 else 1

    hmr = str(sim.hmr).lower() == "yes"

    def _copy_template(
        src: Path, dst: Path, repl: dict[str, str], override_text: str | None = None
    ) -> None:
        text = override_text if override_text is not None else src.read_text()
        for k, v in repl.items():
            text = text.replace(k, v)
        text = rewrite_prmtop_reference(text, hmr=hmr)
        dst.write_text(text)

    run_local_tpl = RUN_TPL["local"]
    run_local = comp_dir / "run-local-remd.bash"
    _copy_template(
        run_local_tpl,
        run_local,
        {"COMPONENT": comp, "NWINDOWS": str(n_windows)},
    )
    run_local.chmod(0o755)
    out.append(run_local)

    slurm_body = comp_dir / "SLURMM-BATCH-remd"
    body_text = render_slurm_body(
        TEMPLATE_DIR / "SLURMM-BATCH-remd.body",
        {
            "COMPONENT": comp,
            "NWINDOWS": str(gpus),
        },
    )
    slurm_body.write_text(body_text)
    slurm_body.with_suffix(slurm_body.suffix + ".body").write_text(body_text)
    slurm_body.chmod(0o755)
    slurm_body.with_suffix(slurm_body.suffix + ".body").chmod(0o755)
    out.append(slurm_body)

    # copy check_run.bash alongside for failure checks
    check_src = Path(__file__).resolve().parent.parent / "templates" / "run_files_orig" / "check_run.bash"
    check_dst = comp_dir / "check_run.bash"
    if check_src.exists():
        check_dst.write_text(check_src.read_text())
        out.append(check_dst)
        if comp in {"z", "y"}:
            guard = comp_dir / "amber_controls.py"
            guard.write_bytes((Path(__file__).resolve().parents[2] / "utils/amber_controls.py").read_bytes())
            out.append(guard)

    return out


def prepare_remd_component(
    comp_dir: Path,
    comp: str,
    sim: SimulationConfig,
    n_windows: int,
    *,
    partition: str | None = None,
) -> List[Path]:
    """
    Patch mdin files and emit groupfiles so REMD can run from ``comp_dir``.
    """
    add_numexchg = comp in COMPONENTS_DICT["dd"]
    patch_component_inputs(comp_dir, comp, sim, add_numexchg=add_numexchg)

    # lambda schedule needed for amber REMD runs
    lambda_tpl = RUN_TPL["lambda"]
    lambda_dst = comp_dir / "lambda.sch"
    if lambda_tpl.exists():
        lambda_dst.write_text(lambda_tpl.read_text())
    else:
        lambda_dst.write_text("TypeRestBA, smooth_step2, symmetric, 1.0, 0.0\n")

    scripts = write_remd_groupfiles(comp_dir, comp, sim, n_windows)
    scripts.extend(
        write_remd_run_scripts(
            comp_dir, comp, sim, n_windows, partition=partition
        )
    )
    return scripts


TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates" / "remd_run_files"
RUN_TPL = {
    "local": TEMPLATE_DIR / "run-local-remd.bash",
    "slurm": TEMPLATE_DIR / "SLURMM-BATCH-remd",
    "lambda": TEMPLATE_DIR / "lambda.sch",
}
