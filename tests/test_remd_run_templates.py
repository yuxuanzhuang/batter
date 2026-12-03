from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _write_exe(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(0o755)


def _prepare_component(
    tmp_path: Path,
    *,
    script_name: str,
    template_name: str,
    total_steps: int,
    dt: float = 0.002,
    nstlim: int = 10,
) -> tuple[Path, Path, Path]:
    repo_root = _repo_root()
    script_tpl = (
        repo_root / "batter" / "_internal" / "templates" / "remd_run_files" / script_name
    )
    check_run = (
        repo_root
        / "batter"
        / "_internal"
        / "templates"
        / "run_files_orig"
        / "check_run.bash"
    )

    comp_dir = tmp_path / "z"
    win0 = comp_dir / "z00"
    win0.mkdir(parents=True, exist_ok=True)

    script_text = script_tpl.read_text().replace("COMPONENT", "z").replace("NWINDOWS", "1")
    (comp_dir / script_name).write_text(script_text)
    (comp_dir / "check_run.bash").write_text(check_run.read_text())
    (comp_dir / script_name).chmod(0o755)
    (comp_dir / "check_run.bash").chmod(0o755)

    if script_name == "run-local-remd.bash":
        (comp_dir / "remd").mkdir(parents=True, exist_ok=True)

    (comp_dir / "run.log").write_text("old log\n")
    tmpl = win0 / template_name
    tmpl.write_text(
        f"! total_steps={total_steps}\n"
        "&cntrl\n"
        "  ntx = 5,\n"
        "  irest = 1,\n"
        f"  nstlim = {nstlim},\n"
        f"  dt = {dt:.3f},\n"
        "  ntwr = 10,\n"
        "/\n"
        " &wt type='DUMPFREQ', istep1=10, /\n"
        " &wt type='END', /\n"
        "DUMPAVE=cmass.txt\n"
        "LISTIN=POUT\n"
        "LISTOUT=POUT\n"
    )
    (win0 / "eq.rst7").write_text("rst\n")
    return comp_dir, win0, tmpl


@pytest.mark.parametrize("component,charged", [("z", True), ("y", True), ("y", False)])
def test_batch_reference_across_two_windows_and_100ps_fresh_run(tmp_path, component, charged):
    script = "run-local-batch.bash"
    directory, win0, template = _prepare_component(
        tmp_path, script_name=script, template_name="mdin-batch-template",
        total_steps=50_000, nstlim=5000,
    )
    template.write_text(template.read_text().replace("&cntrl", "&cntrl\n ntr=1,") +
                        ("Co-alchemical ion positional restraint\n10.0\nATOM 43 43\nEND\nEND\n" if charged else ""))
    new0 = directory / f"{component}00"
    if new0 != win0:
        win0.rename(new0)
    shutil.copytree(new0, directory / f"{component}01")
    runner = directory / script
    runner.write_text(runner.read_text().replace("N_WINDOWS=1", "N_WINDOWS=2"))
    stub = tmp_path / "pmemd.sh"
    _write_success_pmemd_stub(stub)
    env = dict(os.environ, PMEMD_MPI_EXEC=str(stub), MPI_EXEC="/bin/bash", MPI_FLAGS=" ", COMP=component)
    result = subprocess.run(["bash", script], cwd=directory, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    group = [shlex.split(line) for line in (directory / "mdin.in.groupfile").read_text().splitlines()]
    references = [line[line.index("-ref") + 1] for line in group]
    expected = [f"{component}00/eq.rst7", f"{component}{0 if charged else 1:02d}/eq.rst7"]
    assert references == expected
    assert (directory / f"{component}01/md-01.rst7").exists()


@pytest.mark.parametrize("script,template", [
    ("run-local-batch.bash", "mdin-batch-template"),
    ("run-local-remd.bash", "mdin-remd-template"),
])
def test_resume_requires_reference_even_with_valid_numbered_restart(tmp_path, script, template):
    directory, win, mdin = _prepare_component(
        tmp_path, script_name=script, template_name=template, total_steps=50_000,
    )
    mdin.write_text(mdin.read_text().replace("&cntrl", "&cntrl\n ntr=1,"))
    (win / "eq.rst7").unlink()
    (win / "production-start.ps").write_text("1.0\n")
    (win / "md-01.rst7").write_text(_restart_text(1.02))
    stub = tmp_path / "pmemd.sh"
    _write_success_pmemd_stub(stub)
    env = dict(os.environ, PMEMD_MPI_EXEC=str(stub), MPI_EXEC="/bin/bash", MPI_FLAGS=" ")
    result = subprocess.run(["bash", script], cwd=directory, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Missing positional restraint reference" in result.stderr + result.stdout
    assert not (win / "md-02.rst7").exists()


def _extract_dt(template_path: Path) -> float:
    match = re.search(
        r"^\s*dt\s*=\s*([-+0-9.eEdD]+)",
        template_path.read_text(),
        flags=re.MULTILINE,
    )
    assert match is not None, template_path.read_text()
    return float(match.group(1).replace("D", "e").replace("d", "e"))


def _restart_text(time_ps: float) -> str:
    return (
        "Stub Amber restart\n"
        f"1  {time_ps:.7E}\n"
        "  0.0  0.0  0.0\n"
    )


def _write_success_pmemd_stub(path: Path) -> None:
    _write_exe(
        path,
        "#!/usr/bin/env bash\n"
        "groupfile=\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  if [[ $1 == -groupfile ]]; then groupfile=$2; shift 2; else shift; fi\n"
        "done\n"
        "[[ -f $groupfile ]] || exit 2\n"
        "while IFS= read -r line; do\n"
        "  set -- $line\n"
        "  while [[ $# -gt 0 ]]; do\n"
        "    case $1 in\n"
        "      -o|-x|-l|-e|-r) mkdir -p \"$(dirname \"$2\")\"; echo ok > \"$2\"; shift 2 ;;\n"
        "      *) shift ;;\n"
        "    esac\n"
        "  done\n"
        "done < \"$groupfile\"\n"
        "exit 0\n",
    )


def _write_failure_pmemd_stub(path: Path) -> None:
    _write_exe(
        path,
        "#!/usr/bin/env bash\n"
        "groupfile=\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  if [[ $1 == -groupfile ]]; then groupfile=$2; shift 2; else shift; fi\n"
        "done\n"
        "[[ -f $groupfile ]] || exit 2\n"
        "while IFS= read -r line; do\n"
        "  set -- $line\n"
        "  while [[ $# -gt 0 ]]; do\n"
        "    case $1 in\n"
        "      -o|-x|-l|-e|-r|-inf) mkdir -p \"$(dirname \"$2\")\"; echo failed > \"$2\"; shift 2 ;;\n"
        "      *) shift ;;\n"
        "    esac\n"
        "  done\n"
        "done < \"$groupfile\"\n"
        "exit 1\n",
    )


def _remove_production_is_complete(check_run: Path) -> None:
    text = check_run.read_text()
    start = text.index("\nproduction_is_complete() {")
    end = text.index("\nmdin_set_cntrl_value()", start)
    check_run.write_text(text[:start] + text[end:])


@pytest.mark.parametrize("script_name", ["run-local-remd.bash", "run-local-batch.bash"])
def test_remd_run_templates_use_merged_prmtop(script_name: str) -> None:
    template = (
        _repo_root()
        / "batter"
        / "_internal"
        / "templates"
        / "remd_run_files"
        / script_name
    )
    text = template.read_text()

    assert 'PRMTOP="full_merged.prmtop"' in text
    assert "full.hmr.prmtop" not in text


@pytest.mark.parametrize("script_name", ["run-local-remd.bash", "run-local-batch.bash"])
def test_remd_run_templates_use_numbered_restarts(script_name: str) -> None:
    template = (
        _repo_root()
        / "batter"
        / "_internal"
        / "templates"
        / "remd_run_files"
        / script_name
    )
    text = template.read_text()

    assert "-r ${win}/${rst_out}" in text
    assert 'rst_out="${out_tag}.rst7"' in text
    assert "md-current.rst7" not in text
    assert "md-previous.rst7" not in text


@pytest.mark.parametrize(
    ("script_name", "template_name"),
    [
        ("run-local-remd.bash", "mdin-remd-template"),
        ("run-local-batch.bash", "mdin-batch-template"),
    ],
)
def test_remd_run_templates_zero_step_finish(
    tmp_path: Path, script_name: str, template_name: str
) -> None:
    comp_dir, win0, _ = _prepare_component(
        tmp_path,
        script_name=script_name,
        template_name=template_name,
        total_steps=0,
    )

    result = subprocess.run(
        ["bash", f"./{script_name}"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    archived_logs = list((comp_dir / "ARCHIVED_LOGS").glob("*_run.log"))
    assert len(archived_logs) == 1
    assert archived_logs[0].read_text() == "old log\n"
    assert (comp_dir / "FINISHED").exists()
    assert (win0 / "FINISHED").exists()


@pytest.mark.parametrize(
    ("script_name", "template_name"),
    [
        ("run-local-remd.bash", "mdin-remd-template"),
        ("run-local-batch.bash", "mdin-batch-template"),
    ],
)
def test_remd_run_templates_finish_with_old_check_run_without_completion_helper(
    tmp_path: Path, script_name: str, template_name: str
) -> None:
    comp_dir, win0, _ = _prepare_component(
        tmp_path,
        script_name=script_name,
        template_name=template_name,
        total_steps=0,
    )
    _remove_production_is_complete(comp_dir / "check_run.bash")

    result = subprocess.run(
        ["bash", f"./{script_name}"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "production_is_complete: command not found" not in result.stderr
    assert (comp_dir / "FINISHED").exists()
    assert (win0 / "FINISHED").exists()


@pytest.mark.parametrize(
    ("script_name", "template_name"),
    [
        ("run-local-remd.bash", "mdin-remd-template"),
        ("run-local-batch.bash", "mdin-batch-template"),
    ],
)
def test_remd_run_templates_reduce_dt_after_retry_failure(
    tmp_path: Path, script_name: str, template_name: str
) -> None:
    comp_dir, win0, tmpl = _prepare_component(
        tmp_path,
        script_name=script_name,
        template_name=template_name,
        total_steps=20,
        dt=0.004,
        nstlim=10,
    )
    (win0 / "cmass-01.txt").write_text("stale\n")

    fail_stub = tmp_path / "pmemd-fail.sh"
    _write_failure_pmemd_stub(fail_stub)

    env = os.environ.copy()
    env["PMEMD_MPI_EXEC"] = str(fail_stub)
    env["MPI_EXEC"] = "/bin/bash"
    env["MPI_FLAGS"] = " "
    env["RETRY_COUNT"] = "3"

    result = subprocess.run(
        ["bash", f"./{script_name}"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )

    assert result.returncode != 0
    assert _extract_dt(tmpl) == pytest.approx(0.002)
    assert not (win0 / "cmass-01.txt").exists()
    archive_dirs = list((win0 / "WRONG_FAIL").glob("*_job_attempt_3"))
    assert len(archive_dirs) == 1
    archive_dir = archive_dirs[0]
    for name in (
        "md-01.out",
        "md-01.nc",
        "md-01.rst7",
        "md-01.log",
        "md-01.mden",
        "cmass-01.txt",
        "mdinfo",
    ):
        assert not (win0 / name).exists(), name
        assert (archive_dir / name).exists(), name
    marker_paths = {
        (comp_dir / line).resolve()
        for line in (comp_dir / "ATTEMPT_FAILED_ARCHIVE").read_text().splitlines()
        if line
    }
    assert marker_paths == {archive_dir.resolve()}


@pytest.mark.parametrize(
    ("script_name", "template_name", "current_name"),
    [
        ("run-local-remd.bash", "mdin-remd-template", "mdin-remd-current"),
        ("run-local-batch.bash", "mdin-batch-template", "mdin-current"),
    ],
)
def test_remd_run_templates_write_segmented_cmass_dumpave(
    tmp_path: Path,
    script_name: str,
    template_name: str,
    current_name: str,
) -> None:
    comp_dir, win0, _ = _prepare_component(
        tmp_path,
        script_name=script_name,
        template_name=template_name,
        total_steps=10,
        nstlim=10,
    )

    pmemd_stub = tmp_path / "pmemd-success.sh"
    _write_success_pmemd_stub(pmemd_stub)

    env = os.environ.copy()
    env["PMEMD_MPI_EXEC"] = str(pmemd_stub)
    env["MPI_EXEC"] = "/bin/bash"
    env["MPI_FLAGS"] = " "

    result = subprocess.run(
        ["bash", f"./{script_name}"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    text = (win0 / current_name).read_text()
    assert "irest = 1," in text
    assert re.search(r"^\s*ntx\s*=\s*5,", text, flags=re.MULTILINE)
    assert "DUMPAVE=z00/cmass-01.txt" in text
    assert "DUMPAVE=cmass.txt" not in text
    assert (win0 / "md-01.rst7").exists()
    assert not (win0 / "md-current.rst7").exists()
    assert not (win0 / "md-previous.rst7").exists()


@pytest.mark.parametrize(
    ("script_name", "template_name", "current_name", "expected_mcwat"),
    [
        ("run-local-batch.bash", "mdin-batch-template", "mdin-current", 0),
        ("run-local-remd.bash", "mdin-remd-template", "mdin-remd-current", 1),
    ],
)
def test_grouped_run_templates_handle_mcwat_by_execution_mode(
    tmp_path: Path,
    script_name: str,
    template_name: str,
    current_name: str,
    expected_mcwat: int,
) -> None:
    comp_dir, win0, tmpl = _prepare_component(
        tmp_path,
        script_name=script_name,
        template_name=template_name,
        total_steps=10,
        nstlim=10,
    )
    tmpl.write_text(
        tmpl.read_text().replace(
            "  ntwr = 10,\n",
            "  ntwr = 10,\n"
            "  mcwat = 1,\n"
            "  nmd = 1000,\n"
            "  nmc = 1000,\n"
            '  mcwatmask = ":1",\n',
        )
    )

    pmemd_stub = tmp_path / "pmemd-success.sh"
    _write_success_pmemd_stub(pmemd_stub)

    env = os.environ.copy()
    env["PMEMD_MPI_EXEC"] = str(pmemd_stub)
    env["MPI_EXEC"] = "/bin/bash"
    env["MPI_FLAGS"] = " "

    result = subprocess.run(
        ["bash", f"./{script_name}"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    text = (win0 / current_name).read_text()
    assert re.search(
        rf"^\s*mcwat\s*=\s*{expected_mcwat},",
        text,
        flags=re.MULTILINE,
    )
    assert "  nmd = 1000," in text
    assert "  nmc = 1000," in text


@pytest.mark.parametrize(
    ("script_name", "template_name", "groupfile_name"),
    [
        ("run-local-remd.bash", "mdin-remd-template", "remd/mdin.in.remd.groupfile"),
        ("run-local-batch.bash", "mdin-batch-template", "mdin.in.groupfile"),
    ],
)
def test_remd_run_templates_resume_from_numbered_restart(
    tmp_path: Path,
    script_name: str,
    template_name: str,
    groupfile_name: str,
) -> None:
    comp_dir, win0, _ = _prepare_component(
        tmp_path,
        script_name=script_name,
        template_name=template_name,
        total_steps=20,
        nstlim=10,
    )
    (win0 / "md-01.out").write_text("completed segment\n")
    (win0 / "md-01.rst7").write_text(_restart_text(0.020))

    pmemd_stub = tmp_path / "pmemd-success.sh"
    _write_success_pmemd_stub(pmemd_stub)
    env = os.environ.copy()
    env["PMEMD_MPI_EXEC"] = str(pmemd_stub)
    env["MPI_EXEC"] = "/bin/bash"
    env["MPI_FLAGS"] = " "

    result = subprocess.run(
        ["bash", f"./{script_name}"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    groupfile = (comp_dir / groupfile_name).read_text()
    assert "-c z00/md-01.rst7" in groupfile
    assert "-r z00/md-02.rst7" in groupfile
    assert (win0 / "md-02.rst7").exists()


def test_run_local_remd_preserves_template_nstlim_for_short_tail(
    tmp_path: Path,
) -> None:
    comp_dir, win0, _ = _prepare_component(
        tmp_path,
        script_name="run-local-remd.bash",
        template_name="mdin-remd-template",
        total_steps=15,
        nstlim=10,
    )
    (win0 / "md-01.rst7").write_text(_restart_text(0.020))

    pmemd_stub = tmp_path / "pmemd-success.sh"
    _write_success_pmemd_stub(pmemd_stub)

    env = os.environ.copy()
    env["PMEMD_MPI_EXEC"] = str(pmemd_stub)
    env["MPI_EXEC"] = "/bin/bash"
    env["MPI_FLAGS"] = " "

    result = subprocess.run(
        ["bash", "./run-local-remd.bash"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    text = (win0 / "mdin-remd-current").read_text()
    assert "nstlim = 10," in text
    assert "nstlim = 5," not in text
    assert "numexchg = 1," in text


def test_run_local_remd_caps_dumpfreq_to_exchange_block(tmp_path: Path) -> None:
    comp_dir, win0, tmpl = _prepare_component(
        tmp_path,
        script_name="run-local-remd.bash",
        template_name="mdin-remd-template",
        total_steps=200,
        nstlim=200,
    )
    tmpl.write_text(tmpl.read_text().replace("istep1=10", "istep1=25000"))

    pmemd_stub = tmp_path / "pmemd-success.sh"
    _write_success_pmemd_stub(pmemd_stub)

    env = os.environ.copy()
    env["PMEMD_MPI_EXEC"] = str(pmemd_stub)
    env["MPI_EXEC"] = "/bin/bash"
    env["MPI_FLAGS"] = " "

    result = subprocess.run(
        ["bash", "./run-local-remd.bash"],
        cwd=comp_dir,
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    text = (win0 / "mdin-remd-current").read_text()
    assert "type='DUMPFREQ', istep1=200" in text


@pytest.mark.parametrize("lag, short_output", [(0.0, False), (10.0, False), (10.1, False), (10.0, True)])
def test_remd_staggered_restart_uses_slowest_replica(tmp_path, lag, short_output):
    comp, w0, tmpl = _prepare_component(
        tmp_path, script_name="run-local-remd.bash",
        template_name="mdin-remd-template", total_steps=2500000,
        dt=0.004, nstlim=1000,
    )
    script = comp / "run-local-remd.bash"
    script.write_text(script.read_text().replace("N_WINDOWS=1", "N_WINDOWS=2"))
    tmpl.write_text(tmpl.read_text().replace("ntwr = 10", "ntwr = 2500"))
    w1 = comp / "z01"
    w1.mkdir()
    (w1 / tmpl.name).write_text(tmpl.read_text())
    for w, time in [(w0, 7500.0), (w1, 7500.0 - lag)]:
        (w / "eq.rst7").write_text(_restart_text(50))
        (w / "production-start.ps").write_text("50\n")
        (w / "md-01.rst7").write_text(_restart_text(time))
        (w / "md-01.out").write_text("interrupted\n")
    # Successful engine stub advances each input's own timestamp by requested MD.
    engine = tmp_path / "engine.py"
    _write_exe(engine, '''#!/usr/bin/env python3
import pathlib, re, shlex, sys
args = sys.argv
p = pathlib.Path(args[args.index('-groupfile')+1])
for line in p.read_text().splitlines():
    args = shlex.split(line)
    get = lambda flag: pathlib.Path(args[args.index(flag)+1])
    mdin = get('-i').read_text()
    value = lambda name: float(re.search(r'\\b'+name+r'\\s*=\\s*([0-9.]+)', mdin)[1])
    time = float(get('-c').read_text().splitlines()[1].split()[1])
    time += value('dt')*value('nstlim')*value('numexchg')
    get('-r').write_text(f'restart\\n1 {time:.8f}\\n 0.0 0.0 0.0\\n')
    get('-o').write_text('done\\n')
''')
    if short_output:
        engine.write_text(engine.read_text().replace(
            "time += value('dt')*value('nstlim')*value('numexchg')",
            "time += 5.0",
        ))
    env = dict(os.environ, PMEMD_MPI_EXEC=str(engine), MPI_EXEC="env", MPI_FLAGS=" ", RETRY_COUNT="1")
    result = subprocess.run(["bash", str(script)], cwd=comp, env=env, text=True, capture_output=True)
    if lag > 10:
        assert result.returncode != 0
        assert "exceeds one checkpoint interval" in result.stderr
        assert not (comp / "FINISHED").exists()
        assert not (comp / "remd/mdin.in.remd.groupfile").exists()
    elif short_output:
        assert result.returncode == 0, result.stdout + result.stderr
        assert not (comp / "FINISHED").exists()
        assert not (w1 / "FINISHED").exists()
        assert "Not finished yet" in result.stdout
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert (comp / "FINISHED").exists()
        assert (w1 / "FINISHED").exists()
        if lag:
            assert "accepting staggered checkpoints" in result.stdout
            assert "7440.0000000000 ps / 10000" in result.stdout
            assert "numexchg = 640," in (w1 / "mdin-remd-current").read_text()
            assert float((w1 / "md-02.rst7").read_text().splitlines()[1].split()[1]) >= 10050
        else:
            assert (w1 / "mdin-remd-current").exists()


@pytest.mark.parametrize("already_marked", [False, True])
def test_remd_window_zero_shortcut_writes_missing_markers(tmp_path, already_marked):
    comp, w0, _ = _prepare_component(
        tmp_path, script_name="run-local-remd.bash",
        template_name="mdin-remd-template", total_steps=2500000,
        dt=0.004, nstlim=1000,
    )
    script = comp / "run-local-remd.bash"
    script.write_text(script.read_text().replace("N_WINDOWS=1", "N_WINDOWS=2"))
    w1 = comp / "z01"
    w1.mkdir()  # Completion must not need another replica's restart or template.
    (w0 / "eq.rst7").write_text(_restart_text(50))
    (w0 / "production-start.ps").write_text("50\n")
    (w0 / "md-01.rst7").write_text(_restart_text(9950))
    (w0 / "md-01.out").write_text("interrupted\n")
    if already_marked:
        (comp / "FINISHED").write_text("FINISHED\n")
    result = subprocess.run(["bash", str(script)], cwd=comp, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for directory in (comp, w0, w1):
        assert (directory / "FINISHED").read_text() == "FINISHED\n"
    assert not (comp / "remd/mdin.in.remd.groupfile").exists()


def test_remd_reduces_all_windows_but_logs_only_window_zero(tmp_path):
    comp, w0, tmpl = _prepare_component(
        tmp_path, script_name="run-local-remd.bash",
        template_name="mdin-remd-template", total_steps=20,
        dt=0.004, nstlim=10,
    )
    script = comp / "run-local-remd.bash"
    script.write_text(script.read_text().replace("N_WINDOWS=1", "N_WINDOWS=2"))
    w1 = comp / "z01"
    w1.mkdir()
    (w1 / tmpl.name).write_text(tmpl.read_text())
    (w1 / "eq.rst7").write_text((w0 / "eq.rst7").read_text())
    engine = tmp_path / "fail.sh"
    _write_failure_pmemd_stub(engine)
    env = dict(os.environ, PMEMD_MPI_EXEC=str(engine), MPI_EXEC="/bin/bash", MPI_FLAGS=" ", RETRY_COUNT="3")
    result = subprocess.run(["bash", str(script)], cwd=comp, env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert _extract_dt(tmpl) == pytest.approx(0.002)
    assert _extract_dt(w1 / tmpl.name) == pytest.approx(0.002)
    assert result.stdout.count("Reduced dt in") == 1
    assert result.stdout.count("Applied retry dt in") == 1
    for line in result.stdout.splitlines():
        if "Reduced dt in" in line or "Applied retry dt in" in line:
            assert "./z00/" in line


def test_coion_batch_resume_rejects_proven_distinct_historical_center(tmp_path):
    script = "run-local-batch.bash"
    root, w0, mdin = _prepare_component(tmp_path, script_name=script, template_name="mdin-batch-template",
                                         total_steps=100_000)
    group = "Co-alchemical ion positional restraint\n10\nATOM 1 1\nEND\nEND\n"
    mdin.write_text(mdin.read_text().replace("&cntrl", "&cntrl\n ntr=1,") + group)
    (root / script).write_text((root / script).read_text().replace("N_WINDOWS=1", "N_WINDOWS=2"))
    shutil.copy(_repo_root() / "batter/utils/amber_controls.py", root)
    w1 = root / "z01"
    shutil.copytree(w0, w1)
    for i, window in enumerate((w0, w1)):
        (window / "eq.rst7").write_text("reference\n1 0.0\n" + "".join(f"{x:12.7f}" for x in [10.+i, 2., 3.]) + "\n")
        (window / "md-01.rst7").write_text(_restart_text(0.1))
        (window / "md-01.out").write_text(f"| REFC: {window.name}/eq.rst7\n &cntrl\n ntr=1,\n /\n" + group)
    stub = tmp_path / "pmemd.sh"
    _write_success_pmemd_stub(stub)
    env = dict(os.environ, PMEMD_MPI_EXEC=str(stub), MPI_EXEC="/bin/bash", MPI_FLAGS=" ")
    result = subprocess.run(["bash", script], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Incompatible co-ion positional restraint centers" in result.stderr
    assert not (w0 / "md-02.rst7").exists()
    shutil.copyfile(w0 / "eq.rst7", w1 / "eq.rst7")
    result = subprocess.run(["bash", script], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (w1 / "md-02.rst7").is_file()


@pytest.mark.parametrize(
    "script,template,failure",
    [("run-local-batch.bash", "mdin-batch-template", "vlimit exceeded for step 8"),
     ("run-local-remd.bash", "mdin-remd-template", "Etot = NaN")],
)
def test_grouped_sampling_rejects_silent_numeric_failure(tmp_path, script, template, failure):
    directory, window, _ = _prepare_component(
        tmp_path, script_name=script, template_name=template, total_steps=50_000, nstlim=5000,
    )
    engine = tmp_path / "pmemd.sh"
    _write_success_pmemd_stub(engine)
    with engine.open("r+") as stream:
        stub = stream.read().replace('exit 0\n', f"echo '{failure}' >> z00/md-01.out\nexit 0\n")
        stream.seek(0)
        stream.write(stub)
        stream.truncate()
    env = dict(os.environ, PMEMD_MPI_EXEC=str(engine), MPI_EXEC="/bin/bash", MPI_FLAGS=" ", RETRY_COUNT="1")
    result = subprocess.run(["bash", script], cwd=directory, env=env, text=True, capture_output=True)
    assert result.returncode != 0, result.stdout
    assert "Nonfinite energy or velocity limit exceeded" in result.stdout
    assert not (window / "FINISHED").exists()
