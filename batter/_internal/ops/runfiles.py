from __future__ import annotations

import shutil
import os
from typing import Sequence
import numpy as np

from pathlib import Path
from loguru import logger

from batter._internal.builders.interfaces import BuildContext
from batter._internal.ops.fe_defaults import DEFAULT_FE_SEED_LAMBDA_STATES
from batter._internal.ops.helpers import rewrite_prmtop_reference
from batter._internal.templates import RUN_FILES_DIR as run_files_orig
from batter.utils.slurm_templates import (
    atomic_write_text,
    render_slurm_with_header_body,
    render_slurm_body,
)

def write_equil_run_files(ctx: BuildContext, stage: str) -> None:
    """
    Port of `_run_files` for equilibration.

    Copies run scripts and substitutes variables
    like RANGE, STAGE, POSE, SYSTEMNAME, etc.
    """
    sim = ctx.sim
    ligand_name = ctx.ligand
    work = Path(ctx.working_dir)
    hmr = str(ctx.sim.hmr).lower() == "yes"
    profile = getattr(sim, "equilibration_profile", "batter")
    run_alchemical_handoff = int(
        str(sim.dec_method).lower() != "dd"
        and not (profile != "batter" and getattr(sim, "fe_type", "") == "md")
    )
    source_root = Path(__file__).resolve().parents[3]

    logger.debug(f"[Equil] Creating run scripts in {work}")

    # Copy templates from internal RUN_FILES_DIR
    for template_name in ["check_run.bash", "check_penetration.py", "run-equil.bash"]:
        src = run_files_orig / template_name
        dst = work / (
            "run-local.bash" if template_name == "run-equil.bash" else
            template_name
        )
        if not src.exists():
            logger.warning(f"[Equil] Missing run template {src.name}; creating placeholder.")
            dst.write_text(f"# Missing template: {src}\n")
        else:
            shutil.copy2(src, dst)

        text = dst.read_text()
        text = (
            text.replace("RANGE", str(sim.rng))
                .replace("STAGE", stage)
                .replace("POSE", ligand_name)
                .replace("SYSTEMNAME", sim.system_name)
                .replace("__BATTER_SOURCE_ROOT__", str(source_root))
                .replace('equil_profile="batter" # __BATTER_EQ_PROFILE__', f'equil_profile="{profile}"')
                .replace(
                    "default_run_alchemical_handoff=1 # __BATTER_RUN_ALCHEMICAL_HANDOFF__",
                    f"default_run_alchemical_handoff={run_alchemical_handoff}",
                )
                .replace("__BATTER_LIGAND_RESNAME__", repr(str(ctx.residue_name)))
                .replace("__BATTER_LIGAND_LABEL__", repr(str(ctx.ligand)))
                .replace(
                    "__BATTER_RING_FIX_MODE__",
                    repr(str(getattr(sim, "ring_penetration_fix_mode", "auto"))),
                )
        )

        if str(sim.dec_method).lower() == "dd":
            # Keep DD/UNO-DD equilibration on the same standard CUDA
            # executable as its free-energy windows.  The template retains a
            # separately overridable legacy command path, but DD must not
            # default that path to the DPFP binary.
            text = text.replace(
                "PMEMD_DPFP_EXEC=${PMEMD_DPFP_EXEC:-pmemd.cuda_DPFP}",
                "PMEMD_DPFP_EXEC=${PMEMD_DPFP_EXEC:-pmemd.cuda}",
                1,
            )

        text = rewrite_prmtop_reference(text, hmr=hmr)
        dst.write_text(text)

        try:
            dst.chmod(0o755)
        except Exception as e:
            logger.debug(f"chmod +x failed for {dst}: {e}")

    # SLURM submit script (body only; header added at submission time)
    body_txt = render_slurm_body(
        run_files_orig / "SLURMM-Am.body",
        {
            "STAGE": stage,
            "POSE": ligand_name,
            "SYSTEMNAME": sim.system_name,
        },
    )
    out_slurm_body = work / "SLURMM-run"
    atomic_write_text(out_slurm_body, body_txt, mode=0o755)
    out_slurm_sidecar = work / "SLURMM-run.body"
    atomic_write_text(out_slurm_sidecar, body_txt, mode=0o755)
    try:
        out_slurm_body.chmod(0o755)
        out_slurm_sidecar.chmod(0o755)
    except Exception as e:
        logger.debug(f"chmod failed for {out_slurm_body}: {e}")

    logger.debug(f"[Equil] Run scripts ready at {work}")

def write_fe_run_file(
    ctx: BuildContext,
    lambdas: Sequence[float],
) -> None:
    """Materialize run scripts for a given component/window."""
    # --- source/dest paths
    src_dir = run_files_orig
    dst_dir = ctx.window_dir
    dst_dir.mkdir(parents=True, exist_ok=True)


    # replacements
    pose = ctx.ligand
    comp = ctx.comp
    win_idx = ctx.win if ctx.win != -1 else 0
    hmr = str(ctx.sim.hmr).lower() == "yes"
    n_windows = len(lambdas)
    lambda_string = ' '.join([f"{l:.4f}" for l in lambdas])
    eq_sim_lambdas = np.linspace(
        0.0, 1.0, num=DEFAULT_FE_SEED_LAMBDA_STATES
    )
    lambda_sim_string = ' '.join([f"{l:.4f}" for l in eq_sim_lambdas])

    # templates (fail clearly if missing)
    tpl_check = src_dir / "check_run.bash"
    if comp == "m":
        tpl_local = src_dir / "run-local-vacuum.bash"
    elif comp == "x" or (
        comp == "d" and getattr(ctx.sim, "fe_type", None) == "uno_rest_diff"
    ):
        tpl_local = src_dir / "run-local-rbfe.bash"
    else:
        tpl_local = src_dir / "run-local.bash"

    tpl_slurm = src_dir / "SLURMM-Am"
    if not hasattr(ctx.sim, "system_name"):
        raise AttributeError(
            "SimulationConfig is missing 'system_name'. "
            "Please update the run configuration."
        )
    system_name = ctx.sim.system_name

    # -------- check_run.bash (verbatim copy)
    out_check = dst_dir / "check_run.bash"
    out_check.write_text(tpl_check.read_text())
    os.chmod(out_check, 0o755)
    sdr = comp == "x" or (comp in {"z", "d"} and getattr(ctx.sim, "dec_method", None) == "sdr")
    if sdr or comp in {"z", "y"}:
        shutil.copyfile(Path(__file__).resolve().parents[2] / "utils/amber_controls.py",
                        dst_dir / "amber_controls.py")

    # -------- run-local.bash (replace NWINDOWS/COMPONENT)
    out_local = dst_dir / "run-local.bash"
    txt = tpl_local.read_text()
    txt = (
        txt.replace("check_sdr_minimum=0 # __BATTER_SDR_MINIMUM__", f"check_sdr_minimum={int(sdr)}")
           .replace("NWINDOWS", str(n_windows))
           .replace("COMPONENT", comp)
           .replace("LAMBDA_SET_LIST", lambda_string)
           .replace("LAMBDA_EQ_LIST", lambda_sim_string)
    )
    if str(getattr(ctx.sim, "dec_method", "")).lower() == "dd" and comp in {"e", "f", "v", "w", "z", "y"}:
        # DD/UNO-DD runs use the standard CUDA executable for both the normal
        # and legacy fallback command paths.  Keep the separate
        # variables so site-specific executable overrides continue to work.
        txt = txt.replace(
            "PMEMD_DPFP_EXEC=${PMEMD_DPFP_EXEC:-pmemd.cuda_DPFP}",
            "PMEMD_DPFP_EXEC=${PMEMD_DPFP_EXEC:-pmemd.cuda}",
            1,
        )
        if comp in {"f", "w", "y"}:
            # DD solvent legs use compact ligand-only boxes. Amber
            # CUDA refuses boxes with <=2 neighbour-list cells in any
            # dimension unless this explicit safety override is supplied.
            txt = txt.replace(
                "PMEMD_GPU_FLAGS=${PMEMD_GPU_FLAGS:-}",
                "PMEMD_GPU_FLAGS=${PMEMD_GPU_FLAGS:--AllowSmallBox}",
                1,
            )
    txt = rewrite_prmtop_reference(txt, hmr=hmr)

    out_local.write_text(txt)
    os.chmod(out_local, 0o755)

    # -------- SLURMM-run body (header added at submission)
    body_txt = render_slurm_body(
        run_files_orig / "SLURMM-Am.body",
        {
            "STAGE": pose,
            "POSE": f"{comp}{int(win_idx):02d}",
            "SYSTEMNAME": system_name,
        },
    )
    out_slurm_body = dst_dir / "SLURMM-run"
    atomic_write_text(out_slurm_body, body_txt, mode=0o755)
    out_slurm_sidecar = dst_dir / "SLURMM-run.body"
    atomic_write_text(out_slurm_sidecar, body_txt, mode=0o755)
    os.chmod(out_slurm_body, 0o755)
    os.chmod(out_slurm_sidecar, 0o755)

    logger.debug(
        f"[runfiles] wrote run scripts → {dst_dir} "
        f"(NWINDOWS={n_windows}, COMPONENT={comp})"
    )
