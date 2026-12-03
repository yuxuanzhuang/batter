"""
batter.orchestrate.run
======================

Top-level orchestration entry for BATTER runs.

This module wires:
YAML (RunConfig) → shared system build → bulk ligand staging →
single param job ("param_ligands") → per-ligand pipelines → FE record save.
"""

from __future__ import annotations

from datetime import datetime, timezone
from importlib import util as importlib_util
import json
import smtplib
import shutil
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence
from smtplib import SMTPException
import pandas as pd
import yaml

from loguru import logger

from batter import __version__ as batter_version
from batter.config.run import RunConfig
from batter.systems.core import SimSystem
from batter.exec.local import LocalBackend
from batter.exec.slurm import SlurmBackend

from batter.pipeline.pipeline import Pipeline
from batter.pipeline.step import Step
from batter.pipeline.payloads import StepPayload

from batter.runtime.portable import ArtifactStore
from batter.runtime.fe_repo import FEResultsRepository
from batter.systemprep.artifacts import (
    resolve_docked_system_pdb,
    resolve_ligand_pdb,
)

from batter.exec.slurm_mgr import SlurmJobManager
from batter._internal.ops.cleanup import cleanup_fe_equil_after_success

from batter.orchestrate.backend import register_local_handlers
from batter.orchestrate.ligands import (
    discover_staged_ligands,
    resolve_ligand_map,
)
from batter.orchestrate.markers import (
    components_for_phase,
    handle_phase_failures,
    partition_children_by_status,
    run_phase_skipping_done,
    is_done,
)
from batter.orchestrate.pipeline_utils import select_pipeline
from batter.orchestrate.state_registry import get_phase_state
from batter.orchestrate.results_io import (
    extract_ligand_metadata,
    save_fe_records,
)
from batter.orchestrate.run_support import (
    compatible_preparation,
    resolve_preparation,
    stage_preparation_inputs,
    compute_run_signature as _compute_run_signature,
    dd_solvent_payload,
    generate_run_id,
    hash_run_payload,
    pin_dd_solvent_mode,
    stored_dd_solvent_mode,
    stored_ion_guard,
    stored_receptor_com_force,
    ligand_names_path as _ligand_names_path,
    load_stored_ligand_names as _load_stored_ligand_names,
    payload_path as _payload_path,
    resolve_signature_conflict as _resolve_signature_conflict,
    select_run_id,
    select_system_builder as _select_system_builder,
    stored_payload as _stored_payload,
    stored_signature as _stored_signature,
    store_ligand_names as _store_ligand_names,
)

_PARENT_ONLY_STEP_NAMES = frozenset(
    {"system_prep", "system_prep_asfe", "param_ligands", "prepare_rbfe"}
)
_PHASE_STEP_NAMES: dict[str, frozenset[str]] = {
    "prepare_equil": frozenset({"prepare_equil"}),
    "equil": frozenset({"equil"}),
    "equil_analysis": frozenset({"equil_analysis"}),
    "pre_prepare_fe": frozenset({"pre_prepare_fe"}),
    "pre_fe_equil": frozenset({"pre_fe_equil"}),
    "prepare_fe": frozenset({"prepare_fe", "prepare_fe_windows"}),
    "fe_equil": frozenset({"fe_equil"}),
    "fe": frozenset({"fe"}),
    "analyze": frozenset({"analyze"}),
}

_REQUIRED_PYTHON_MODULES: tuple[tuple[str, str], ...] = (
    ("MDAnalysis", "MDAnalysis"),
    ("pandas", "pandas"),
    ("pydantic", "pydantic"),
    ("click", "click"),
    ("loguru", "loguru"),
    ("yaml", "pyyaml"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("networkx", "networkx"),
    ("prolif", "prolif"),
)


def _preflight_required_python_packages() -> None:
    """Fail early when required BATTER runtime packages are unavailable."""
    missing = [
        (module_name, package_name)
        for module_name, package_name in _REQUIRED_PYTHON_MODULES
        if importlib_util.find_spec(module_name) is None
    ]
    if not missing:
        return

    detail = ", ".join(
        f"{module_name} (install package: {package_name})"
        for module_name, package_name in missing
    )
    install_hint = " ".join(sorted({package for _, package in missing}))
    raise RuntimeError(
        "Missing required BATTER Python package(s): "
        f"{detail}. Install them in the active environment, e.g. "
        f"`pip install {install_hint}` or reinstall BATTER with its dependencies."
    )


def _options_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return dict(value.model_dump(mode="json", exclude_none=True, exclude_unset=True))
    if isinstance(value, dict):
        return {str(key): val for key, val in value.items() if val is not None}
    return dict(value)


def _rbfe_mapper_options(rbfe_cfg) -> Dict[str, Dict[str, Any]]:
    if rbfe_cfg is None:
        return {"kartograf": {}, "lomap": {}}
    return {
        "kartograf": _options_dict(getattr(rbfe_cfg, "kartograf", None)),
        "lomap": _options_dict(getattr(rbfe_cfg, "lomap", None)),
    }


def _is_rbfe_protocol(protocol: str | None) -> bool:
    return (protocol or "").lower().replace("-", "_") in {"rbfe", "rbfe_septop"}


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def _load_json_mapping(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _system_prep_missing_ligands(run_dir: Path, lig_map: Dict[str, Path]) -> List[str]:
    stage_dir = run_dir / "all-ligands"
    manifest = _load_json_mapping(stage_dir / "manifest.json")
    manifest_ligands = manifest.get("ligands") if manifest else None
    present = set(manifest_ligands) if isinstance(manifest_ligands, dict) else set()
    docked_pdb = resolve_docked_system_pdb(
        run_dir,
        str(manifest.get("system_name") or "") if manifest else None,
        manifest=manifest,
    )
    missing: List[str] = []
    for name in lig_map:
        if name not in present and name.upper() not in present:
            missing.append(name)
            continue
        ligand_pdb = resolve_ligand_pdb(run_dir, name, manifest=manifest)
        if not ligand_pdb.is_file():
            missing.append(name)
            continue
        if ligand_pdb.resolve() == docked_pdb.resolve():
            logger.warning(
                "System-prep manifest maps system and ligand '{}' to the same PDB; "
                "forcing system preparation to run again.",
                name,
            )
            missing.append(name)
    return missing


def _param_index_missing_ligands(run_dir: Path, lig_map: Dict[str, Path]) -> List[str]:
    index = _load_json_mapping(run_dir / "artifacts" / "ligand_params" / "index.json")
    entries = index.get("ligands") if index else None
    present = {
        str(entry.get("ligand"))
        for entry in entries or []
        if isinstance(entry, dict) and entry.get("ligand")
    }
    return [name for name in lig_map if name not in present]


def _rbfe_network_missing_ligands(run_dir: Path, lig_map: Dict[str, Path]) -> List[str]:
    network = _load_json_mapping(run_dir / "artifacts" / "config" / "rbfe_network.json")
    ligands = network.get("ligands") if network else None
    present = {str(name) for name in ligands or []}
    return [name for name in lig_map if name not in present]


def _ligand_input_payload(payload: Dict[str, Any] | None) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    config = payload.get("config")
    create = config.get("create") if isinstance(config, dict) else None
    if not isinstance(create, dict):
        return {}
    return {
        key: create.get(key)
        for key in ("ligand_input", "ligand_paths")
        if key in create
    }


def _format_ligand_name_list(names: set[str]) -> str:
    ordered = sorted(names)
    shown = ordered[:20]
    suffix = (
        f", ... (+{len(ordered) - len(shown)} more)"
        if len(ordered) > len(shown)
        else ""
    )
    return ", ".join(shown) + suffix


def _resolved_ligand_input_path(run_dir: Path) -> Path:
    return run_dir / "artifacts" / "config" / "ligand_input.resolved.json"


def _resolved_ligand_map_payload(lig_map: Dict[str, Path]) -> Dict[str, str]:
    return {
        name: str(Path(path).expanduser().resolve())
        for name, path in sorted(lig_map.items())
    }


def _load_resolved_ligand_input(run_dir: Path) -> Dict[str, str]:
    path = _resolved_ligand_input_path(run_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        logger.warning("Could not read resolved ligand input map {}: {}", path, exc)
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _store_resolved_ligand_input(run_dir: Path, lig_map: Dict[str, Path]) -> None:
    path = _resolved_ligand_input_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_resolved_ligand_map_payload(lig_map), indent=2))


def _raise_if_existing_ligand_input_changed(
    *,
    run_dir: Path,
    staged_lig_map: Dict[str, Path],
    requested_lig_map: Dict[str, Path],
    stored_payload: Dict[str, Any] | None,
    current_payload: Dict[str, Any] | None,
) -> None:
    problems: list[str] = []

    stored_input = _ligand_input_payload(stored_payload)
    current_input = _ligand_input_payload(current_payload)
    if stored_input and current_input and stored_input != current_input:
        problems.append("stored ligand input config differs from current config")

    staged_names = set(staged_lig_map)
    requested_names = set(requested_lig_map)
    added = requested_names - staged_names
    removed = staged_names - requested_names
    if added:
        problems.append(f"added ligand(s): {_format_ligand_name_list(added)}")
    if removed:
        problems.append(f"removed ligand(s): {_format_ligand_name_list(removed)}")

    stored_resolved = _load_resolved_ligand_input(run_dir)
    requested_resolved = _resolved_ligand_map_payload(requested_lig_map)
    changed_paths = {
        name
        for name in staged_names & requested_names & set(stored_resolved)
        if stored_resolved.get(name) != requested_resolved.get(name)
    }
    if changed_paths:
        problems.append(
            "changed ligand path(s): "
            f"{_format_ligand_name_list(changed_paths)}"
        )

    if not problems:
        return

    raise RuntimeError(
        "Changing create.ligand_input/create.ligand_paths for an existing BATTER "
        f"execution is not supported: {run_dir}. "
        f"{'; '.join(problems)}. Use a new run_id/output_folder or remove the "
        "existing execution directory before changing ligand input."
    )


def _parent_phase_done_for_ligands(
    system: SimSystem,
    phase_name: str,
    lig_map: Dict[str, Path],
) -> bool:
    if not is_done(system, phase_name):
        return False

    missing: List[str] = []
    if phase_name in {"system_prep", "system_prep_asfe"}:
        missing = _system_prep_missing_ligands(system.root, lig_map)
    elif phase_name == "param_ligands":
        missing = _param_index_missing_ligands(system.root, lig_map)
    elif phase_name == "prepare_rbfe":
        missing = _rbfe_network_missing_ligands(system.root, lig_map)

    if missing:
        logger.info(
            "[{}] existing artifacts are missing ligand(s): {}; rerunning phase.",
            phase_name,
            ", ".join(missing),
        )
        return False
    return True


def _preflight_rbfe_mapping_files(rc: RunConfig, run_dir: Path) -> None:
    """Fail early on missing RBFE mapping files before execution steps start."""
    if not _is_rbfe_protocol(rc.protocol):
        return

    rbfe_cfg = getattr(rc, "rbfe", None)
    atom_mapping_file = (
        getattr(rbfe_cfg, "atom_mapping_file", None) if rbfe_cfg is not None else None
    )
    if atom_mapping_file:
        _require_file(Path(atom_mapping_file), "rbfe.atom_mapping_file")

    config_dir = Path(run_dir) / "artifacts" / "config"
    rbfe_network_path = config_dir / "rbfe_network.json"
    prepare_marker = config_dir / "prepare_rbfe.ok"
    if prepare_marker.exists() and not rbfe_network_path.exists():
        logger.warning(
            "Found stale prepare_rbfe marker without rbfe_network.json at {}; "
            "removing marker so the RBFE network can be regenerated.",
            prepare_marker,
        )
        prepare_marker.unlink(missing_ok=True)


def _require_rbfe_network_file(config_dir: Path) -> Path:
    return _require_file(
        Path(config_dir) / "rbfe_network.json",
        "prepared RBFE network file",
    )


def _require_rbfe_network_has_pairs(config_dir: Path) -> None:
    network_path = _require_rbfe_network_file(config_dir)
    try:
        payload = json.loads(network_path.read_text())
    except Exception as exc:
        raise RuntimeError(f"Could not parse prepared RBFE network file: {network_path}") from exc
    if not payload.get("pairs"):
        raise RuntimeError(
            "Prepared RBFE network contains no ligand pairs."
        )


def _rbfe_network_review_note(run_dir: Path) -> str:
    config_dir = Path(run_dir) / "artifacts" / "config"
    network_html = config_dir / "rbfe_network.html"
    network_json = config_dir / "rbfe_network.json"
    return (
        "RBFE ligand network planning complete. Review the planned network before "
        "continuing:\n"
        f"  HTML: {network_html}\n"
        f"  JSON: {network_json}\n"
        "You may edit rbfe_network.json before continuing; BATTER reloads its "
        "pairs field for RBFE transformation setup. Newly added pairs without "
        "prepared mapping artifacts fall back to the configured atom mapper.\n"
        "Set rbfe.skip_duplicate_ligands: true to omit identical duplicate "
        "ligands from pairs and record JSON skip metadata. Full-map edges are retained.\n"
        "If the network looks correct, set run.only_rbfe_network: false or rerun "
        "with --full-rbfe to continue."
    )


def _log_rbfe_network_review_note(run_dir: Path) -> None:
    logger.info(_rbfe_network_review_note(run_dir))


def _validate_only_rbfe_network(rc: RunConfig) -> None:
    if bool(getattr(rc.run, "only_rbfe_network", False)) and not _is_rbfe_protocol(rc.protocol):
        raise ValueError("run.only_rbfe_network is only valid for RBFE protocols.")


def _slurm_registry_path(run_dir: Path) -> Path:
    """Return the registry path under artifacts/slurm, migrating legacy .slurm if present."""
    new_path = run_dir / "artifacts" / "slurm" / "queue.jsonl"
    old_path = run_dir / ".slurm" / "queue.jsonl"
    if old_path.exists() and not new_path.exists():
        new_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            old_path.replace(new_path)
        except Exception:
            shutil.copy2(old_path, new_path)
    return new_path


def _store_run_yaml_copy(run_dir: Path, yaml_path: Path) -> None:
    """Persist a copy of the user YAML under artifacts/config for future reuse."""
    cfg_dir = run_dir / "artifacts" / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    dst = cfg_dir / "run_config.yaml"
    if dst.exists():
        return
    try:
        shutil.copy2(yaml_path, dst)
    except Exception as exc:
        logger.warning(f"Could not store run YAML copy at {dst}: {exc}")


def _normalise_git_revision(value: str) -> str | None:
    """Return a full Git object ID, rejecting malformed metadata."""
    revision = value.strip().lower()
    if len(revision) not in {40, 64}:
        return None
    if any(char not in "0123456789abcdef" for char in revision):
        return None
    return revision


def _git_dir(source_root: Path) -> Path | None:
    """Resolve a checkout's Git metadata directory without running Git."""
    marker = source_root / ".git"
    if marker.is_dir():
        return marker
    if not marker.is_file():
        return None

    try:
        marker_text = marker.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    prefix = "gitdir:"
    if not marker_text.lower().startswith(prefix):
        return None
    path = Path(marker_text[len(prefix) :].strip())
    if not path.is_absolute():
        path = marker.parent / path
    return path.resolve()


def _read_git_revision(source_root: Path) -> str | None:
    """Read HEAD from Git metadata without scanning the source worktree."""
    git_dir = _git_dir(source_root)
    if git_dir is None:
        return None

    try:
        head = (git_dir / "HEAD").read_text(
            encoding="utf-8", errors="replace"
        ).strip()
    except OSError:
        return None

    if not head.startswith("ref:"):
        return _normalise_git_revision(head)

    ref_name = head.removeprefix("ref:").strip()
    if not ref_name.startswith("refs/"):
        return None

    common_dir = git_dir
    try:
        common_dir_text = (git_dir / "commondir").read_text(
            encoding="utf-8", errors="replace"
        ).strip()
    except OSError:
        common_dir_text = ""
    if common_dir_text:
        common_dir = Path(common_dir_text)
        if not common_dir.is_absolute():
            common_dir = git_dir / common_dir
        common_dir = common_dir.resolve()

    metadata_dirs = [git_dir]
    if common_dir != git_dir:
        metadata_dirs.append(common_dir)

    for metadata_dir in metadata_dirs:
        try:
            revision = _normalise_git_revision(
                (metadata_dir / ref_name).read_text(
                    encoding="utf-8", errors="replace"
                )
            )
        except OSError:
            revision = None
        if revision is not None:
            return revision

    for metadata_dir in metadata_dirs:
        try:
            packed_refs = (metadata_dir / "packed-refs").read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            continue
        for line in packed_refs.splitlines():
            if not line or line.startswith(("#", "^")):
                continue
            fields = line.split(maxsplit=1)
            if len(fields) != 2 or fields[1] != ref_name:
                continue
            return _normalise_git_revision(fields[0])
    return None


def _batter_provenance() -> dict[str, Any]:
    """Describe the installed BATTER package and, for a checkout, its exact revision."""
    source_root = Path(__file__).resolve().parents[2]
    provenance: dict[str, Any] = {
        "version": str(batter_version),
        "source_path": str(source_root),
    }

    revision = _read_git_revision(source_root)
    if revision is not None:
        provenance["git_root"] = str(source_root)
        provenance["git_revision"] = revision
    return provenance


def _store_run_metadata(
    run_dir: Path,
    *,
    protocol: str,
    backend: str,
    system_name: str,
    run_id: str,
) -> None:
    """Persist run identity and version provenance for every invocation."""
    config_dir = run_dir / "artifacts" / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    run_meta_path = config_dir / "run_meta.json"

    metadata: dict[str, Any] = {}
    if run_meta_path.exists():
        try:
            loaded = json.loads(run_meta_path.read_text())
            if isinstance(loaded, dict):
                metadata = loaded
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                f"Could not read existing run metadata at {run_meta_path}: {exc}"
            )

    provenance = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        **_batter_provenance(),
    }
    history = metadata.get("batter_invocations")
    if not isinstance(history, list):
        history = []
    history.append(provenance)

    metadata.update(
        {
            "protocol": protocol,
            "backend": backend,
            "system_name": system_name,
            "run_id": run_id,
            "batter_version": provenance["version"],
            "batter_provenance": provenance,
            "batter_invocations": history,
        }
    )
    run_meta_path.write_text(json.dumps(metadata, indent=2) + "\n")


def _clear_failure_markers(run_dir: Path) -> None:
    """Remove failure markers, retry counters, and progress caches under a run directory."""
    sim_root = run_dir / "simulations"
    if not sim_root.exists():
        return
    removed = 0
    marker_patterns = (
        "FAILED",
        "ATTEMPT_FAILED",
        "ATTEMPT_FAILED_ARCHIVE",
        "job_attempt.txt",
        "*.failed",
    )
    for marker_pattern in marker_patterns:
        for path in sim_root.rglob(marker_pattern):
            try:
                path.unlink()
                removed += 1
            except Exception:
                continue
    for path in sim_root.rglob("progress"):
        if not path.is_dir():
            continue
        for csv in path.glob("*.csv"):
            try:
                csv.unlink()
                removed += 1
            except Exception:
                continue
    if removed:
        logger.info(f"[cleanup] Removed {removed} failure/progress marker(s).")

    progress_root = run_dir / "artifacts" / "progress"
    if progress_root.exists():
        try:
            shutil.rmtree(progress_root)
            logger.info(f"[cleanup] Removed progress cache folder: {progress_root}")
        except Exception:
            logger.warning(f"[cleanup] Failed to remove progress cache folder: {progress_root}")


def _build_per_ligand_pipeline(tpl: Pipeline, sim_cfg_updated: Any) -> Pipeline:
    """Clone ``tpl`` for per-ligand execution and refresh embedded sim configs."""
    steps: list[Step] = []
    for step in tpl.ordered_steps():
        if step.name in _PARENT_ONLY_STEP_NAMES:
            continue
        payload = step.payload.copy_with() if step.payload is not None else None
        if payload is not None and payload.sim is not None:
            payload = payload.copy_with(sim=sim_cfg_updated)
        steps.append(
            Step(
                name=step.name,
                requires=[req for req in step.requires if req not in _PARENT_ONLY_STEP_NAMES],
                payload=payload,
            )
        )
    return Pipeline(steps)


def _format_summary_float(value: Any) -> str:
    """Render FE summary floats consistently for terminal/email tables."""
    try:
        if pd.isna(value):
            return ""
        return f"{float(value):.3f}"
    except Exception:
        return str(value)


def _build_run_summary_table(
    repo: FEResultsRepository, run_id: str
) -> str | None:
    """Build a plain-text summary table for a completed run."""
    try:
        df = repo.index()
    except Exception as exc:
        logger.warning(f"Could not load FE summary for run '{run_id}': {exc}")
        return None

    if df.empty or "run_id" not in df.columns:
        return None

    summary = df[df["run_id"] == run_id].copy()
    if summary.empty:
        return None

    cols = [
        "original_name",
        "ligand",
        "mol_name",
        "total_dG",
        "total_se",
        "status",
        "failure_reason",
    ]
    for col in cols:
        if col not in summary.columns:
            summary[col] = pd.NA

    summary["ligand"] = summary["ligand"].fillna("")
    summary["original_name"] = summary["original_name"].fillna("")
    summary["original_name"] = summary["original_name"].mask(
        summary["original_name"] == "", summary["ligand"]
    )
    summary = summary[cols].sort_values(
        ["status", "original_name", "ligand"], na_position="last", kind="stable"
    )
    for col in ("original_name", "ligand", "mol_name", "status", "failure_reason"):
        summary[col] = summary[col].fillna("")
    for col in ("total_dG", "total_se"):
        summary[col] = summary[col].map(_format_summary_float)

    with pd.option_context("display.max_columns", None, "display.width", 160):
        return summary.to_string(index=False)


def _select_phase_pipeline(pipeline: Pipeline, step_names: frozenset[str]) -> Pipeline:
    """Return the sub-pipeline containing only ``step_names`` and their local edges."""
    selected = [step for step in pipeline.ordered_steps() if step.name in step_names]
    selected_names = {step.name for step in selected}
    return Pipeline(
        [
            Step(
                name=step.name,
                requires=[req for req in step.requires if req in selected_names],
                payload=step.payload,
            )
            for step in selected
        ]
    )


def _run_phase_with_failure_policy(
    phase: Pipeline,
    children: List[SimSystem],
    phase_name: str,
    backend,
    *,
    max_workers: int | None = None,
    on_failure: str | None = None,
    job_mgr: SlurmJobManager | None = None,
    dry_run: bool = False,
    dry_run_message: str | None = None,
) -> tuple[List[SimSystem], bool]:
    """Run ``phase`` and apply prune/retry semantics in the current invocation.

    Returns
    -------
    tuple[list[SimSystem], bool]
        The surviving systems after applying the failure policy and a flag
        indicating whether the caller should exit early for dry-run mode.
    """
    mode = (on_failure or "").lower()
    current_children = children
    used_retry = False
    components = components_for_phase(phase)

    while True:
        finished = run_phase_skipping_done(
            phase,
            current_children,
            phase_name,
            backend,
            max_workers=max_workers,
            on_failure=on_failure,
        )

        if job_mgr is not None and not finished:
            job_mgr.wait_all()
            if dry_run and job_mgr.triggered:
                logger.success(
                    dry_run_message
                    or f"[DRY-RUN] Reached first SLURM submission point ({phase_name}). Exiting without submitting."
                )
                return current_children, True

        _ok, bad = partition_children_by_status(
            current_children, phase_name, components=components
        )
        if not bad:
            return current_children, False

        if mode == "retry" and not used_retry:
            names = ", ".join(c.meta.get("ligand", c.name) for c in bad)
            logger.warning(
                f"[{phase_name}] Retrying {len(bad)} ligand(s) once in this run: {names}"
            )
            current_children = handle_phase_failures(
                current_children, phase_name, "retry", components=components
            )
            used_retry = True
            continue

        final_mode = "prune" if mode == "retry" else on_failure
        current_children = handle_phase_failures(
            current_children, phase_name, final_mode, components=components
        )
        return current_children, False


def _analysis_inner_workers(
    *, requested_workers: int | None, n_ligands: int
) -> int:
    """Avoid nested joblib fan-out during multi-ligand analysis."""
    configured = 1 if requested_workers is None else max(1, int(requested_workers))
    if int(n_ligands) > 1:
        return 1
    return configured


def _build_rbfe_network_plan(
    ligands: List[str],
    lig_map: Dict[str, str],
    rbfe_cfg,
    config_dir: Path,
    *,
    protocol: str | None = None,
) -> dict:
    """
    Resolve and persist the RBFE ligand network before equilibration.

    This phase deduplicates identical ligands, resolves explicit or generated
    transformation pairs, prepares per-edge atom-mapping artifacts, records
    mapping coverage metadata, and writes ``rbfe_network.json`` plus the
    interactive ``rbfe_network.html`` review page under ``config_dir``.
    """
    from batter.rbfe import (
        RBFENetwork,
        resolve_mapping_fn,
        load_mapping_file,
        load_atom_mapping_file,
        konnektor_pairs,
        draw_explicit_konnektor_network,
        resolve_network_scorer_name,
        orient_pairs_by_ligand_volume,
        write_planned_mapping_artifacts,
        deduplicate_identical_ligands,
        validate_rbfe_network_ligand_coverage,
    )
    try:
        import konnektor
    except ImportError:
        raise ImportError('konnektor package is not installed, install it with `conda install konnektor`')
    from batter.config.utils import sanitize_ligand_name

    available = [sanitize_ligand_name(x) for x in ligands if x]
    if len(available) < 2:
        raise RuntimeError("RBFE requires at least two ligands.")

    mapping_source: Dict[str, Any] = {}
    skip_duplicate_ligands = bool(
        getattr(rbfe_cfg, "skip_duplicate_ligands", False)
    )
    mapping_source["skip_duplicate_ligands"] = skip_duplicate_ligands
    ligand_files_all = {
        name: Path(lig_map[name])
        for name in available
        if name in lig_map
    }
    identical_replacements: dict[str, str] = {}
    skipped_identical_ligands: list[dict[str, str]] = []
    if skip_duplicate_ligands:
        available, identical_replacements, skipped_identical_ligands = (
            deduplicate_identical_ligands(available, ligand_files_all)
        )
    if skipped_identical_ligands:
        mapping_source["skipped_identical_ligands"] = skipped_identical_ligands
        logger.warning(
            "RBFE skipped {} identical duplicate ligand(s): {}",
            len(skipped_identical_ligands),
            ", ".join(
                f"{entry['ligand']} -> {entry['kept']}"
                for entry in skipped_identical_ligands
            ),
        )
    if len(available) < 2:
        mapping_artifacts_dir = config_dir / "rbfe_mappings"
        mapping_artifacts_dir.mkdir(parents=True, exist_ok=True)
        mapping_source["mapping_artifacts_dir"] = mapping_artifacts_dir.name
        payload = {"ligands": available, "pairs": []}
        payload.update(mapping_source)
        rbfe_network_path = config_dir / "rbfe_network.json"
        rbfe_network_path.write_text(json.dumps(payload, indent=2))
        try:
            from batter.analysis.network import write_planned_rbfe_network_html

            html_path = config_dir / "rbfe_network.html"
            rendered_html = write_planned_rbfe_network_html(
                ligands=payload.get("ligands", []),
                pairs=payload.get("pairs", []),
                out_path=html_path,
                ligand_files=ligand_files_all,
                title="BATTER planned RBFE network",
                metadata=mapping_source,
                edge_assets={},
            )
            if rendered_html:
                logger.info(f"RBFE planned network HTML written: {html_path}")
        except Exception as exc:
            logger.debug(f"RBFE planned network HTML rendering skipped: {exc}")
        logger.warning(
            "RBFE network contains no ligand pairs after skipping identical duplicate ligands."
        )
        return payload

    def _remap_identical_ligand_pairs(
        raw_pairs: Sequence[Sequence[str] | tuple[str, str]],
    ) -> tuple[List[tuple[str, str]], List[dict[str, Any]], List[dict[str, Any]]]:
        remapped_pairs: List[tuple[str, str]] = []
        remapped: List[dict[str, Any]] = []
        dropped: List[dict[str, Any]] = []
        for pair in raw_pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"RBFE mapping entries must be 2-tuples; got {pair!r}.")
            ref = sanitize_ligand_name(str(pair[0]))
            alt = sanitize_ligand_name(str(pair[1]))
            new_ref = identical_replacements.get(ref, ref)
            new_alt = identical_replacements.get(alt, alt)
            if new_ref == new_alt:
                dropped.append(
                    {
                        "pair": [ref, alt],
                        "kept": new_ref,
                        "reason": "identical_ligands",
                    }
                )
                continue
            if (new_ref, new_alt) != (ref, alt):
                remapped.append(
                    {
                        "from": [ref, alt],
                        "to": [new_ref, new_alt],
                        "reason": "identical_ligands",
                    }
                )
            remapped_pairs.append((new_ref, new_alt))
        return remapped_pairs, remapped, dropped

    atom_mapper = str(getattr(rbfe_cfg, "atom_mapper", "kartograf") or "kartograf").lower()
    network_scorer = str(getattr(rbfe_cfg, "network_scorer", "auto") or "auto").lower()
    resolved_network_scorer = resolve_network_scorer_name(
        network_scorer,
        protocol=protocol,
    )
    direction_policy = (
        str(getattr(rbfe_cfg, "direction_policy", "larger_volume") or "larger_volume")
        .strip()
        .lower()
        .replace("-", "_")
    )
    if direction_policy not in {"larger_volume", "preserve"}:
        raise ValueError(
            "rbfe.direction_policy must be one of: larger_volume, preserve"
        )
    minimal_mapping_atom = getattr(rbfe_cfg, "minimal_mapping_atom", 3)
    mapper_options = _rbfe_mapper_options(rbfe_cfg)
    atom_mapping_overrides = None
    atom_mapping_file = getattr(rbfe_cfg, "atom_mapping_file", None)
    if atom_mapping_file:
        atom_mapping_overrides = load_atom_mapping_file(Path(atom_mapping_file))
        mapping_source["atom_mapping_file"] = str(atom_mapping_file)
        mapping_source["n_atom_mapping_overrides"] = len(atom_mapping_overrides)
    pairs: List[tuple[str, str]] = []
    if rbfe_cfg.mapping_file:
        pairs = load_mapping_file(Path(rbfe_cfg.mapping_file))
        pairs, remapped_pairs, dropped_pairs = _remap_identical_ligand_pairs(pairs)
        if remapped_pairs:
            mapping_source["remapped_identical_ligand_pairs"] = remapped_pairs
        if dropped_pairs:
            mapping_source["dropped_identical_ligand_pairs"] = dropped_pairs
        if pairs:
            network = RBFENetwork.from_ligands(available, mapping_fn=lambda _: pairs)
        else:
            network = RBFENetwork(ligands=tuple(available), pairs=tuple())
        mapping_source["mapping_file"] = str(rbfe_cfg.mapping_file)
    else:
        mapping_name = rbfe_cfg.mapping or "default"
        if mapping_name == "konnektor":
            pairs = konnektor_pairs(
                available,
                {name: Path(lig_map[name]) for name in available},
                layout=rbfe_cfg.konnektor_layout,
                plot_path=config_dir / "rbfe_network.png",
                atom_mapper=atom_mapper,
                kartograf_options=mapper_options["kartograf"],
                lomap_options=mapper_options["lomap"],
                atom_mapping_overrides=atom_mapping_overrides,
                network_scorer=network_scorer,
                protocol=protocol,
            )
            network = RBFENetwork.from_ligands(available, mapping_fn=lambda _: pairs)
            mapping_source["mapping"] = "konnektor"
            if rbfe_cfg.konnektor_layout:
                mapping_source["konnektor_layout"] = rbfe_cfg.konnektor_layout
        elif mapping_name in {"default", "star", "first"}:
            try:
                pairs = konnektor_pairs(
                    available,
                    {name: Path(lig_map[name]) for name in available},
                    layout="star",
                    plot_path=config_dir / "rbfe_network.png",
                    atom_mapper=atom_mapper,
                    kartograf_options=mapper_options["kartograf"],
                    lomap_options=mapper_options["lomap"],
                    atom_mapping_overrides=atom_mapping_overrides,
                    network_scorer=network_scorer,
                    protocol=protocol,
                )
                network = RBFENetwork.from_ligands(available, mapping_fn=lambda _: pairs)
                mapping_source["mapping"] = mapping_name
                mapping_source["konnektor_layout"] = "star"
            except Exception as exc:
                logger.warning(
                    f"RBFE default mapping requested StarNetworkGenerator but failed "
                    f"({exc}); falling back to internal default mapping."
                )
                mapping_fn = resolve_mapping_fn(mapping_name)
                network = RBFENetwork.from_ligands(available, mapping_fn=mapping_fn)
                pairs = list(network.pairs)
                mapping_source["mapping"] = mapping_name
        else:
            mapping_fn = resolve_mapping_fn(mapping_name)
            network = RBFENetwork.from_ligands(available, mapping_fn=mapping_fn)
            pairs = list(network.pairs)
            mapping_source["mapping"] = mapping_name

    mapping_source["direction_policy"] = direction_policy
    mapping_source["direction_policy_applied"] = False
    if rbfe_cfg.mapping_file:
        mapping_source["direction_policy_reason"] = "mapping_file_preserves_direction"
    elif direction_policy == "larger_volume" and network.pairs:
        ligand_files_for_direction = {
            name: Path(lig_map[name])
            for name in available
            if name in lig_map
        }
        oriented_pairs, direction_decisions = orient_pairs_by_ligand_volume(
            network.pairs,
            ligand_files_for_direction,
        )
        mapping_source["direction_policy_applied"] = True
        if direction_decisions:
            mapping_source["direction_decisions"] = direction_decisions
        if tuple(oriented_pairs) != tuple(network.pairs):
            network = RBFENetwork.from_ligands(
                available,
                mapping_fn=lambda _: oriented_pairs,
            )
            pairs = list(network.pairs)
            try:
                draw_explicit_konnektor_network(
                    pairs,
                    ligand_files_for_direction,
                    config_dir / "rbfe_network.png",
                    atom_mapper=atom_mapper,
                    kartograf_options=mapper_options["kartograf"],
                    lomap_options=mapper_options["lomap"],
                    atom_mapping_overrides=atom_mapping_overrides,
                    network_scorer=network_scorer,
                    protocol=protocol,
                )
            except Exception as exc:
                logger.debug(f"Could not redraw oriented RBFE network plot: {exc}")
    mapping_source["atom_mapper"] = atom_mapper
    mapping_source["network_scorer"] = resolved_network_scorer
    mapping_source["minimal_mapping_atom"] = minimal_mapping_atom
    if network_scorer != "auto":
        mapping_source["network_scorer_requested"] = network_scorer
    if any(mapper_options.values()):
        mapping_source["mapper_options"] = mapper_options
    selected_mapper_options = mapper_options.get(atom_mapper, {})
    if selected_mapper_options:
        mapping_source["atom_mapper_options"] = selected_mapper_options

    if atom_mapping_overrides:
        add_override_edges = bool(
            getattr(rbfe_cfg, "add_atom_mapping_edges", False)
        )
        mapping_source["add_atom_mapping_edges"] = add_override_edges
        planned_pairs = list(network.pairs)
        planned_undirected = {tuple(sorted(pair)) for pair in planned_pairs}
        available_set = set(available)
        added_pairs: List[List[str]] = []
        ignored_pairs: List[List[str]] = []
        unused_pairs: List[List[str]] = []

        for ref, alt in atom_mapping_overrides.mappings:
            pair_label = f"{ref}~{alt}"
            if ref == alt:
                logger.warning(
                    f"RBFE atom mapping override {pair_label} is a self-pair; ignoring."
                )
                ignored_pairs.append([ref, alt])
                continue
            missing = sorted({name for name in (ref, alt) if name not in available_set})
            if missing:
                logger.warning(
                    "RBFE atom mapping override "
                    f"{pair_label} references unknown ligand(s): {', '.join(missing)}; "
                    "ignoring."
                )
                ignored_pairs.append([ref, alt])
                continue

            undirected = tuple(sorted((ref, alt)))
            if undirected in planned_undirected:
                continue

            if not add_override_edges:
                logger.warning(
                    "RBFE atom mapping override "
                    f"{pair_label} was not used because add_atom_mapping_edges=false "
                    "and neither direction is in the planned network."
                )
                unused_pairs.append([ref, alt])
                continue

            logger.warning(
                "RBFE atom mapping override "
                f"{pair_label} is not in the planned network; adding this edge."
            )
            planned_pairs.append((ref, alt))
            planned_undirected.add(undirected)
            added_pairs.append([ref, alt])

        if added_pairs:
            network = RBFENetwork.from_ligands(
                available,
                mapping_fn=lambda _: planned_pairs,
            )
            mapping_source["added_atom_mapping_edges"] = added_pairs
        if ignored_pairs:
            mapping_source["ignored_atom_mapping_edges"] = ignored_pairs
        if unused_pairs:
            mapping_source["unused_atom_mapping_overrides"] = unused_pairs

    validate_rbfe_network_ligand_coverage(
        available,
        list(network.pairs),
        context="Planned RBFE network",
    )

    payload = network.to_mapping()
    if bool(getattr(rbfe_cfg, "both_directions", False)):
        bidirectional_pairs: List[List[str]] = []
        seen: set[tuple[str, str]] = set()
        for ref, alt in payload.get("pairs", []):
            for pair in ((ref, alt), (alt, ref)):
                if pair in seen:
                    continue
                seen.add(pair)
                bidirectional_pairs.append([pair[0], pair[1]])
        payload["pairs"] = bidirectional_pairs
        mapping_source["both_directions"] = True
    ligand_files = {
        name: Path(lig_map[name])
        for name in available
        if name in lig_map
    }
    mapping_artifacts_dir = config_dir / "rbfe_mappings"
    edge_assets = write_planned_mapping_artifacts(
        pairs=payload.get("pairs", []),
        ligand_files=ligand_files,
        out_dir=mapping_artifacts_dir,
        atom_mapper=atom_mapper,
        kartograf_options=mapper_options["kartograf"],
        lomap_options=mapper_options["lomap"],
        atom_mapper_options=selected_mapper_options,
        atom_mapping_overrides=atom_mapping_overrides,
        protocol=protocol,
        minimal_mapping_atom=minimal_mapping_atom,
    )
    mapping_source["full_atom_map_edge_filter"] = "disabled"
    mapping_source["mapping_artifacts_dir"] = mapping_artifacts_dir.name
    payload.update(mapping_source)
    rbfe_network_path = config_dir / "rbfe_network.json"
    rbfe_network_path.write_text(json.dumps(payload, indent=2))
    try:
        from batter.analysis.network import write_planned_rbfe_network_html

        html_path = config_dir / "rbfe_network.html"
        rendered_html = write_planned_rbfe_network_html(
            ligands=payload.get("ligands", []),
            pairs=payload.get("pairs", []),
            out_path=html_path,
            ligand_files=ligand_files,
            title="BATTER planned RBFE network",
            metadata=mapping_source,
            edge_assets=edge_assets,
        )
        if rendered_html:
            logger.info(f"RBFE planned network HTML written: {html_path}")
    except Exception as exc:
        logger.debug(f"RBFE planned network HTML rendering skipped: {exc}")
    logger.info(
        f"RBFE network planned: {len(payload.get('ligands') or [])} ligands, "
        f"{len(payload.get('pairs') or [])} pairs with both directions={mapping_source.get('both_directions', False)}"
    )
    return payload


def _maybe_regenerate_rbfe_network_after_pruning(
    *,
    available_ligands: List[str],
    lig_map: Dict[str, str],
    payload: Dict[str, Any],
    rbfe_cfg,
    config_dir: Path,
    protocol: str | None = None,
) -> Dict[str, Any]:
    """Rebuild RBFE network if some planned ligands were pruned before transformations."""
    from batter.config.utils import sanitize_ligand_name

    available = [sanitize_ligand_name(x) for x in available_ligands if x]
    available_set = set(available)
    planned = [
        sanitize_ligand_name(str(x))
        for x in (payload.get("ligands") or [])
        if x
    ]
    if not planned:
        planned = sorted(
            {
                sanitize_ligand_name(str(name))
                for pair in (payload.get("pairs") or [])
                if isinstance(pair, (list, tuple)) and len(pair) == 2
                for name in pair
                if name
            }
        )
    pruned = [name for name in planned if name not in available_set]
    if not pruned:
        return payload
    if len(available) < 2:
        return payload

    lig_map_sanitized = {
        sanitize_ligand_name(str(name)): path for name, path in lig_map.items()
    }
    missing_paths = [name for name in available if name not in lig_map_sanitized]
    if missing_paths:
        logger.warning(
            f"RBFE network regeneration skipped: missing ligand input path(s) for {', '.join(missing_paths)}."
        )
        return payload

    logger.warning(
        f"Detected {len(pruned)} unavailable ligand(s) before RBFE transformations "
        f"({', '.join(pruned)}). Regenerating RBFE network on remaining ligands."
    )
    try:
        regenerated = _build_rbfe_network_plan(
            available,
            {name: lig_map_sanitized[name] for name in available},
            rbfe_cfg,
            config_dir,
            protocol=protocol,
        )
    except Exception as exc:
        logger.warning(
            f"RBFE network regeneration failed ({exc}); continuing with existing network payload."
        )
        return payload

    logger.info(
        f"RBFE network regenerated after pruning: {len(regenerated.get('ligands') or [])} ligands, "
        f"{len(regenerated.get('pairs') or [])} pairs."
    )
    return regenerated




def _materialize_extra_conf_restraints(
    source: Path | str | None, run_dir: Path, yaml_dir: Path
) -> Path | None:
    """Copy extra_conformation_restraints into artifacts/config for reuse and return the stored path."""
    if not source:
        return None
    src = Path(source)
    if not src.is_absolute():
        src = (yaml_dir / src).resolve()

    dest_dir = run_dir / "artifacts" / "config"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name

    if dest.exists():
        return dest
    if src.exists():
        try:
            shutil.copy2(src, dest)
            return dest
        except Exception as exc:
            logger.warning(f"Could not copy extra_conformation_restraints from {src}: {exc}")
            return None

    logger.warning(
        f"extra_conformation_restraints missing at {src} and no stored copy under {dest}"
    )
    return None


def run_from_yaml(
    path: Path | str,
    on_failure: Literal["prune", "raise", "retry"] = None,
    run_overrides: Dict[str, Any] | None = None,
) -> None:
    """Execute a BATTER workflow described by a YAML file."""
    path = Path(path)
    logger.info(f"Starting BATTER run from {path}")

    # Config must load successfully before email settings are available.
    rc = RunConfig.load(path)
    run_state: dict[str, Any] = {
        "run_id": None,
        "run_dir": Path(getattr(rc.run, "output_folder", path.parent)),
    }

    try:
        _run_from_yaml_impl(
            path,
            rc,
            on_failure=on_failure,
            run_overrides=run_overrides,
            run_state=run_state,
        )
    except Exception as exc:
        _notify_run_failure(
            rc,
            run_state.get("run_id"),
            run_state.get("run_dir"),
            exc,
        )
        raise


def _run_from_yaml_impl(
    path: Path | str,
    rc: RunConfig,
    on_failure: Literal["prune", "raise", "retry"] = None,
    run_overrides: Dict[str, Any] | None = None,
    run_state: dict[str, Any] | None = None,
) -> None:
    """Execute a BATTER workflow described by a YAML file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the top-level run YAML file.
    on_failure : {"prune", "raise", "retry"}, optional
        Override for the failure policy applied to ligand pipelines.
    run_overrides : dict, optional
        Overrides applied to the ``run`` section (e.g., only FE preparation).
    """
    path = Path(path)

    if run_overrides:
        logger.info(f"Applying run overrides: {run_overrides}")
        rc = rc.model_copy(update={"run": rc.run.model_copy(update=run_overrides)})
    if on_failure:
        rc.run.on_failure = on_failure
    _validate_only_rbfe_network(rc)
    _preflight_required_python_packages()

    logger.info(
    "Run configuration:\n{}",
    yaml.safe_dump(rc.model_dump(mode="json"), sort_keys=False)
    )
    yaml_dir = path.parent

    # ligand params output directory
    if rc.create.param_outdir is None:
        rc.create.param_outdir = str(rc.run.output_folder / "ligand_params")
    else:
        logger.info(
            f"Using user-specified ligand param_outdir: {rc.create.param_outdir}"
        )

    sim_cfg = rc.resolved_sim_config()
    logger.info(f"Loaded simulation config for system: {sim_cfg.system_name}")

    # Backend
    if rc.backend == "slurm":
        backend = SlurmBackend()
    else:
        backend = LocalBackend()
        register_local_handlers(backend)

    # Shared System Build (system-level assets live under sys.root)
    builder = _select_system_builder(rc.protocol, rc.run.system_type)

    requested_run_id = getattr(rc.run, "run_id", "auto")
    raw_signature, raw_payload = _compute_run_signature(path, run_overrides)
    is_dd_solvent = bool({"f", "w"}.intersection(getattr(sim_cfg, "components", []) or []))

    while True:
        run_id, run_dir = select_run_id(
            rc.run.output_folder,
            rc.protocol,
            rc.create.system_name,
            requested_run_id,
        )
        if run_state is not None:
            run_state["run_id"] = run_id
            run_state["run_dir"] = run_dir
        stored_sig, sig_path = _stored_signature(run_dir)
        stored_payload = _stored_payload(run_dir)
        config_signature, config_payload = raw_signature, raw_payload
        comparable_sig = stored_sig
        mode_changed = False
        if is_dd_solvent:
            prior = stored_dd_solvent_mode(run_dir, stored_payload)
            explicit = "dd_solvent_restraint" in rc.fe_sim.model_fields_set
            mode = sim_cfg.dd_solvent_restraint if explicit or not prior else prior
            mode_changed = prior is not None and prior != mode
            if mode_changed and requested_run_id != "auto":
                raise ValueError(
                    f"DD solvent production in {run_dir} uses {prior!r}. Set "
                    f"fe_sim.dd_solvent_restraint to {prior!r} to resume, or use a fresh run ID "
                    f"for {mode!r}."
                )
            config_payload = dd_solvent_payload(raw_payload, mode)
            config_signature = hash_run_payload(config_payload)
            # Migrate an otherwise identical old hash that predates the field.
            if prior and stored_payload and stored_sig == hash_run_payload(stored_payload):
                comparable_sig = hash_run_payload(dd_solvent_payload(stored_payload, prior))
            elif prior and stored_sig == raw_signature:
                comparable_sig = config_signature
        uses_ion_guard = bool({"x", "z"}.intersection(getattr(sim_cfg, "components", ()) or ()))
        if uses_ion_guard:
            prior_guard = stored_ion_guard(run_dir)
            guard_explicit = "ion_guard" in rc.fe_sim.model_fields_set
            guard = sim_cfg.ion_guard if guard_explicit or prior_guard is None else prior_guard
            if prior_guard is not None and guard != prior_guard:
                if requested_run_id != "auto":
                    raise ValueError(f"Existing SDR ion guard is {prior_guard!r} in {run_dir}. "
                                     f"Use a fresh run ID for {guard!r}.")
                mode_changed = True
        uses_binding_com = bool({"e", "v", "z", "o", "x"}.intersection(getattr(sim_cfg, "components", ()) or ()))
        if uses_binding_com:
            prior_com = stored_receptor_com_force(run_dir)
            com_explicit = {"production_rec_com_force", "rec_com_force"} & rc.fe_sim.model_fields_set
            binding_com = sim_cfg.production_rec_com_force if com_explicit or prior_com is None else prior_com
            if prior_com is not None and binding_com != prior_com:
                if requested_run_id != "auto":
                    raise ValueError(f"Existing binding receptor COM spring is {prior_com:g} in {run_dir}. "
                                     "Use a fresh run ID to change the receptor ensemble.")
                mode_changed = True
        prep = resolve_preparation(rc, sim_cfg, yaml_dir, run_dir, raw_payload)
        different_prep = not compatible_preparation(run_dir, prep.identity)
        if different_prep and requested_run_id != "auto":
            raise ValueError(f"Preparation inputs or equilibration profile changed for {run_dir}. Use a fresh run ID.")
        if not (mode_changed or different_prep) and _resolve_signature_conflict(
            comparable_sig,
            config_signature,
            requested_run_id,
            rc.run.allow_run_id_mismatch,
            run_id=run_id,
            run_dir=run_dir,
            stored_payload=stored_payload,
            current_payload=config_payload,
        ):
            if not compatible_preparation(run_dir, prep.identity, reserve=True):
                raise ValueError(f"A concurrent run reserved different preparation inputs in {run_dir}.")
            if uses_binding_com:
                sim_cfg = sim_cfg.model_copy(update={"production_rec_com_force": binding_com})
            if uses_ion_guard:
                sim_cfg = sim_cfg.model_copy(update={"ion_guard": guard})
                logger.info("Resolved SDR ion guard in {}: {}", run_id, guard)
            if is_dd_solvent:
                pin_dd_solvent_mode(run_dir, mode)
                sim_cfg = sim_cfg.model_copy(update={"dd_solvent_restraint": mode})
                logger.info("Traditional DD solvent production mode: {}", mode)
            break
        logger.info("Configuration changed for {}; selecting a fresh execution.", run_dir)
        base_id = generate_run_id(rc.protocol, rc.create.system_name)
        requested_run_id = base_id
        sequence = 1
        while (run_dir.parent / requested_run_id).exists():
            requested_run_id = f"{base_id}-{sequence}"
            sequence += 1

    logger.info(f"Using run_id='{run_id}' under {run_dir}")
    _, sig_path = _stored_signature(run_dir)

    _preflight_rbfe_mapping_files(rc, run_dir)

    _store_run_yaml_copy(run_dir, path)
    _store_run_metadata(
        run_dir,
        protocol=rc.protocol,
        backend=rc.backend,
        system_name=rc.create.system_name,
        run_id=run_id,
    )

    # Ligands
    lig_original_names: Dict[str, str] = {}
    staged_lig_map = {} if prep.identity else discover_staged_ligands(run_dir)
    stored_names = _load_stored_ligand_names(run_dir)
    requested_lig_map: Dict[str, Path] = {}
    requested_original_names: Dict[str, str] = {}
    if prep.identity:
        stage_preparation_inputs(prep)
        for key in ("protein_input", "system_input", "system_coordinate",
                    "extra_conformation_restraints"):
            if key in prep.staged:
                setattr(rc.create, key, prep.staged[key])
        requested_original_names = prep.ligand_names
        requested_lig_map = {
            name: prep.staged[f"ligand/{name}"] for name in requested_original_names
        }
    else:
        try:
            requested_lig_map, requested_original_names = resolve_ligand_map(rc, yaml_dir)
        except Exception as exc:
            if not staged_lig_map:
                raise
            logger.debug(
                "Could not resolve current ligand input; resuming from staged ligands only: {}",
                exc,
            )

    if staged_lig_map:
        if requested_lig_map:
            _raise_if_existing_ligand_input_changed(
                run_dir=run_dir,
                staged_lig_map=staged_lig_map,
                requested_lig_map=requested_lig_map,
                stored_payload=stored_payload,
                current_payload=config_payload,
            )
            if not _load_resolved_ligand_input(run_dir):
                _store_resolved_ligand_input(run_dir, requested_lig_map)
        lig_map = dict(staged_lig_map)
        lig_original_names = dict(stored_names)
        if lig_original_names:
            logger.debug(
                "Loaded {} original ligand names from {}",
                len(lig_original_names),
                _ligand_names_path(run_dir),
            )

        for name in lig_map:
            if name in requested_original_names:
                lig_original_names[name] = requested_original_names.get(name, name)

        logger.info(
            f"Resuming with {len(staged_lig_map)} staged ligand(s) discovered under {run_dir}"
        )
        if lig_original_names:
            _store_ligand_names(run_dir, lig_original_names)
    else:
        # Use verified native inputs or the freshly resolved legacy source files.
        lig_map = requested_lig_map
        lig_original_names = requested_original_names
        if lig_original_names:
            _store_ligand_names(run_dir, lig_original_names)
        if not prep.identity:
            _store_resolved_ligand_input(run_dir, lig_map)
        elif not _load_resolved_ligand_input(run_dir):
            _store_resolved_ligand_input(run_dir, {
                name: prep.paths[f"ligand/{name}"] for name in lig_map
            })
    rc.create.ligand_paths = {k: str(v) for k, v in lig_map.items()}

    # Build system-prep params exactly once (after run_dir is known)
    extra_conf_path = prep.staged.get("extra_conformation_restraints") or _materialize_extra_conf_restraints(
        rc.create.extra_conformation_restraints, run_dir, yaml_dir
    )
    sys_params = {
        "protocol": rc.protocol,
        "param_outdir": str(rc.create.param_outdir),
        "system_name": rc.create.system_name,
        "protein_input": str(rc.create.protein_input),
        "membrane_build": rc.create.membrane_build.model_dump() if rc.create.membrane_build else None,
        "receptor_prep": rc.create.receptor_prep.model_dump() if rc.create.receptor_prep else None,
        "system_input": str(rc.create.system_input) if rc.create.system_input else None,
        "system_coordinate": (
            str(rc.create.system_coordinate) if rc.create.system_coordinate else None
        ),
        "ligand_paths": rc.create.ligand_paths,
        "anchor_atoms": list(rc.create.anchor_atoms or []),
        "protein_align": str(rc.create.protein_align),
        "lipid_mol": list(rc.create.lipid_mol or []),
        "other_mol": list(rc.create.other_mol or []),
        "ligand_ff": rc.create.ligand_ff,
        "receptor_ff": rc.create.receptor_ff,
        "lipid_ff": rc.create.lipid_ff,
        "retain_lig_prot": bool(rc.create.retain_lig_prot),
        "charge": rc.create.param_charge,
        "yaml_dir": str(yaml_dir),
        "extra_restraints": rc.create.extra_restraints,
        "extra_restraint_fc": rc.create.extra_restraint_fc,
        "extra_conformation_restraints": extra_conf_path
        or rc.create.extra_conformation_restraints,
    }
    if _is_rbfe_protocol(rc.protocol):
        sys_params["rbfe"] = (
            rc.rbfe.model_dump(mode="json", exclude_none=True)
            if rc.rbfe is not None
            else {}
        )

    base_meta = {}
    if _is_rbfe_protocol(rc.protocol):
        base_meta["mode"] = "RBFE"
    sys_exec = SimSystem(name=rc.create.system_name, root=run_dir, meta=base_meta)
    sys_exec = builder.build(sys_exec, rc.create)
    sig_path.parent.mkdir(parents=True, exist_ok=True)
    sig_path.write_text(config_signature + "\n")
    _payload_path(run_dir).write_text(
        json.dumps(config_payload, sort_keys=True, indent=2)
    )

    # Per-execution run directory (auto-resume latest when 'auto')
    logger.add(run_dir / "batter.run.log", level="DEBUG")

    dry_run = rc.run.dry_run
    if dry_run:
        logger.warning("DRY RUN mode enabled: no SLURM jobs will be submitted.")

    # SLURM manager (registry per execution)
    slurm_flags = rc.run.slurm.to_sbatch_flags() if rc.run.slurm else None
    batch_mode = bool(getattr(rc.run, "batch_mode", False))
    if batch_mode:
        raise NotImplementedError('batch mode not implemented')
    batch_poll = 10.0 if batch_mode else 60.0
    registry_file = None if batch_mode else _slurm_registry_path(run_dir)
    job_mgr = SlurmJobManager(
        poll_s=batch_poll,
        max_retries=3,
        resubmit_backoff_s=30,
        registry_file=registry_file,
        dry_run=dry_run,
        sbatch_flags=slurm_flags,
        #batch_mode=batch_mode,
        #batch_gpus=getattr(rc.run, "batch_gpus", None),
        #gpus_per_task=getattr(rc.run, "batch_gpus_per_task", 1),
        #srun_extra=getattr(rc.run, "batch_srun_extra", None),
        max_active_jobs=rc.run.max_active_jobs,
        partition=rc.run.slurm.partition if rc.run.slurm else None,
    )

    # Build pipeline with explicit sys_params
    tpl = select_pipeline(
        rc.protocol,
        sim_cfg,
        rc.run.only_fe_preparation,
        sys_params=sys_params,
        partition=rc.run.slurm.partition if rc.run.slurm else None,
        store_debug_files=bool(getattr(rc.run, "store_debug_files", False)),
    )

    # Run parent-only steps at run_dir by using a run-scoped SimSystem
    run_sys = SimSystem(
        name=f"{sys_exec.name}:{run_id}",
        root=run_dir,
        protein=sys_exec.protein,
        topology=sys_exec.topology,
        coordinates=sys_exec.coordinates,
        ligands=tuple(),  # parent steps don't need per-ligand sdf
        lipid_mol=sys_exec.lipid_mol,
        other_mol=sys_exec.other_mol,
        anchors=sys_exec.anchors,
        meta=sys_exec.meta,
    )
    # Stage ligands under this execution
    lig_root = run_dir / "simulations"
    lig_root.mkdir(parents=True, exist_ok=True)
    for lig_name, lig_path in lig_map.items():
        sub = lig_root / lig_name / "inputs"
        if not (sub / f"ligand{Path(lig_path).suffix}").exists():
            builder.make_child_for_ligand(sys_exec, lig_name, lig_path)
    logger.debug(f"Staged {len(lig_map)} ligand subsystems under {lig_root}")

    parent_failure = False
    parent_only = Pipeline(
        [step for step in tpl.ordered_steps() if step.name in _PARENT_ONLY_STEP_NAMES]
    )
    if parent_only.ordered_steps():
        names = [s.name for s in parent_only.ordered_steps()]
        logger.debug(f"Executing parent-only steps at {run_dir}: {names}")
        for step in parent_only.ordered_steps():
            if _parent_phase_done_for_ligands(run_sys, step.name, lig_map):
                logger.info(f"[skip] {step.name}: finished.")
                continue
            try:
                step_params = step.params
                if isinstance(step_params, dict):
                    step_params = dict(step_params)
                    step_params["on_failure"] = rc.run.on_failure
                elif hasattr(step_params, "copy_with"):
                    step_params = step_params.copy_with(on_failure=rc.run.on_failure)
                backend.run(step, run_sys, step_params)
            except Exception as exc:
                if step.name == "param_ligands" and (rc.run.on_failure or "").lower() in {"prune", "retry"}:
                    parent_failure = True
                    logger.error(
                        "[param_ligands] encountered error with on_failure={}: {} — continuing with successful ligands only.",
                        rc.run.on_failure,
                        exc,
                    )
                    break
                raise

    config_dir = run_dir / "artifacts" / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    overrides_path = config_dir / "sim_overrides.json"
    sim_cfg_updated = sim_cfg

    if _is_rbfe_protocol(rc.protocol):
        rbfe_network_path = config_dir / "rbfe_network.json"
        if not rbfe_network_path.exists():
            from batter.config.run import RBFENetworkArgs
            from batter.orchestrate.state_registry import register_phase_state

            rbfe_cfg = rc.rbfe or RBFENetworkArgs()
            _build_rbfe_network_plan(
                list(lig_map.keys()),
                lig_map,
                rbfe_cfg,
                config_dir,
                protocol=rc.protocol,
            )
            marker = config_dir / "prepare_rbfe.ok"
            marker.write_text("ok\n")
            register_phase_state(
                run_dir,
                "prepare_rbfe",
                required=[
                    [
                        "artifacts/config/rbfe_network.json",
                        "artifacts/config/prepare_rbfe.ok",
                    ]
                ],
                success=[
                    [
                        "artifacts/config/rbfe_network.json",
                        "artifacts/config/prepare_rbfe.ok",
                    ]
                ],
            )
        _require_rbfe_network_file(config_dir)
        if bool(getattr(rc.run, "only_rbfe_network", False)):
            _log_rbfe_network_review_note(run_dir)
            return
        _require_rbfe_network_has_pairs(config_dir)
    if overrides_path.exists():
        upd = json.loads(overrides_path.read_text()) or {}
        if is_dd_solvent and upd.get("dd_solvent_restraint", sim_cfg.dd_solvent_restraint) != sim_cfg.dd_solvent_restraint:
            raise ValueError(f"Conflicting DD solvent restraint override in {overrides_path}.")
        sim_cfg_updated = sim_cfg.model_copy(
            update={k: v for k, v in upd.items() if v is not None}
        )

    # system_prep may have detected lipids absent from the initial configuration.
    sim_cfg_updated.validate_rocklin_environment()

    from batter.config.io import write_yaml_config

    write_yaml_config(sim_cfg_updated, config_dir / "sim.resolved.yaml")

    per_lig = _build_per_ligand_pipeline(tpl, sim_cfg_updated)
    phase_prepare_equil = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["prepare_equil"])
    phase_equil = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["equil"])
    phase_equil_analysis = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["equil_analysis"])
    phase_pre_prepare_fe = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["pre_prepare_fe"])
    phase_pre_fe_equil = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["pre_fe_equil"])
    phase_prepare_fe = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["prepare_fe"])
    phase_fe_equil = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["fe_equil"])
    phase_fe = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["fe"])
    phase_analyze = _select_phase_pipeline(per_lig, _PHASE_STEP_NAMES["analyze"])

    param_idx_path = run_dir / "artifacts" / "ligand_params" / "index.json"
    if not param_idx_path.exists():
        if parent_failure and (rc.run.on_failure or "").lower() in {"prune", "retry"}:
            logger.warning(
                "Parametrization failed and no ligand param index was written; continuing with 0 ligands due to on_failure={}.",
                rc.run.on_failure,
            )
            param_index = {"ligands": []}
        else:
            raise FileNotFoundError(f"Missing ligand param index: {param_idx_path}")
    else:
        param_index = json.loads(param_idx_path.read_text())
    param_dir_dict = {e["residue_name"]: e["store_dir"] for e in param_index["ligands"]}

    lig_resname_map = {}
    for entry in param_index["ligands"]:
        lig = entry.get("ligand")
        resn = entry.get("residue_name")
        lig_resname_map[lig] = resn

    children_all: List[SimSystem] = []
    for lig_name, resn in lig_resname_map.items():
        d = run_dir / "simulations" / lig_name
        child_meta = sys_exec.meta.merge(
            ligand=lig_name,
            residue_name=resn,
            param_dir_dict=param_dir_dict,
        )
        children_all.append(
            SimSystem(
                name=f"{sys_exec.name}:{lig_name}:{run_id}",
                root=d,
                protein=sys_exec.protein,
                topology=sys_exec.topology,
                coordinates=sys_exec.coordinates,
                ligands=tuple([d / "inputs" / "ligand.sdf"]),
                lipid_mol=sys_exec.lipid_mol,
                other_mol=sys_exec.other_mol,
                anchors=sys_exec.anchors,
                meta=child_meta,
            )
        )
    children = children_all
    fe_children_all: List[SimSystem] = children_all
    if getattr(rc.run, "clean_failures", False):
        _clear_failure_markers(run_dir)

    # --------------------
    # PHASE 1: prepare_equil (parallel)
    # --------------------
    if phase_prepare_equil.ordered_steps():
        children, should_exit = _run_phase_with_failure_policy(
            phase_prepare_equil,
            children,
            "prepare_equil",
            backend,
            max_workers=rc.run.max_workers,
            on_failure=rc.run.on_failure,
        )
        if should_exit:
            return
    else:
        logger.info("[skip] prepare_equil: no steps in this protocol.")

    # --------------------
    # PHASE 2: equil (parallel) → must COMPLETE for all ligands
    # --------------------
    def _inject_mgr(
        p: Pipeline, stage_name: str, extra_payload: dict[str, Any] | None = None
    ) -> Pipeline:
        job_mgr.set_stage(stage_name)
        patched = []
        for s in p.ordered_steps():
            base_payload = s.payload or StepPayload()
            updates = {"job_mgr": job_mgr, "job_stage": stage_name}
            if rc.run.max_active_jobs is not None:
                updates["max_active_jobs"] = rc.run.max_active_jobs
            updates["batch_mode"] = batch_mode
            updates["batch_run_root"] = run_dir / "batch_run"
            updates["batch_gpus"] = getattr(rc.run, "batch_gpus", None)
            updates["batch_gpus_per_task"] = getattr(rc.run, "batch_gpus_per_task", 1)
            if extra_payload:
                updates.update(extra_payload)
            payload = base_payload.copy_with(**updates)
            patched.append(Step(name=s.name, requires=s.requires, payload=payload))
        return Pipeline(patched)

    def _inject_payload(p: Pipeline, **updates: Any) -> Pipeline:
        patched = []
        for s in p.ordered_steps():
            base_payload = s.payload or StepPayload()
            payload = base_payload.copy_with(**updates)
            patched.append(Step(name=s.name, requires=s.requires, payload=payload))
        return Pipeline(patched)

    phase_equil = _inject_mgr(phase_equil, "equil")
    if phase_equil.ordered_steps():
        children, should_exit = _run_phase_with_failure_policy(
            phase_equil,
            children,
            "equil",
            backend,
            max_workers=1,
            on_failure=rc.run.on_failure,
            job_mgr=job_mgr,
            dry_run=dry_run,
            dry_run_message="[DRY-RUN] Reached first SLURM submission point (equil). Exiting without submitting.",
        )
        if should_exit:
            return
    else:
        logger.info("[skip] equil: no steps in this protocol.")

    # --------------------
    # PHASE 2.5: equil_analysis (parallel) → prune UNBOUND if requested
    # --------------------
    # prune UNBOUND ligands before FE prep
    unbound_children: list[SimSystem] = []

    def _filter_bound(children_list):
        keep = []
        for c in children_list:
            if (c.root / "equil" / "UNBOUND").exists():
                lig = c.meta.get("ligand", c.name)
                logger.warning(f"Pruning UNBOUND ligand after equil: {lig}")
                unbound_children.append(c)
                continue
            keep.append(c)
        return keep

    if phase_equil_analysis.ordered_steps():
        children, should_exit = _run_phase_with_failure_policy(
            phase_equil_analysis,
            children,
            "equil_analysis",
            backend,
            max_workers=rc.run.max_workers,
            on_failure=rc.run.on_failure,
        )
        if should_exit:
            return
        children = _filter_bound(children)
    else:
        logger.info("[skip] equil_analysis: no steps in this protocol.")

    # --------------------
    # PHASE 2.6: pre_prepare_fe (RBFE ligand prep) → z-1 only
    # --------------------
    if phase_pre_prepare_fe.ordered_steps():
        phase_pre_prepare_fe = _inject_payload(
            phase_pre_prepare_fe,
            components=["z"],
            component_lambdas={"z": [0.0]},
            phase_name="pre_prepare_fe",
        )
        children, should_exit = _run_phase_with_failure_policy(
            phase_pre_prepare_fe,
            children,
            "pre_prepare_fe",
            backend,
            max_workers=rc.run.max_workers,
            on_failure=rc.run.on_failure,
        )
        if should_exit:
            return
    else:
        logger.info("[skip] pre_prepare_fe: no steps in this protocol.")

    # --------------------
    # PHASE 2.7: pre_fe_equil → must COMPLETE for all ligands
    # --------------------
    phase_pre_fe_equil = _inject_mgr(
        phase_pre_fe_equil,
        "pre_fe_equil",
        extra_payload={
            "components": ["z"],
            "phase_name": "pre_fe_equil",
            "extra_env": {"SKIP_WINDOW_EQ": "1"},
        },
    )
    if phase_pre_fe_equil.ordered_steps():
        children, should_exit = _run_phase_with_failure_policy(
            phase_pre_fe_equil,
            children,
            "pre_fe_equil",
            backend,
            max_workers=1,
            on_failure=rc.run.on_failure,
            job_mgr=job_mgr,
            dry_run=dry_run,
            dry_run_message="[DRY-RUN] Reached first SLURM submission point (pre_fe_equil). Exiting without submitting.",
        )
        if should_exit:
            return
        if not bool(getattr(rc.run, "store_debug_files", False)):
            for child in children:
                cleanup_fe_equil_after_success(
                    child.root / "pre_fe",
                    components=["z"],
                )
    else:
        logger.info("[skip] pre_fe_equil: no steps in this protocol.")

    # --------------------
    # RBFE: build transformation systems (pairs) after pre_fe_equil
    # --------------------
    if _is_rbfe_protocol(rc.protocol):
        from batter.rbfe import RBFENetwork
        from batter.config.utils import sanitize_ligand_name
        from batter.config.run import RBFENetworkArgs

        available = [c.meta.get("ligand") for c in children if c.meta.get("ligand")]
        if len(available) < 2:
            raise RuntimeError(
                "RBFE requires at least two ligands that completed equilibration."
            )
        available = [sanitize_ligand_name(x) for x in available]
        available_set = set(available)

        rbfe_network_path = config_dir / "rbfe_network.json"
        if rbfe_network_path.exists():
            payload = json.loads(rbfe_network_path.read_text())
        else:
            rbfe_cfg = rc.rbfe or RBFENetworkArgs()
            payload = _build_rbfe_network_plan(
                list(lig_map.keys()),
                lig_map,
                rbfe_cfg,
                config_dir,
                protocol=rc.protocol,
            )

        rbfe_cfg = rc.rbfe or RBFENetworkArgs()
        payload = _maybe_regenerate_rbfe_network_after_pruning(
            available_ligands=available,
            lig_map=lig_map,
            payload=payload,
            rbfe_cfg=rbfe_cfg,
            config_dir=config_dir,
            protocol=rc.protocol,
        )

        pairs = payload.get("pairs") or []
        if not pairs:
            raise RuntimeError("RBFE mapping produced no ligand pairs.")

        cleaned_pairs = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise RuntimeError(f"RBFE mapping entries must be 2-tuples; got {pair!r}.")
            cleaned_pairs.append(
                (
                    sanitize_ligand_name(str(pair[0])),
                    sanitize_ligand_name(str(pair[1])),
                )
            )

        pruned = [
            p
            for p in cleaned_pairs
            if p[0] in available_set and p[1] in available_set
        ]
        if not pruned:
            raise RuntimeError(
                "RBFE mapping does not include any pairs among ligands that "
                "completed equilibration/pre-FE preparation."
            )
        if len(pruned) != len(cleaned_pairs):
            logger.warning(
                "Pruned %d stale RBFE pair(s) referencing unavailable ligand(s).",
                len(cleaned_pairs) - len(pruned),
            )
        cleaned_pairs = pruned

        network = RBFENetwork.from_ligands(available, mapping_fn=lambda _: cleaned_pairs)
        atom_mapper = str(
            payload.get("atom_mapper")
            or getattr(rc.rbfe, "atom_mapper", "kartograf")
            or "kartograf"
        ).lower()
        payload_mapper_options = payload.get("mapper_options")
        if isinstance(payload_mapper_options, dict):
            mapper_options = {
                "kartograf": _options_dict(payload_mapper_options.get("kartograf")),
                "lomap": _options_dict(payload_mapper_options.get("lomap")),
            }
        else:
            mapper_options = _rbfe_mapper_options(rc.rbfe)
        payload_atom_mapper_options = payload.get("atom_mapper_options")
        if isinstance(payload_atom_mapper_options, dict):
            atom_mapper_options = _options_dict(payload_atom_mapper_options)
        else:
            atom_mapper_options = mapper_options.get(atom_mapper, {})

        # Build transformation systems under simulations/transformations/
        trans_root = run_dir / "simulations" / "transformations"
        trans_root.mkdir(parents=True, exist_ok=True)
        rbfe_children: List[SimSystem] = []

        for ref, alt in network.pairs:
            pair_id = f"{ref}~{alt}"
            pair_dir = trans_root / pair_id
            inputs_dir = pair_dir / "inputs"
            inputs_dir.mkdir(parents=True, exist_ok=True)

            ref_src = Path(lig_map[ref])
            alt_src = Path(lig_map[alt])
            ref_dst = inputs_dir / f"{ref}{ref_src.suffix}"
            alt_dst = inputs_dir / f"{alt}{alt_src.suffix}"
            if not ref_dst.exists():
                shutil.copy2(ref_src, ref_dst)
            if not alt_dst.exists():
                shutil.copy2(alt_src, alt_dst)

            resn_ref = lig_resname_map.get(ref)
            resn_alt = lig_resname_map.get(alt)
            if not resn_ref or not resn_alt:
                raise RuntimeError(
                    f"Missing residue names for RBFE pair {pair_id}: {ref}={resn_ref}, {alt}={resn_alt}."
                )

            pair_meta = sys_exec.meta.merge(
                ligand=pair_id,
                residue_name=resn_ref,
                mode="RBFE",
                param_dir_dict=param_dir_dict,
                pair_id=pair_id,
                ligand_ref=ref,
                ligand_alt=alt,
                residue_ref=resn_ref,
                residue_alt=resn_alt,
                input_ref=str(ref_dst),
                input_alt=str(alt_dst),
                prepared_mapping_dir=str(config_dir / "rbfe_mappings" / pair_id),
                atom_mapper=atom_mapper,
                atom_mapper_options=atom_mapper_options,
                kartograf_options=mapper_options.get("kartograf", {}),
                lomap_options=mapper_options.get("lomap", {}),
            )

            rbfe_children.append(
                SimSystem(
                    name=f"{sys_exec.name}:{pair_id}:{run_id}",
                    root=pair_dir,
                    protein=sys_exec.protein,
                    topology=sys_exec.topology,
                    coordinates=sys_exec.coordinates,
                    ligands=tuple([ref_dst, alt_dst]),
                    lipid_mol=sys_exec.lipid_mol,
                    other_mol=sys_exec.other_mol,
                    anchors=sys_exec.anchors,
                    meta=pair_meta,
                )
            )

        # Switch to transformation systems for FE stages/results
        children = rbfe_children
        fe_children_all = rbfe_children
    
    # --------------------
    # PHASE 3: prepare_fe (parallel)
    # --------------------
    if phase_prepare_fe.ordered_steps():
        children, should_exit = _run_phase_with_failure_policy(
            phase_prepare_fe,
            children,
            "prepare_fe",
            backend,
            max_workers=rc.run.max_workers,
            on_failure=rc.run.on_failure,
        )
        if should_exit:
            return
    else:
        logger.info("[skip] prepare_fe: no steps in this protocol.")

    # --------------------
    # PHASE 4: fe_equil → must COMPLETE for all ligands
    # --------------------
    final_components = list(getattr(sim_cfg_updated, "components", []) or [])
    phase_fe_equil = _inject_mgr(
        phase_fe_equil,
        "fe_equil",
        extra_payload={"components": final_components},
    )
    if phase_fe_equil.ordered_steps():
        children, should_exit = _run_phase_with_failure_policy(
            phase_fe_equil,
            children,
            "fe_equil",
            backend,
            max_workers=1,
            on_failure=rc.run.on_failure,
            job_mgr=job_mgr,
            dry_run=dry_run,
            dry_run_message="[DRY-RUN] Reached first SLURM submission point (fe_equil). Exiting without submitting.",
        )
        if should_exit:
            return
        if not bool(getattr(rc.run, "store_debug_files", False)):
            for child in children:
                cleanup_fe_equil_after_success(
                    child.root / "fe",
                    components=final_components,
                )
    else:
        logger.info("[skip] fe_equil: no steps in this protocol.")

    # --------------------
    # PHASE 5: fe → must COMPLETE for all ligands
    # --------------------
    phase_fe = _inject_mgr(
        phase_fe,
        "fe",
        extra_payload={"components": final_components},
    )
    has_fe_phase = bool(phase_fe.ordered_steps())
    if has_fe_phase:
        children, should_exit = _run_phase_with_failure_policy(
            phase_fe,
            children,
            "fe",
            backend,
            max_workers=1,
            on_failure=rc.run.on_failure,
            job_mgr=job_mgr,
            dry_run=dry_run,
            dry_run_message="[DRY-RUN] Reached first SLURM submission point (fe). Exiting without submitting.",
        )
        if should_exit:
            return
    else:
        logger.info("[skip] fe: no steps in this protocol.")

    # --------------------
    # PHASE 6: analyze (parallel)
    # --------------------
    def _inject_analysis_workers(p: Pipeline) -> Pipeline:
        default_analysis_workers = _analysis_inner_workers(
            requested_workers=rc.run.max_workers,
            n_ligands=len(children),
        )
        logger.debug(
            "Analysis worker layout: outer max_workers={}, ligands={}, "
            "inner analysis_n_workers={}",
            rc.run.max_workers,
            len(children),
            default_analysis_workers,
        )
        patched = []
        for s in p.ordered_steps():
            base_payload = s.payload or StepPayload()
            analysis_workers = base_payload.get(
                "analysis_n_workers", default_analysis_workers
            )
            payload = base_payload.copy_with(analysis_n_workers=analysis_workers)
            patched.append(Step(name=s.name, requires=s.requires, payload=payload))
        return Pipeline(patched)

    phase_analyze = _inject_analysis_workers(phase_analyze)
    if phase_analyze.ordered_steps():
        children, should_exit = _run_phase_with_failure_policy(
            phase_analyze,
            children,
            "analyze",
            backend,
            max_workers=rc.run.max_workers,
            on_failure=rc.run.on_failure,
        )
        if should_exit:
            return
    else:
        logger.info("[skip] analyze: no steps in this protocol.")

    # --------------------
    # FE record save
    # --------------------
    if not has_fe_phase:
        no_fe_reason = (
            "FE production skipped (--only-equil)"
            if rc.run.only_fe_preparation
            else "FE production not included for this protocol"
        )
        logger.info(f"{no_fe_reason}; ending run without FE record export.")
        no_fe_phase_names = [
            name
            for name, phase_obj in (
                ("prepare_equil", phase_prepare_equil),
                ("equil", phase_equil),
                ("equil_analysis", phase_equil_analysis),
                ("pre_prepare_fe", phase_pre_prepare_fe),
                ("pre_fe_equil", phase_pre_fe_equil),
                ("prepare_fe", phase_prepare_fe),
                ("fe_equil", phase_fe_equil),
            )
            if phase_obj.ordered_steps()
        ]
        _notify_no_fe_record_completion(
            rc,
            run_id,
            run_dir,
            unbound_children,
            no_fe_reason,
            children_all=fe_children_all,
            children_survived=children,
            final_components=final_components,
            phase_names=no_fe_phase_names,
        )
        return

    store = ArtifactStore(rc.run.output_folder)
    repo = FEResultsRepository(store)
    analysis_start_step = sim_cfg_updated.analysis_start_step
    if analysis_start_step is not None:
        analysis_start_step = int(analysis_start_step)
    failures: list[tuple[str, str, str]] = []
    if not _is_rbfe_protocol(rc.protocol):
        for child in unbound_children:
            ligand = child.meta["ligand"]
            reason = "UNBOUND detected during equilibration"
            canonical_smiles, original_name, original_path = extract_ligand_metadata(
                child, lig_original_names
            )
            repo.record_failure(
                run_id=run_id,
                ligand=ligand,
                system_name=sim_cfg_updated.system_name,
                temperature=sim_cfg_updated.temperature,
                status="unbound",
                reason=reason,
                canonical_smiles=canonical_smiles,
                original_name=original_name,
                original_path=original_path,
                protocol=rc.protocol,
                analysis_start_step=analysis_start_step,
            )
            failures.append((ligand, "unbound", reason))
    failures.extend(
        save_fe_records(
            run_dir=run_dir,
            run_id=run_id,
            children_all=fe_children_all,
            sim_cfg_updated=sim_cfg_updated,
            repo=repo,
            protocol=rc.protocol,
            analysis_start_step=analysis_start_step,
        )
    )

    if failures:
        failed = ", ".join(
            [f"{n} ({status}: {reason})" for n, status, reason in failures]
        )
        logger.warning(f"{len(failures)} ligand(s) had post-run issues: {failed}")
    if _is_rbfe_protocol(rc.protocol):
        try:
            from batter.analysis.cinnabar import auto_write_rbfe_cinnabar_for_run

            cinnabar_export = auto_write_rbfe_cinnabar_for_run(
                rc.run.output_folder,
                run_id,
                x_convergence_filter=sim_cfg_updated.cinnabar_x_convergence_filter,
                x_convergence_fallback_filter=(
                    sim_cfg_updated.cinnabar_x_convergence_fallback_filter
                ),
            )
            logger.info(
                f"Wrote RBFE Cinnabar bundle for run '{run_id}' to {cinnabar_export['output_dir']}."
            )
            if cinnabar_export.get("absolute_warning"):
                logger.warning(str(cinnabar_export["absolute_warning"]))
            if cinnabar_export.get("replicate_note"):
                logger.info(str(cinnabar_export["replicate_note"]))
        except Exception as exc:
            logger.warning(
                f"Automatic RBFE Cinnabar export failed for run '{run_id}': {exc}"
            )
    summary_table = _build_run_summary_table(repo, run_id)
    if summary_table:
        logger.info(f"Final FE summary for run '{run_id}':\n{summary_table}")
    else:
        logger.warning(
            f"No FE summary rows found for run '{run_id}' after FE record export."
        )
    logger.success(
        f"All phases completed {run_dir}. FE records saved to repository {rc.run.output_folder}/results/."
    )

    _notify_run_completion(rc, run_id, run_dir, failures, summary_table=summary_table)


def _notify_run_completion(
    rc: RunConfig,
    run_id: str,
    run_dir: Path,
    failures: list[tuple[str, str, str]],
    summary_table: str | None = None,
    fe_records_exported: bool = True,
    completion_note: str | None = None,
) -> None:
    _notify_run_status(
        rc,
        status="completed",
        run_id=run_id,
        run_dir=run_dir,
        failures=failures,
        summary_table=summary_table,
        fe_records_exported=fe_records_exported,
        completion_note=completion_note,
    )


def _notify_no_fe_record_completion(
    rc: RunConfig,
    run_id: str,
    run_dir: Path,
    unbound_children: Sequence[SimSystem],
    reason: str,
    *,
    children_all: Sequence[SimSystem] | None = None,
    children_survived: Sequence[SimSystem] | None = None,
    final_components: Sequence[str] | None = None,
    phase_names: Sequence[str] | None = None,
) -> None:
    failures = _no_fe_record_completion_failures(
        unbound_children,
        children_all=children_all,
        children_survived=children_survived,
        final_components=final_components,
        phase_names=phase_names,
    )
    if failures:
        failed = ", ".join(
            [
                f"{n} ({status}: {failure_reason})"
                for n, status, failure_reason in failures
            ]
        )
        logger.warning(f"{len(failures)} ligand(s) had post-run issues: {failed}")
    _notify_run_completion(
        rc,
        run_id,
        run_dir,
        failures,
        fe_records_exported=False,
        completion_note=f"{reason}; no FE records were exported.",
    )


_NO_FE_DEFAULT_PHASES = (
    "prepare_equil",
    "equil",
    "equil_analysis",
    "pre_prepare_fe",
    "pre_fe_equil",
    "prepare_fe",
    "fe_equil",
)
_NO_FE_PHASE_LABELS = {
    "prepare_equil": "equilibration preparation",
    "equil": "equilibration",
    "equil_analysis": "equilibration analysis",
    "pre_prepare_fe": "pre-FE preparation",
    "pre_fe_equil": "pre-FE equilibration",
    "prepare_fe": "FE preparation",
    "fe_equil": "FE equilibration",
}


def _no_fe_record_completion_failures(
    unbound_children: Sequence[SimSystem],
    *,
    children_all: Sequence[SimSystem] | None = None,
    children_survived: Sequence[SimSystem] | None = None,
    final_components: Sequence[str] | None = None,
    phase_names: Sequence[str] | None = None,
) -> list[tuple[str, str, str]]:
    failures: dict[str, tuple[str, str, str]] = {}

    def add(child: SimSystem, status: str, reason: str) -> None:
        ligand = str(child.meta.get("ligand", child.name))
        failures.setdefault(ligand, (ligand, status, reason))

    for child in unbound_children:
        add(child, "unbound", "UNBOUND detected during equilibration")

    if children_all is None:
        return list(failures.values())

    survived_roots = {
        str(Path(child.root).resolve())
        for child in (children_survived or [])
    }
    phases = tuple(phase_names or _NO_FE_DEFAULT_PHASES)
    for child in children_all:
        ligand = str(child.meta.get("ligand", child.name))
        if ligand in failures:
            continue
        if str(Path(child.root).resolve()) in survived_roots:
            continue
        classified = _classify_no_fe_child_failure(
            child,
            phase_names=phases,
            final_components=final_components,
        )
        if classified is not None:
            status, reason = classified
        else:
            status, reason = (
                "failed",
                "Ligand did not complete the requested equilibration workflow",
            )
        add(child, status, reason)
    return list(failures.values())


def _classify_no_fe_child_failure(
    child: SimSystem,
    *,
    phase_names: Sequence[str],
    final_components: Sequence[str] | None = None,
) -> tuple[str, str] | None:
    if (child.root / "equil" / "UNBOUND").exists():
        return "unbound", "UNBOUND detected during equilibration"

    for phase_name in phase_names:
        components = _no_fe_components_for_phase(
            child.root,
            phase_name,
            final_components=final_components,
        )
        spec = get_phase_state(child.root, phase_name)
        if _no_fe_marker_spec_satisfied(
            child.root,
            spec.failure,
            components=components,
        ):
            return (
                "failed",
                f"{_NO_FE_PHASE_LABELS.get(phase_name, phase_name)} failed",
            )
        success_spec = spec.success or spec.required
        if not _no_fe_marker_spec_satisfied(
            child.root,
            success_spec,
            components=components,
        ):
            return (
                "failed",
                f"{_NO_FE_PHASE_LABELS.get(phase_name, phase_name)} did not complete",
            )
    return None


def _no_fe_components_for_phase(
    root: Path,
    phase_name: str,
    *,
    final_components: Sequence[str] | None = None,
) -> list[str] | None:
    if phase_name in {"pre_prepare_fe", "pre_fe_equil"}:
        return ["z"]
    if phase_name in {"prepare_fe", "fe_equil"} and final_components:
        return [str(comp) for comp in final_components if str(comp)]
    if phase_name in {"prepare_fe", "fe_equil"}:
        fe_root = root / "fe"
        if fe_root.exists():
            comps = sorted(path.name for path in fe_root.iterdir() if path.is_dir())
            if comps:
                return comps
    return None


def _no_fe_marker_spec_satisfied(
    root: Path,
    spec: Sequence[Sequence[str]],
    *,
    components: Sequence[str] | None = None,
) -> bool:
    if not spec:
        return False
    for group in spec:
        paths: list[Path] = []
        for pattern in group:
            expanded = _expand_no_fe_marker_pattern(
                root,
                str(pattern),
                components=components,
            )
            if not expanded:
                paths = []
                break
            paths.extend(expanded)
        if paths and all(path.exists() for path in paths):
            return True
    return False


def _expand_no_fe_marker_pattern(
    root: Path,
    pattern: str,
    *,
    components: Sequence[str] | None = None,
) -> list[Path]:
    if "{comp" not in pattern:
        return [root / pattern]
    comp_values = [str(comp) for comp in (components or []) if str(comp)]
    if not comp_values:
        return []
    return [root / pattern.replace("{comp}", comp) for comp in comp_values]


def _notify_run_failure(
    rc: RunConfig,
    run_id: str | None,
    run_dir: Path | None,
    error: Exception,
) -> None:
    _notify_run_status(
        rc,
        status="failed",
        run_id=run_id,
        run_dir=run_dir,
        error=error,
    )


def _notify_run_timeout(
    rc: RunConfig,
    run_id: str | None,
    run_dir: Path | None,
    resume_command: str,
) -> None:
    """Notify the configured recipient that a Slurm manager needs resubmission."""
    _notify_run_status(
        rc,
        status="timed_out",
        run_id=run_id,
        run_dir=run_dir,
        resume_command=resume_command,
    )


def _notify_run_status(
    rc: RunConfig,
    status: Literal["completed", "failed", "timed_out"],
    run_id: str | None,
    run_dir: Path | None,
    failures: list[tuple[str, str, str]] | None = None,
    error: Exception | None = None,
    summary_table: str | None = None,
    fe_records_exported: bool = True,
    completion_note: str | None = None,
    resume_command: str | None = None,
) -> None:
    recipient = rc.run.email_on_completion
    if not recipient:
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    display_run_id = run_id or "unknown"
    if status == "failed":
        subject = f"BATTER run '{display_run_id}' of {rc.create.system_name} failed"
    elif status == "timed_out":
        subject = (
            f"BATTER run '{display_run_id}' of {rc.create.system_name} "
            "manager timed out before completion"
        )
    else:
        subject = f"BATTER run '{display_run_id}' of {rc.create.system_name} completed"
    results_path = Path(rc.run.output_folder) / "results"

    body_lines = ["Hi there!", ""]

    if status == "failed":
        body_lines.extend(
            [
                f"Your BATTER run '{rc.create.system_name}' (run_id='{display_run_id}') failed at {timestamp} UTC.",
                f"Protocol: {rc.protocol}",
                f"Last known run path: {run_dir or rc.run.output_folder}",
                "",
            ]
        )
        if error is not None:
            body_lines.extend(
                [
                    "Error:",
                    str(error),
                    "",
                ]
            )
        body_lines.append("FE records may be incomplete because the run exited early.")
    elif status == "timed_out":
        body_lines.extend(
            [
                f"The SLURM manager for your BATTER run '{rc.create.system_name}' "
                f"(run_id='{display_run_id}') reached its time limit at {timestamp} UTC.",
                "The run is not finished yet; completed work remains available on disk.",
                f"Protocol: {rc.protocol}",
                f"Last known run path: {run_dir or rc.run.output_folder}",
                "",
                "Rerun the same submission command to continue:",
                resume_command or "batter run <run.yaml> --slurm-submit",
            ]
        )
    else:
        body_lines.extend(
            [
                f"Your BATTER run '{rc.create.system_name}' (run_id='{display_run_id}') completed at {timestamp} UTC.",
                f"Protocol: {rc.protocol}",
                f"Output folder: {run_dir}",
            ]
        )
        if fe_records_exported:
            body_lines.append(f"FE records stored under: {results_path}")
        else:
            body_lines.append("FE records were not exported.")
        if completion_note:
            body_lines.append(completion_note)
        body_lines.append("")
        if failures:
            body_lines.append(
                "The following ligand(s) had post-run issues (see logs for additional context):"
            )
            for ligand, failure_status, reason in failures:
                body_lines.append(f"- {ligand} ({failure_status}): {reason}")
        else:
            body_lines.append("No ligand failures were detected.")
        if summary_table:
            body_lines.extend(
                [
                    "",
                    "Final FE summary:",
                    "",
                    summary_table,
                ]
            )

    body_lines.extend(
        [
            "",
            "Best wishes,",
            "BATTER",
        ]
    )

    message_body = "\n".join(body_lines)
    sender = rc.run.email_sender
    if not sender:
        logger.warning(
            "No sender email configured; cannot send completion notification. set `run.email_sender` in your YAML."
        )
        return
    message = (
        f"From: batter <{sender}>\n"
        f"To: {recipient}\n"
        f"Subject: {subject}\n\n"
        f"{message_body}"
    )

    try:
        with smtplib.SMTP("localhost") as smtp:
            smtp.sendmail(sender, [recipient], message)
        logger.info(f"Sent {status} notification to {recipient}")
    except SMTPException as exc:
        logger.warning(f"Failed to send {status} email to {recipient}: {exc}")
    except Exception as exc:  # pragma: no cover - best-effort notification
        logger.warning(f"Unexpected error while sending {status} email: {exc}")
