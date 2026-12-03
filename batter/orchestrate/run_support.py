"""
Helper utilities shared by orchestrator entrypoints.

This module centralises signature hashing, run_id resolution, and small bookkeeping
helpers to keep ``run.py`` focused on orchestration flow.
"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import os
import json
from pathlib import Path
from typing import Any, Dict, Tuple, Type

import yaml
from loguru import logger

from batter.utils.dd_solvent import dd_solvent_window_evidence, require_dd_solvent_mode
from batter.systems.core import SystemBuilder
from batter.systems.mabfe import MABFEBuilder
from batter.systems.masfe import MASFEBuilder


def normalize_for_hash(obj: Any) -> Any:
    """Recursively normalize a payload for stable hashing.

    Paths are coerced to strings and run-specific fields like ``output_folder`` are
    stripped so the signature only reflects the physical simulation inputs.
    """
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        drop_keys = {"output_folder"}
        return {
            str(k): normalize_for_hash(v)
            for k, v in obj.items()
            if k not in drop_keys
        }
    if isinstance(obj, (list, tuple, set)):
        return [normalize_for_hash(v) for v in obj]
    return obj


def compute_run_signature(
    yaml_path: Path,
    run_overrides: Dict[str, Any] | None,
) -> tuple[str, Dict[str, Any]]:
    """Hash the user-facing config (create/fe_sim/fe) to detect run_id reuse conflicts.

    The hash excludes the ``run`` section (including ``output_folder``) and ignores
    ``run_overrides`` because they adjust execution behaviour, not the physical
    simulation setup captured by the artifact store.
    """
    raw = Path(yaml_path).read_text()
    yaml_data = yaml.safe_load(raw) or {}
    sim_only = {k: v for k, v in yaml_data.items() if k in {"create", "fe_sim", "fe"}}
    payload = {
        "config": normalize_for_hash(sim_only),
        "run_overrides": {},  # execution knobs intentionally excluded
    }
    return hash_run_payload(payload), payload


def hash_run_payload(payload: dict) -> str:
    frozen = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(frozen).hexdigest()


def dd_solvent_payload(payload: dict, mode: str) -> dict:
    config = payload["config"]
    fe_sim = {**(config.get("fe_sim") or {}), "dd_solvent_restraint": mode}
    return {**payload, "config": {**config, "fe_sim": fe_sim}}


def pin_dd_solvent_mode(run_dir: Path, mode: str) -> None:
    """Reserve one production convention before concurrent managers can stage inputs."""
    identity = run_dir / "artifacts" / "config" / "dd_solvent_restraint"
    identity.parent.mkdir(parents=True, exist_ok=True)
    with identity.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        recorded = stream.read().strip()
        if recorded:
            require_dd_solvent_mode({recorded: identity}, mode)
        else:
            stream.write(mode + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def stored_dd_solvent_mode(run_dir: Path, recorded_payload: dict | None) -> str | None:
    """Reconcile run configuration, generated windows and retained production headers."""
    evidence = {}
    config_dir = run_dir / "artifacts" / "config"
    identity = config_dir / "dd_solvent_restraint"
    if identity.is_file():
        with identity.open() as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            recorded = stream.read().strip()
        if recorded:
            evidence[recorded] = identity
    resolved = config_dir / "sim.resolved.yaml"
    if resolved.is_file():
        data = yaml.safe_load(resolved.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"Unreadable resolved simulation configuration in {resolved}")
        components = data.get("components") or ()
        if data.get("fe_type") in {"dd", "dd-rest"} or {"f", "w"}.intersection(components):
            mode = data.get("dd_solvent_restraint", "legacy_all_atoms")
            evidence[mode] = resolved
    if recorded_payload:
        fe_sim = recorded_payload.get("config", {}).get("fe_sim") or {}
        mode = fe_sim.get("dd_solvent_restraint")
        if mode is not None:
            evidence[mode] = payload_path(run_dir)
    recorded_evidence = dict(evidence)
    for comp in ("f", "w"):
        for comp_dir in (run_dir / "simulations").glob(f"*/fe/{comp}"):
            for window in comp_dir.iterdir():
                suffix = window.name[len(comp):]
                if window.name.startswith(comp) and (suffix == "-1" or suffix.isdigit()):
                    if window.is_dir():
                        window_evidence = dd_solvent_window_evidence(window)
                        require_dd_solvent_mode({**recorded_evidence, **window_evidence}, None)
                        evidence.update(window_evidence)
    for mode, source in evidence.items():
        if mode not in {"none", "legacy_all_atoms", "unknown", "position_restrained"}:
            raise ValueError(f"Invalid DD solvent restraint {mode!r} in {source}")
    return require_dd_solvent_mode(evidence, None)


def stored_signature(run_dir: Path) -> tuple[str | None, Path]:
    sig_path = run_dir / "artifacts" / "config" / "run_config.hash"
    if sig_path.exists():
        return sig_path.read_text().strip(), sig_path
    return None, sig_path


def payload_path(run_dir: Path) -> Path:
    return run_dir / "artifacts" / "config" / "run_config.normalized.json"


def stored_payload(run_dir: Path) -> Dict[str, Any] | None:
    path = payload_path(run_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning(f"Failed to load stored run payload from {path}: {exc}")
        return None


def ligand_names_path(run_dir: Path) -> Path:
    return run_dir / "artifacts" / "ligand_names.json"


def load_stored_ligand_names(run_dir: Path) -> Dict[str, str]:
    path = ligand_names_path(run_dir)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception as exc:
            logger.warning(f"Failed to load ligand names from {path}: {exc}")
    return {}


def store_ligand_names(run_dir: Path, mapping: Dict[str, str]) -> None:
    path = ligand_names_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, sort_keys=True))


def _diff_dicts(left: Any, right: Any, prefix: str = "") -> list[tuple[str, Any, Any]]:
    if type(left) != type(right):
        return [(prefix or ".", left, right)]
    if isinstance(left, dict):
        out: list[tuple[str, Any, Any]] = []
        keys = set(left) | set(right)
        for k in sorted(keys):
            lp = prefix + ("." if prefix else "") + str(k)
            if k not in left:
                out.append((lp, None, right[k]))
            elif k not in right:
                out.append((lp, left[k], None))
            else:
                out.extend(_diff_dicts(left[k], right[k], lp))
        return out
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        out: list[tuple[str, Any, Any]] = []
        max_len = max(len(left), len(right))
        for idx in range(max_len):
            lp = prefix + f"[{idx}]"
            lval = left[idx] if idx < len(left) else None
            rval = right[idx] if idx < len(right) else None
            out.extend(_diff_dicts(lval, rval, lp))
        return out
    return [] if left == right else [(prefix or ".", left, right)]


def resolve_signature_conflict(
    stored_sig: str | None,
    config_signature: str,
    requested_run_id: str | None,
    allow_run_id_mismatch: bool,
    *,
    stored_payload: Dict[str, Any] | None,
    current_payload: Dict[str, Any] | None,
    run_id: str,
    run_dir: Path,
) -> bool:
    """Decide whether to reuse an existing run_dir given the stored signature.

    When ``requested_run_id`` is ``"auto"``, a mismatch forces creation of a new
    execution directory; otherwise a mismatch raises unless
    ``allow_run_id_mismatch`` is set.
    """
    if stored_sig is None or stored_sig == config_signature:
        return True

    diffs: list[tuple[str, Any, Any]] = []
    if stored_payload and current_payload:
        diffs = _diff_dicts(stored_payload, current_payload, prefix="config")
    diff_str = "; ".join(f"{p}: stored={l!r}, current={r!r}" for p, l, r in diffs[:8])

    if requested_run_id == "auto":
        if diffs:
            logger.info(
                "Existing execution {} does not match current configuration; differences: {}",
                run_dir,
                diff_str,
            )
        return False

    if allow_run_id_mismatch:
        msg = (
            f"Execution '{run_id}' already exists with configuration hash {stored_sig[:12]} "
            f"(current {config_signature[:12]}); continuing because --allow-run-id-mismatch is enabled."
        )
        if diffs:
            msg += f" Differences: {diff_str}"
        logger.warning(msg)
        return True

    logger.error(
        f"Execution '{run_id}' already exists with configuration hash {stored_sig[:12]} "
        f"(current {config_signature[:12]}); use a different --run-id, enable "
        f"--allow-run-id-mismatch, or update the existing run. Differences: {diff_str}"
    )
    raise RuntimeError("Run ID configuration mismatch detected.")


def _builder_info_for_protocol(protocol: str) -> tuple[Type[SystemBuilder], str]:
    name = (protocol or "abfe").lower().replace("-", "_")
    mapping: Dict[str, tuple[Type[SystemBuilder], str]] = {
        "abfe": (MABFEBuilder, "MABFE"),
        "dd": (MABFEBuilder, "MABFE"),
        "uno_dd": (MABFEBuilder, "MABFE"),
        "abfe_diff": (MABFEBuilder, "MABFE"),
        "ligand_rest": (MABFEBuilder, "MABFE"),
        "rbfe": (MABFEBuilder, "MABFE"),
        "rbfe_septop": (MABFEBuilder, "MABFE"),
        "md": (MABFEBuilder, "MABFE"),
        "asfe": (MASFEBuilder, "MASFE"),
    }
    try:
        return mapping[name]
    except KeyError:
        raise ValueError(
            f"Unsupported protocol '{protocol}' for system builder selection."
        )


def select_system_builder(protocol: str, system_type: str | None) -> SystemBuilder:
    builder_cls, expected_type = _builder_info_for_protocol(protocol)
    if system_type and system_type != expected_type:
        raise ValueError(
            f"run.system_type={system_type!r} is incompatible with protocol '{protocol}'. "
            f"Expected '{expected_type}'. Remove or update 'run.system_type'."
        )
    return builder_cls()


def select_run_id(
    sys_root: Path | str, protocol: str, system_name: str, requested: str | None
) -> Tuple[str, Path]:
    """Resolve the execution run identifier and backing directory.

    An explicit ``requested`` value is used as-is; otherwise the most recently
    modified execution directory is reused when present, and a fresh timestamped
    identifier is generated as a fallback.
    """
    runs_dir = Path(sys_root) / "executions"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if requested and requested != "auto":
        run_dir = runs_dir / requested
        run_dir.mkdir(parents=True, exist_ok=True)
        return requested, run_dir

    candidates = [p for p in runs_dir.iterdir() if p.is_dir()]
    if candidates:
        latest = max(candidates, key=lambda p: p.stat().st_mtime)
        return latest.name, latest

    rid = generate_run_id(protocol, system_name)
    run_dir = runs_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    return rid, run_dir


def generate_run_id(protocol: str, system_name: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{protocol}-{system_name}-{ts}"
