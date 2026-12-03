"""Utilities for reading and saving FE analysis results stored on disk."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Tuple, List

from loguru import logger

from batter.config.simulation import SimulationConfig
from batter.orchestrate.run_support import load_stored_ligand_names
from batter.runtime.fe_repo import FEResultsRepository, FERecord
from batter.systems.core import SimSystem


def archive_rejected_total(fe_root: Path, error: Exception) -> None:
    """Move prior aggregate outputs out of all successful lookup paths after a failed reanalysis."""
    results = fe_root / "Results"
    files = [fe_root / "analyze.ok"] + [
        results / name for name in ("Results.dat", "total_results.json", "fe_timeseries.json",
                                     "fe_timeseries.png", "rbfe_pair_summary.json")
    ]
    existing = [path for path in files if path.is_file()]
    if not existing:
        return
    history = fe_root / "analysis_history"
    history.mkdir(exist_ok=True)
    archived = Path(tempfile.mkdtemp(prefix="rejected-", dir=history))
    for path in existing:
        path.rename(archived / path.name)
    (archived / "reason.txt").write_text(str(error) + "\n")
    logger.warning("Prior aggregate outputs from rejected analysis are archived in {}", archived)


def parse_results_dat(
    path: Path,
) -> Tuple[float | None, float | None, Dict[str, float]]:
    """Parse ``fe/Results/Results.dat`` and return totals plus per-component values.

    The file is expected to contain rows with ``LABEL FE SE``. ``total`` rows set the
    aggregate dG/SE, while other labels populate ``{label}_fe``/``{label}_se`` entries.
    """
    per_comp: Dict[str, float] = {}
    total_dG, total_se = None, None
    for raw in path.read_text().splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = [t for t in ln.replace("\t", " ").split() if t]
        if len(parts) < 3:
            continue
        label, fe_str, se_str = parts[0], parts[1], parts[2]
        try:
            fe = float(fe_str)
            se = float(se_str)
        except ValueError:
            continue
        if not (math.isfinite(fe) and math.isfinite(se) and se >= 0):
            continue
        if label.lower() == "total":
            total_dG, total_se = fe, se
        else:
            per_comp[f"{label}_fe"] = fe
            per_comp[f"{label}_se"] = se
    # Recover full precision when this run's two-decimal table agrees.
    if total_dG is not None and total_se is not None:
        exact_fe, exact_se = _read_json_total(path.parent / "fe_timeseries.json")
        if (exact_fe is not None and exact_se is not None
                and round(exact_fe, 2) == total_dG and round(exact_se, 2) == total_se):
            total_dG, total_se = exact_fe, exact_se
    return total_dG, total_se, per_comp


def fallback_totals_from_json(results_dir: Path) -> Tuple[float | None, float | None]:
    """Read an explicitly aggregated JSON total, when available.

    Per-component files such as ``z_results.json`` are intentionally excluded:
    they contain unsigned leg values and omit other legs and analytical
    restraint corrections, so treating one as a binding free energy is unsafe.
    """
    for filename in ("fe_timeseries.json", "total_results.json"):
        result = _read_json_total(results_dir / filename)
        if result[0] is not None:
            return result
    return None, None


def _read_json_total(path: Path) -> Tuple[float | None, float | None]:
    try:
        data = json.loads(path.read_text())
        fe = float(data["total_dG"] if "total_dG" in data else data["fe"])
        se = float(data["total_se"] if "total_se" in data else data["fe_error"])
        if math.isfinite(fe) and math.isfinite(se) and se >= 0:
            return fe, se
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None, None


def extract_ligand_metadata(
    child: SimSystem, original_map: Dict[str, str] | None = None
) -> tuple[str | None, str | None, str | None]:
    """Gather ligand metadata (canonical SMILES, original name/path) for FE exports.

    Metadata is pulled from the parameterization artifact (``metadata.json``) when
    available and combined with any original ligand-name mapping stored on disk.
    """
    def _read_param_metadata(residue_name: str | None) -> dict:
        if not residue_name:
            return {}
        param_dirs = child.meta.get("param_dir_dict", {}) or {}
        param_dir = param_dirs.get(residue_name)
        if not param_dir:
            return {}
        meta_path = Path(param_dir) / "metadata.json"
        if not meta_path.exists():
            return {}
        try:
            return json.loads(meta_path.read_text())
        except Exception as exc:  # pragma: no cover - best-effort metadata
            logger.debug(f"Failed to read ligand metadata {meta_path}: {exc}")
            return {}

    def _metadata_name(ligand_name: str | None, meta: dict) -> str:
        original_name = str(ligand_name or "")
        if original_map and ligand_name:
            original_name = str(original_map.get(ligand_name, original_name))
        if meta.get("title"):
            return str(meta["title"])
        aliases = meta.get("aliases") or []
        if aliases:
            return str(aliases[0])
        return str(meta.get("prepared_base") or original_name)

    is_rbfe = str(child.meta.get("mode", "")).upper() == "RBFE"
    ref = child.meta.get("ligand_ref")
    alt = child.meta.get("ligand_alt")
    if is_rbfe and ref and alt:
        ref_meta = _read_param_metadata(child.meta.get("residue_ref") or child.meta.get("residue_name"))
        alt_meta = _read_param_metadata(child.meta.get("residue_alt"))
        canonical_smiles = "~".join(
            [
                str(ref_meta.get("canonical_smiles") or ""),
                str(alt_meta.get("canonical_smiles") or ""),
            ]
        )
        original_name = "~".join([_metadata_name(ref, ref_meta), _metadata_name(alt, alt_meta)])
        original_path = "~".join(
            [
                str(ref_meta.get("input_path") or child.meta.get("input_ref") or ""),
                str(alt_meta.get("input_path") or child.meta.get("input_alt") or ""),
            ]
        )
        return canonical_smiles, original_name, original_path

    canonical_smiles: str | None = None
    original_name: str | None = child.meta.get("ligand")
    original_path: str | None = None
    meta = _read_param_metadata(child.meta.get("residue_name"))
    if meta:
        canonical_smiles = meta.get("canonical_smiles")
        original_path = meta.get("input_path")
        original_name = meta.get("title") or original_name
        aliases = meta.get("aliases") or []
        if aliases and not meta.get("title"):
            original_name = aliases[0]
        else:
            original_name = meta.get("prepared_base") or original_name
    if original_map and child.meta.get("ligand"):
        original_name = original_map.get(child.meta.get("ligand"), original_name)
    return canonical_smiles, original_name, original_path


def save_fe_records(
    *,
    run_dir: Path,
    run_id: str,
    children_all: list[SimSystem],
    sim_cfg_updated: SimulationConfig,
    repo: FEResultsRepository,
    protocol: str,
    original_map: Dict[str, str] | None = None,
    analysis_start_step: int | None = None,
    n_bootstraps: int | None = None,
) -> list[tuple[str, str, str]]:
    """Persist FE totals for all ligands to the FE repository, recording failures.

    For each ligand, totals are pulled from ``Results.dat`` (or JSON fallbacks) and
    written to the portable FE repository alongside the raw ``Results/`` artifacts.
    Missing totals or save errors are captured as failures and returned as
    ``(ligand, status, reason)`` tuples. When ``original_map`` is omitted, BATTER
    falls back to ``artifacts/ligand_names.json`` under ``run_dir`` so FE records
    still preserve the user-provided ligand names.
    """
    failures: list[tuple[str, str, str]] = []
    if original_map is None:
        original_map = load_stored_ligand_names(run_dir)
    analysis_start_step_val = analysis_start_step
    if analysis_start_step_val is None:
        analysis_start_step_val = getattr(sim_cfg_updated, "analysis_start_step", None)
    if analysis_start_step_val is not None:
        analysis_start_step_val = int(analysis_start_step_val)
    n_bootstraps_val = n_bootstraps
    if n_bootstraps_val is None:
        n_bootstraps_val = getattr(sim_cfg_updated, "n_bootstraps", None)
    if n_bootstraps_val is not None:
        n_bootstraps_val = int(n_bootstraps_val)
    protein_align = getattr(sim_cfg_updated, "protein_align", None)
    has_rbfe = any(
        str(child.meta.get("mode", "")).upper() == "RBFE" for child in children_all
    )
    if has_rbfe:
        _copy_rbfe_network_artifacts(run_dir, repo, run_id)
    for child in children_all:
        lig_name = child.meta["ligand"]
        mol_name = child.meta["residue_name"]
        results_dir = child.root / "fe" / "Results"
        total_dG, total_se = None, None
        is_rbfe = str(child.meta.get("mode", "")).upper() == "RBFE"

        dat = results_dir / "Results.dat"
        if dat.exists():
            try:
                tdg, tse, _ = parse_results_dat(dat)
                total_dG, total_se = tdg, tse
            except Exception as exc:
                logger.warning(f"[{lig_name}] Failed to parse Results.dat: {exc}")

        if not dat.exists():
            tdg, tse = fallback_totals_from_json(results_dir)
            total_dG = tdg if total_dG is None else total_dG
            total_se = tse if total_se is None else total_se

        if total_dG is None or total_se is None:
            reason = "no_totals_found"
            failures.append((lig_name, "failed", reason))
            canonical_smiles, original_name, original_path = extract_ligand_metadata(
                child, original_map
            )
            repo.record_failure(
                run_id=run_id,
                ligand=lig_name,
                system_name=sim_cfg_updated.system_name,
                temperature=sim_cfg_updated.temperature,
                status="failed",
                reason=reason,
                canonical_smiles=canonical_smiles,
                original_name=original_name,
                original_path=original_path,
                protocol=protocol,
                analysis_start_step=analysis_start_step_val,
                n_bootstraps=n_bootstraps_val,
            )
            if is_rbfe:
                ref = child.meta.get("ligand_ref")
                alt = child.meta.get("ligand_alt")
                res_ref = child.meta.get("residue_ref") or mol_name
                res_alt = child.meta.get("residue_alt")
                if ref:
                    _copy_equil_artifacts(
                        repo,
                        run_id,
                        lig_name,
                        res_ref,
                        run_dir / "simulations" / ref / "equil",
                        protein_align,
                        dest_subdir="Equil_ref",
                    )
                if alt:
                    _copy_equil_artifacts(
                        repo,
                        run_id,
                        lig_name,
                        res_alt or mol_name,
                        run_dir / "simulations" / alt / "equil",
                        protein_align,
                        dest_subdir="Equil_alt",
                    )
            else:
                _copy_equil_artifacts(
                    repo, run_id, lig_name, mol_name, child.root / "equil", protein_align
                )
            logger.warning(f"[{lig_name}] No totals found under {results_dir}")
            continue

        canonical_smiles, original_name, original_path = extract_ligand_metadata(
            child, original_map
        )

        try:
            rec = FERecord(
                run_id=run_id,
                ligand=lig_name,
                mol_name=mol_name,
                system_name=sim_cfg_updated.system_name,
                fe_type=sim_cfg_updated.fe_type,
                temperature=sim_cfg_updated.temperature,
                method=sim_cfg_updated.dec_int,
                total_dG=total_dG,
                total_se=total_se,
                components=list(sim_cfg_updated.components),
                windows=[],  # optional: can be populated later
                canonical_smiles=canonical_smiles,
                original_name=original_name,
                original_path=original_path,
                protocol=protocol,
                analysis_start_step=analysis_start_step_val,
                n_bootstraps=n_bootstraps_val,
            )
            repo.save(rec, copy_from=results_dir)
            if is_rbfe:
                _copy_mapping_artifacts(
                    child.root / "fe" / "x" / "x-1",
                    repo.ligand_dir(run_id, lig_name),
                )
                ref = child.meta.get("ligand_ref")
                alt = child.meta.get("ligand_alt")
                res_ref = child.meta.get("residue_ref") or mol_name
                res_alt = child.meta.get("residue_alt")
                if ref:
                    _copy_equil_artifacts(
                        repo,
                        run_id,
                        lig_name,
                        res_ref,
                        run_dir / "simulations" / ref / "equil",
                        protein_align,
                        dest_subdir="Equil_ref",
                    )
                if alt:
                    _copy_equil_artifacts(
                        repo,
                        run_id,
                        lig_name,
                        res_alt or mol_name,
                        run_dir / "simulations" / alt / "equil",
                        protein_align,
                        dest_subdir="Equil_alt",
                    )
            else:
                _copy_equil_artifacts(
                    repo, run_id, lig_name, mol_name, child.root / "equil", protein_align
                )
            logger.info(
                f"Saved FE record for ligand {lig_name}"
                f"(ΔG={total_dG:.2f} ± {total_se:.2f} kcal/mol; run_id={run_id})"
            )
        except Exception as exc:
            reason = f"save_failed: {exc}"
            logger.warning(f"Could not save FE record for {lig_name}: {exc}")
            failures.append((lig_name, "failed", reason))
            repo.record_failure(
                run_id=run_id,
                ligand=lig_name,
                system_name=sim_cfg_updated.system_name,
                temperature=sim_cfg_updated.temperature,
                status="failed",
                reason=reason,
                canonical_smiles=canonical_smiles,
                original_name=original_name,
                original_path=original_path,
                protocol=protocol,
                analysis_start_step=analysis_start_step_val,
                n_bootstraps=n_bootstraps_val,
            )
            if is_rbfe:
                ref = child.meta.get("ligand_ref")
                alt = child.meta.get("ligand_alt")
                res_ref = child.meta.get("residue_ref") or mol_name
                res_alt = child.meta.get("residue_alt")
                if ref:
                    _copy_equil_artifacts(
                        repo,
                        run_id,
                        lig_name,
                        res_ref,
                        run_dir / "simulations" / ref / "equil",
                        protein_align,
                        dest_subdir="Equil_ref",
                    )
                if alt:
                    _copy_equil_artifacts(
                        repo,
                        run_id,
                        lig_name,
                        res_alt or mol_name,
                        run_dir / "simulations" / alt / "equil",
                        protein_align,
                        dest_subdir="Equil_alt",
                    )
            else:
                _copy_equil_artifacts(
                    repo, run_id, lig_name, mol_name, child.root / "equil", protein_align
                )

    return failures


def _copy_equil_artifacts(
    repo: FEResultsRepository,
    run_id: str,
    ligand: str,
    mol_name: str,
    equil_dir: Path,
    protein_align: str | None,
    *,
    dest_subdir: str = "Equil",
) -> None:
    if not equil_dir.exists():
        logger.warning(
            f"Equilibration directory {equil_dir} does not exist; skipping copy."
        )
        return
    dest_dir = repo.ligand_dir(run_id, ligand) / dest_subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    candidates_map = {
        "equilibration_analysis_results.npz": "equilibration_analysis_results.npz",
        "simulation_analysis.png": "simulation_analysis.png",
        "dihed_hist.png": "dihed_hist.png",
        "representative.pdb": "representative.pdb",
        "representative_complex.pdb": "representative_complex.pdb",
        "representative_pose.pdb": "representative_pose.pdb",
        "initial_pose.pdb": "initial_pose.pdb",
        "prolif_interactions.json": "prolif_interactions.json",
        "prolif_interactions_timeseries.csv.gz": "prolif_interactions_timeseries.csv.gz",
        "prolif_interactions_barcode.png": "prolif_interactions_barcode.png",
        "prolif_interactions_occupancy.png": "prolif_interactions_occupancy.png",
        "prolif_interaction_diagram.png": "prolif_interaction_diagram.png",
        "prolif_lignetwork.html": "prolif_lignetwork.html",
        f"{mol_name}.sdf": f"{mol_name}.sdf",
        f"{mol_name}.prmtop": f"{mol_name}.prmtop",
        f"{mol_name}.pdb": f"{mol_name}.pdb",
        f"full.pdb": f"initial_complex.pdb",
    }

    for name in candidates_map:
        src = equil_dir / name
        if src.exists():
            shutil.copy2(src, dest_dir / candidates_map[name])
        else:
            logger.debug(f"Equilibration artifact {src} not found; skipping copy.")

    # add README file
    readme_path = dest_dir / "README.txt"
    with open(readme_path, "w") as f:
        f.write(
            "This directory contains equilibration artifacts for the ligand.\n"
            "Files may include analysis results, representative structures, and input files.\n"
            "These were copied from the equilibration phase for reference.\n\n\n"
            f"File list:\n"
            f"- equilibration_analysis_results.npz: NumPy archive with equilibration analysis data.\n"
            f"- simulation_analysis.png: Plot of equilibration simulation metrics over time.\n"
            f"- dihed_hist.png: Histogram of dihedral angle distributions during equilibration.\n"
            f"- representative.pdb: Representative snapshot from equilibration that is used for further FEP.\n\n"
            f"- prolif_interactions.json: Raw ProLIF interaction summary.\n"
            f"- prolif_interactions_timeseries.csv.gz: Per-frame ProLIF interaction states.\n"
            f"- prolif_interactions_barcode.png: ProLIF per-frame interaction barcode plot.\n"
            f"- prolif_interactions_occupancy.png: ProLIF interaction occupancy plot.\n"
            f"- prolif_interaction_diagram.png: Residue-level ligand interaction diagram.\n"
            f"- prolif_lignetwork.html: Interactive ProLIF ligand interaction network when available.\n\n"
            f"- {mol_name}.sdf: Ligand structure file in SDF format.\n"
            f"- {mol_name}.prmtop: AMBER parameter/topology file for the ligand.\n"
            f"- {mol_name}.pdb: PDB structure file for the ligand.\n\n"
            f"- initial_complex.pdb: Initial complex structure used for equilibration.\n"
            f"- representative_complex.pdb: Aligned representative structure to initial complex.\n"
            f"- initial_pose.pdb: Initial ligand pose extracted from the initial complex.\n"
            f"- representative_pose.pdb: Representative ligand pose extracted from the representative complex.\n"
        )


def _copy_mapping_artifacts(src_dir: Path, dest_root: Path) -> None:
    """Copy RBFE atom-mapping artifacts from the source directory."""
    if not src_dir.exists():
        return
    dest_dir = dest_root / "Results"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src_name in ("mapping.json", "mapping.pkl", "mapping.png"):
        src = src_dir / src_name
        if src.is_file():
            shutil.copy2(src, dest_dir / src_name)


def _copy_rbfe_network_artifacts(
    run_dir: Path, repo: FEResultsRepository, run_id: str
) -> None:
    dest_dir = repo.run_dir(run_id)
    for name in ("rbfe_network.json", "rbfe_network.png", "rbfe_network.html"):
        src = run_dir / "artifacts" / "config" / name
        if not src.is_file():
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src, dest_dir / src.name)
        except Exception as exc:
            logger.debug(f"Failed to copy shared RBFE network artifact {src}: {exc}")
