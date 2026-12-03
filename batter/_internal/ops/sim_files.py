# sim_files.py — drop-in replacement
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence, Optional, Tuple, Iterable, List
import hashlib
import gc

import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array, minimize_vectors
from MDAnalysis.lib.mdamath import triclinic_vectors
from loguru import logger
import os
import json
import shutil


from batter._internal.parmed_compat import import_parmed
from batter._internal.builders.interfaces import BuildContext
from batter._internal.builders.fe_registry import register_sim_files
from batter._internal.ops.fe_defaults import (
    DEFAULT_FE_HANDOFF_RESTRAINT_END,
    DEFAULT_FE_HANDOFF_RESTRAINT_START,
    DEFAULT_FE_HANDOFF_STAGES,
    DEFAULT_FE_SEED_LAMBDA_STATES,
    DEFAULT_FE_SEED_STEPS_PER_STATE,
    fe_window_equil_steps,
)
from batter._internal.ops.helpers import _load_system_prep_dssp_results, format_ranges
from batter._internal.ops.remd import patch_mdin_file
from batter.systemprep import non_loop_dssp_indices
from batter.systemprep.helpers import PEPTIDE_CAP_NAMES, dssp_by_topology_residue
from batter.utils.slurm_templates import atomic_write_text

pmd = import_parmed()
from parmed.amber.mask import AmberMask


# ----------------------------- helpers ----------------------------- #

DEFAULT_FE_PRODUCTION_CHUNK_STEPS = 250_000_000
CO_ALCHEMICAL_ION_MANIFEST = "co_alchemical_ion.json"
CO_ALCHEMICAL_ION_MIN_DISTANCE = 10.0
CO_ALCHEMICAL_ION_PREFERRED_DISTANCE = 15.0
CO_ALCHEMICAL_ION_PAIR_DISTANCE_WARNING = 10.0
CO_ALCHEMICAL_ION_RESTRAINT_FORCE = 10.0
CO_ALCHEMICAL_ION_RESTRAINT_TITLE = "Co-alchemical ion positional restraint"
CO_ALCHEMICAL_ION_SELECTION_METHOD = "balanced-pbc-v2"
CO_ALCHEMICAL_CHARGE_TOLERANCE = 5.0e-3
CO_ALCHEMICAL_ION_SELECTION_SEEDS = 16
CO_ALCHEMICAL_WATER_RESNAMES = {
    "WAT",
    "HOH",
    "SOL",
    "TIP3",
    "TIP3P",
    "TIP4P",
    "OPC",
    "SPC",
    "SPCE",
}


def _fe_production_chunk_steps(total_steps: int) -> int:
    """Return per-submission FE production steps while preserving total sampling."""
    total_steps = int(total_steps)
    if total_steps <= 0:
        return 0
    return min(total_steps, DEFAULT_FE_PRODUCTION_CHUNK_STEPS)


def _normalized_ion_token(value: object) -> str:
    """Normalize LEaP/PDB ion spellings such as ``Na+``/``NA``."""
    return re.sub(r"[^A-Za-z0-9]", "", str(value or "")).upper()


def _integer_charge(value: float, *, label: str, tolerance: float = CO_ALCHEMICAL_CHARGE_TOLERANCE) -> int:
    rounded = int(round(float(value)))
    if abs(float(value) - rounded) > tolerance:
        raise ValueError(
            f"{label} charge {float(value):.8f} is not within {tolerance:g} "
            "of an integer."
        )
    return rounded


def _co_alchemical_ion_is_enabled(ctx: BuildContext) -> bool:
    sim = ctx.sim
    return (
        str(getattr(ctx, "comp", "")).lower() in {"z", "y"}
        and str(getattr(sim, "fe_type", "")).lower() == "uno_dd"
        and str(getattr(sim, "dec_method", "")).lower() == "dd"
        and str(getattr(sim, "rocklin_correction", "yes")).lower() == "no"
    )


def _periodic_centroid(
    positions: np.ndarray,
    box: Optional[np.ndarray],
) -> np.ndarray:
    """Return a centroid without splitting a group across a periodic face."""
    coordinates = np.asarray(positions, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not len(coordinates):
        raise ValueError("Centroid positions must be a non-empty (n, 3) array.")
    if box is None or len(coordinates) == 1:
        return np.mean(coordinates, axis=0)
    anchor = coordinates[0]
    unwrapped = anchor + minimize_vectors(coordinates - anchor, box)
    return np.mean(unwrapped, axis=0)


def _counterion_selection_metrics(
    selected: Sequence[dict[str, Any]],
    *,
    box: Optional[np.ndarray],
) -> dict[str, Any]:
    """Summarize the geometry used to audit a persisted ion selection."""
    if not selected:
        return {
            "selected_min_solute_distance": None,
            "selected_mean_solute_distance": None,
            "selected_min_pairwise_distance": None,
            "selected_charge_displacement_norm": None,
            "selected_charge_concentration": 0,
        }

    solute_distances = np.asarray(
        [float(record["distance_to_solute"]) for record in selected],
        dtype=float,
    )
    pairwise_distance: Optional[float] = None
    if len(selected) > 1 and all(
        record.get("representative_position") is not None for record in selected
    ):
        positions = np.asarray(
            [record["representative_position"] for record in selected],
            dtype=float,
        )
        distances = distance_array(positions, positions, box=box)
        upper_triangle = distances[np.triu_indices(len(selected), k=1)]
        pairwise_distance = float(np.min(upper_triangle))

    displacement_norm: Optional[float] = None
    if all(record.get("displacement_from_ligand") is not None for record in selected):
        charge_displacement = np.zeros(3, dtype=float)
        charge_units = 0
        for record in selected:
            integer_charge = int(record["integer_charge"])
            charge_displacement += integer_charge * np.asarray(
                record["displacement_from_ligand"], dtype=float
            )
            charge_units += abs(integer_charge)
        if charge_units:
            displacement_norm = float(np.linalg.norm(charge_displacement)) / charge_units

    return {
        "selected_min_solute_distance": float(np.min(solute_distances)),
        "selected_mean_solute_distance": float(np.mean(solute_distances)),
        "selected_min_pairwise_distance": pairwise_distance,
        "selected_charge_displacement_norm": displacement_norm,
        "selected_charge_concentration": sum(
            abs(int(record["integer_charge"])) ** 2 for record in selected
        ),
    }


def _select_counterion_subset(
    candidates: Sequence[dict[str, Any]],
    *,
    target_charge: int,
    box: Optional[np.ndarray] = None,
) -> tuple[list[dict[str, Any]], float]:
    """Select an exact-charge, spatially dispersed counterion subset.

    Candidate charges must have the target sign.  The preferred pass uses ions
    at least 15 A from the solute; a second pass relaxes that lower bound to
    10 A.  Within a pass, charge-composition dynamic programming first favors
    distributed physical charge (for example, two monovalent ions over one
    divalent ion).  A bounded multi-start farthest-point search then maximizes
    the minimum PBC ion--ion separation and minimizes the ligand-centered
    charge-displacement norm.  Single-ion selection retains the historical
    farthest-from-solute behavior.
    """
    if target_charge == 0:
        return [], CO_ALCHEMICAL_ION_PREFERRED_DISTANCE

    sign = 1 if target_charge > 0 else -1
    target_units = abs(int(target_charge))
    compatible = [
        record
        for record in candidates
        if int(record["integer_charge"]) * sign > 0
    ]
    compatible.sort(
        key=lambda record: (
            int(record["residue_index"]),
            tuple(int(index) for index in record.get("atom_indices", [])),
        )
    )

    for threshold in (
        CO_ALCHEMICAL_ION_PREFERRED_DISTANCE,
        CO_ALCHEMICAL_ION_MIN_DISTANCE,
    ):
        eligible = [
            record
            for record in compatible
            if float(record["distance_to_solute"]) >= threshold
        ]
        if not eligible:
            continue

        # Determine the preferred physical ion valences without enumerating
        # candidate subsets.  The additive squared-charge cost prefers several
        # monovalent ions to an artificially concentrated multivalent charge.
        compositions: dict[int, set[tuple[int, ...]]] = {0: {()}}

        def composition_score(composition: tuple[int, ...]) -> tuple[Any, ...]:
            return (
                sum(units * units for units in composition),
                max(composition, default=0),
                -len(composition),
                composition,
            )

        for record in eligible:
            units = abs(int(record["integer_charge"]))
            if units <= 0 or units > target_units:
                continue
            for subtotal in range(target_units - units, -1, -1):
                existing = compositions.get(subtotal, set())
                if not existing:
                    continue
                new_total = subtotal + units
                compositions.setdefault(new_total, set()).update(
                    tuple(sorted((*composition, units)))
                    for composition in existing
                )

        exact_compositions = compositions.get(target_units, set())
        if not exact_compositions:
            continue
        preferred_composition = min(exact_compositions, key=composition_score)

        required_counts = {
            units: preferred_composition.count(units)
            for units in set(preferred_composition)
        }
        positions_available = all(
            record.get("representative_position") is not None
            for record in eligible
        )
        displacements_available = all(
            record.get("displacement_from_ligand") is not None
            for record in eligible
        )
        positions = (
            np.asarray(
                [record["representative_position"] for record in eligible],
                dtype=float,
            )
            if positions_available
            else None
        )
        weighted_displacements = (
            np.asarray(
                [
                    int(record["integer_charge"])
                    * np.asarray(record["displacement_from_ligand"], dtype=float)
                    for record in eligible
                ]
            )
            if displacements_available
            else None
        )

        def completed_score(state: tuple[int, ...]) -> tuple[Any, ...]:
            records = [eligible[index] for index in state]
            solute_distances = [
                float(record["distance_to_solute"]) for record in records
            ]
            min_pair_distance = 0.0
            if len(state) > 1 and positions is not None:
                distances = distance_array(positions[list(state)], positions[list(state)], box=box)
                min_pair_distance = float(
                    np.min(distances[np.triu_indices(len(state), k=1)])
                )
            displacement_norm = 0.0
            if len(state) > 1 and weighted_displacements is not None:
                displacement_norm = float(
                    np.linalg.norm(np.sum(weighted_displacements[list(state)], axis=0))
                ) / target_units
            return (
                min_pair_distance,
                -displacement_norm,
                min(solute_distances),
                float(np.mean(solute_distances)),
                tuple(-int(eligible[index]["residue_index"]) for index in sorted(state)),
            )

        seed_indices = sorted(
            (
                index
                for index, record in enumerate(eligible)
                if abs(int(record["integer_charge"])) in required_counts
            ),
            key=lambda index: (
                -float(eligible[index]["distance_to_solute"]),
                int(eligible[index]["residue_index"]),
            ),
        )[:CO_ALCHEMICAL_ION_SELECTION_SEEDS]

        completed_states: list[tuple[int, ...]] = []
        for seed_index in seed_indices:
            remaining_counts = dict(required_counts)
            seed_units = abs(int(eligible[seed_index]["integer_charge"]))
            if remaining_counts.get(seed_units, 0) <= 0:
                continue
            remaining_counts[seed_units] -= 1
            state = [seed_index]
            current_min_pair = float("inf")
            current_displacement = (
                weighted_displacements[seed_index].copy()
                if weighted_displacements is not None
                else np.zeros(3, dtype=float)
            )

            while len(state) < len(preferred_composition):
                available_indices = [
                    index
                    for index, record in enumerate(eligible)
                    if index not in state
                    and remaining_counts.get(
                        abs(int(record["integer_charge"])), 0
                    )
                    > 0
                ]
                if not available_indices:
                    break

                pair_separations = np.zeros(len(available_indices), dtype=float)
                if positions is not None:
                    pair_separations = np.min(
                        distance_array(
                            positions[available_indices],
                            positions[state],
                            box=box,
                        ),
                        axis=1,
                    )

                best_index: Optional[int] = None
                best_score: Optional[tuple[Any, ...]] = None
                for offset, candidate_index in enumerate(available_indices):
                    candidate_displacement_norm = 0.0
                    if weighted_displacements is not None:
                        candidate_displacement_norm = float(
                            np.linalg.norm(
                                current_displacement
                                + weighted_displacements[candidate_index]
                            )
                        ) / target_units
                    candidate_score = (
                        min(current_min_pair, float(pair_separations[offset])),
                        -candidate_displacement_norm,
                        float(eligible[candidate_index]["distance_to_solute"]),
                        -int(eligible[candidate_index]["residue_index"]),
                    )
                    if best_score is None or candidate_score > best_score:
                        best_score = candidate_score
                        best_index = candidate_index

                if best_index is None:
                    break
                if positions is not None:
                    best_offset = available_indices.index(best_index)
                    current_min_pair = min(
                        current_min_pair,
                        float(pair_separations[best_offset]),
                    )
                if weighted_displacements is not None:
                    current_displacement += weighted_displacements[best_index]
                selected_units = abs(int(eligible[best_index]["integer_charge"]))
                remaining_counts[selected_units] -= 1
                state.append(best_index)

            if len(state) == len(preferred_composition):
                completed_states.append(tuple(sorted(state)))

        if completed_states:
            best_state = max(set(completed_states), key=completed_score)
            selected = [eligible[index] for index in best_state]
            selected.sort(key=lambda record: int(record["residue_index"]))
            return selected, threshold

    available = sum(abs(int(record["integer_charge"])) for record in compatible)
    ion_names = sorted({str(record["residue_name"]) for record in compatible})
    raise ValueError(
        "No exact co-alchemical counterion selection is available at least "
        f"{CO_ALCHEMICAL_ION_MIN_DISTANCE:g} A from the solute: need charge "
        f"{target_charge:+d}, available compatible charge units={available}, "
        f"ion residue names={ion_names or ['none']}."
    )


def _co_alchemical_ion_inputs(ctx: BuildContext) -> dict[str, Any]:
    """Identify the actual topology, coordinates and ion names for this window."""
    window_dir = ctx.window_dir
    topology_path = next(
        (
            path
            for path in (
                window_dir / "full_merged.prmtop",
                window_dir / "full.prmtop",
            )
            if path.exists()
        ),
        None,
    )
    pdb_path = window_dir / "full.pdb"
    if topology_path is None or not pdb_path.exists():
        raise FileNotFoundError(
            "Co-alchemical ion setup requires full.pdb and full_merged.prmtop "
            f"(or full.prmtop) in {window_dir}."
        )

    return {
        "selection_method": CO_ALCHEMICAL_ION_SELECTION_METHOD,
        "restart_sha256": (
            _file_sha256(window_dir / "full.inpcrd") if (window_dir / "full.inpcrd").is_file() else None
        ),
        "topology": topology_path.name,
        "pdb": pdb_path.name,
        "topology_sha256": _file_sha256(topology_path),
        "pdb_sha256": _file_sha256(pdb_path),
        "ion_settings": [
            _normalized_ion_token(getattr(ctx.sim, "cation", None)),
            _normalized_ion_token(getattr(ctx.sim, "anion", None)),
            *[_normalized_ion_token(v) for v in (getattr(ctx.sim, "ion_def", []) or [])[:2]],
        ],
    }


def _build_co_alchemical_ion_manifest(ctx: BuildContext, inputs: dict[str, Any]) -> dict[str, Any]:
    """Select and validate an opposite-charge co-alchemical ion for DD z/y."""
    window_dir = ctx.window_dir
    topology_path = window_dir / inputs["topology"]
    pdb_path = window_dir / inputs["pdb"]
    parm = pmd.load_file(topology_path.as_posix())
    universe = mda.Universe(pdb_path.as_posix())
    if len(parm.atoms) != universe.atoms.n_atoms:
        raise ValueError(
            "Co-alchemical ion topology/PDB atom counts differ in "
            f"{window_dir}: {len(parm.atoms)} vs {universe.atoms.n_atoms}."
        )

    mol = str(ctx.residue_name)
    ligand_residues = [
        residue for residue in parm.residues if str(residue.name).strip() == mol
    ]
    if len(ligand_residues) != 1:
        raise ValueError(
            "DD co-alchemical ion setup requires exactly one alchemical ligand "
            f"residue named {mol!r} in {topology_path}; found {len(ligand_residues)}."
        )
    ligand_charge_raw = sum(
        float(atom.charge) for atom in ligand_residues[0].atoms
    )
    ligand_charge = _integer_charge(
        ligand_charge_raw,
        label=f"Ligand {mol}",
    )
    system_charge_raw = sum(float(atom.charge) for atom in parm.atoms)
    if abs(system_charge_raw) > CO_ALCHEMICAL_CHARGE_TOLERANCE:
        raise ValueError(
            "The opposite-counterion co-annihilation scheme requires a neutral "
            f"starting topology, but {topology_path} has charge "
            f"{system_charge_raw:+.8f}."
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "strategy": "opposite-counterion-co-annihilation",
        "component": str(ctx.comp),
        "ligand_resname": mol,
        "ligand_residue_index": int(ligand_residues[0].idx) + 1,
        "ligand_charge": ligand_charge,
        "ligand_charge_raw": ligand_charge_raw,
        "system_charge_raw": system_charge_raw,
        **inputs,
        "topology_size_bytes": topology_path.stat().st_size,
        "pdb_size_bytes": pdb_path.stat().st_size,
        "topology_atom_count": len(parm.atoms),
        "pdb_atom_count": universe.atoms.n_atoms,
        "required": ligand_charge != 0,
        "selected_ions": [],
        "selected_atom_indices": [],
        "selected_atom_mask": "",
        "selected_charge": 0,
        "ti_region_charge": ligand_charge,
        "restraint_force_constant": CO_ALCHEMICAL_ION_RESTRAINT_FORCE,
    }
    if ligand_charge == 0:
        return manifest

    ion_setting = (
        getattr(ctx.sim, "anion", None)
        if ligand_charge > 0
        else getattr(ctx.sim, "cation", None)
    )
    if ion_setting is None:
        ion_def = list(getattr(ctx.sim, "ion_def", []) or [])
        ion_setting = (
            ion_def[1]
            if ligand_charge > 0 and len(ion_def) > 1
            else ion_def[0] if ligand_charge < 0 and ion_def else None
        )
    wanted_token = _normalized_ion_token(ion_setting)
    if not wanted_token:
        raise ValueError(
            "Co-alchemical ion setup could not determine the configured "
            f"{'anion' if ligand_charge > 0 else 'cation'} name."
        )

    configured_ion_tokens = {
        _normalized_ion_token(value)
        for value in (
            getattr(ctx.sim, "cation", None),
            getattr(ctx.sim, "anion", None),
            *(list(getattr(ctx.sim, "ion_def", []) or [])[:2]),
        )
        if value is not None
    }
    water_tokens = {
        _normalized_ion_token(name) for name in CO_ALCHEMICAL_WATER_RESNAMES
    }
    solute_indices: list[int] = []
    for residue in parm.residues:
        residue_token = _normalized_ion_token(residue.name)
        atom_tokens = {
            _normalized_ion_token(getattr(atom, "name", ""))
            for atom in residue.atoms
        }
        is_configured_ion = residue_token in configured_ion_tokens or (
            len(residue.atoms) == 1
            and bool(atom_tokens.intersection(configured_ion_tokens))
        )
        if residue_token in water_tokens or is_configured_ion:
            continue
        solute_indices.extend(int(atom.idx) for atom in residue.atoms)
    if not solute_indices:
        raise ValueError(f"No solute atoms were found in {pdb_path}.")
    # full.inpcrd supplies the Amber coordinates and triclinic cell together.
    # Older scaffolds may only have the PDB coordinates and its CRYST1 record.
    coordinate_source = window_dir / "full.inpcrd"
    if coordinate_source.is_file():
        restart = pmd.amber.Rst7.open(str(coordinate_source))
        if restart.natom != len(parm.atoms):
            raise ValueError(f"Co-alchemical ion topology/restart atom counts differ in {window_dir}.")
        positions = np.asarray(restart.coordinates).reshape(restart.natom, 3)
        cell = restart.box
    else:
        coordinate_source = pdb_path
        positions = universe.atoms.positions
        cell = universe.dimensions
    box = np.asarray(cell, dtype=float)
    if (box.shape != (6,) or not np.isfinite(box).all()
            or np.linalg.det(triclinic_vectors(box)) <= 0):
        raise ValueError(f"Co-alchemical ion selection requires a valid periodic cell in {coordinate_source}.")
    if not np.isfinite(positions).all():
        raise ValueError(f"Nonfinite co-alchemical ion coordinates in {coordinate_source}.")
    solute_positions = positions[solute_indices]
    manifest["distance_reference_atom_count"] = len(solute_indices)

    ligand_atoms = ligand_residues[0].atoms
    ligand_reference_indices = [
        int(atom.idx)
        for atom in ligand_atoms
        if int(getattr(atom, "atomic_number", 0) or 0) != 1
    ]
    if not ligand_reference_indices:
        ligand_reference_indices = [int(atom.idx) for atom in ligand_atoms]
    ligand_reference = _periodic_centroid(
        positions[ligand_reference_indices],
        box,
    )
    manifest.update(
        {
            "selection_periodic": True,
            "selection_coordinates": coordinate_source.name,
            "selection_box": box.tolist(),
            "selection_reference": "ligand-heavy-atom-centroid",
            "selection_reference_position": ligand_reference.tolist(),
        }
    )

    candidates: list[dict[str, Any]] = []
    for residue in parm.residues:
        residue_token = _normalized_ion_token(residue.name)
        atom_tokens = {
            _normalized_ion_token(getattr(atom, "name", ""))
            for atom in residue.atoms
        }
        if residue_token != wanted_token and not (
            len(residue.atoms) == 1 and wanted_token in atom_tokens
        ):
            continue
        atom_indices_zero = [int(atom.idx) for atom in residue.atoms]
        residue_charge_raw = sum(float(atom.charge) for atom in residue.atoms)
        residue_charge = _integer_charge(
            residue_charge_raw,
            label=f"Ion residue {residue.name} {int(residue.idx) + 1}",
        )
        if residue_charge == 0:
            continue
        ion_positions = positions[atom_indices_zero]
        representative_position = _periodic_centroid(ion_positions, box)
        displacement = representative_position - ligand_reference
        displacement = minimize_vectors(displacement.reshape(1, 3), box)[0]
        distance = float(
            distance_array(
                ion_positions,
                solute_positions,
                box=box,
            ).min()
        )
        candidates.append(
            {
                "residue_index": int(residue.idx) + 1,
                "residue_name": str(residue.name).strip(),
                "atom_indices": [index + 1 for index in atom_indices_zero],
                "charge": residue_charge_raw,
                "integer_charge": residue_charge,
                "distance_to_solute": distance,
                "representative_position": representative_position.tolist(),
                "displacement_from_ligand": displacement.tolist(),
            }
        )

    target_charge = -ligand_charge
    selected, threshold = _select_counterion_subset(
        candidates,
        target_charge=target_charge,
        box=box,
    )
    if threshold < CO_ALCHEMICAL_ION_PREFERRED_DISTANCE:
        logger.warning(
            "[co-alchemical-ion:{}] No exact counterion selection was at "
            "least {} A from the solute; using the {} A minimum.",
            ctx.comp,
            CO_ALCHEMICAL_ION_PREFERRED_DISTANCE,
            CO_ALCHEMICAL_ION_MIN_DISTANCE,
        )

    selected_indices = sorted(
        int(index)
        for record in selected
        for index in record["atom_indices"]
    )
    selected_charge = sum(int(record["integer_charge"]) for record in selected)
    region_charge = ligand_charge + selected_charge
    if selected_charge != target_charge or region_charge != 0:
        raise ValueError(
            "Internal co-alchemical ion charge mismatch: ligand "
            f"{ligand_charge:+d}, selected ions {selected_charge:+d}."
        )

    region_charge_raw = ligand_charge_raw + sum(record["charge"] for record in selected)
    decoupled_charge = system_charge_raw - region_charge_raw
    if max(abs(region_charge_raw), abs(decoupled_charge)) > CO_ALCHEMICAL_CHARGE_TOLERANCE:
        raise ValueError(
            f"Co-alchemical raw partial charges are inconsistent with a neutral path: "
            f"TI group {region_charge_raw:+.8f}, decoupled system {decoupled_charge:+.8f}."
        )

    selection_metrics = _counterion_selection_metrics(selected, box=box)
    min_pairwise_distance = selection_metrics["selected_min_pairwise_distance"]
    if (
        min_pairwise_distance is not None
        and min_pairwise_distance < CO_ALCHEMICAL_ION_PAIR_DISTANCE_WARNING
    ):
        logger.warning(
            "[co-alchemical-ion:{}] Selected ions are only {:.2f} A apart "
            "under PBC; consider a larger solvent box for this charge state.",
            ctx.comp,
            min_pairwise_distance,
        )

    compatible_candidates = [
        record
        for record in candidates
        if int(record["integer_charge"]) * (1 if target_charge > 0 else -1) > 0
    ]
    manifest.update(
        {
            # Keep the historical key for consumers that interpret it as the
            # distance-gate threshold, and record actual selected distances
            # separately in selection_metrics.
            "selection_min_distance": threshold,
            "selection_distance_threshold": threshold,
            "selection_candidate_count": len(compatible_candidates),
            "selection_eligible_candidate_count": sum(
                float(record["distance_to_solute"]) >= threshold
                for record in compatible_candidates
            ),
            "configured_counterion": str(ion_setting),
            "selected_ions": selected,
            "selected_atom_indices": selected_indices,
            "selected_atom_mask": f"@{format_ranges(selected_indices)}",
            "selected_charge": selected_charge,
            "ti_region_charge": region_charge,
            "ti_region_charge_raw": region_charge_raw,
            "decoupled_system_charge_raw": decoupled_charge,
            **selection_metrics,
        }
    )
    return manifest


def _validate_co_alchemical_ion_manifest(
    ctx: BuildContext,
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    """Reject stale or internally inconsistent persisted ion selections."""
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError(f"Unsupported co-alchemical ion manifest: {manifest_path}")
    if manifest.get("strategy") != "opposite-counterion-co-annihilation":
        raise ValueError(f"Unexpected co-alchemical ion strategy: {manifest_path}")
    if (
        str(manifest.get("component")) != str(ctx.comp)
        or str(manifest.get("ligand_resname")) != str(ctx.residue_name)
    ):
        raise ValueError(f"Stale co-alchemical ion manifest in {manifest_path}.")

    for path_key, size_key in (
        ("topology", "topology_size_bytes"),
        ("pdb", "pdb_size_bytes"),
    ):
        artifact = ctx.window_dir / str(manifest.get(path_key, ""))
        expected_size = int(manifest.get(size_key, -1))
        if not artifact.exists() or expected_size < 0:
            raise ValueError(
                f"Co-alchemical ion manifest artifact is missing or unversioned: "
                f"{artifact}"
            )
        if artifact.stat().st_size != expected_size:
            raise ValueError(
                f"Co-alchemical ion manifest does not match {artifact}: expected "
                f"{expected_size} bytes, found {artifact.stat().st_size}."
            )

    ligand_charge = int(manifest.get("ligand_charge", 0))
    selected_charge = int(manifest.get("selected_charge", 0))
    required = bool(manifest.get("required"))
    if required != (ligand_charge != 0):
        raise ValueError(f"Invalid required flag in {manifest_path}.")
    selected_indices = sorted(
        set(int(index) for index in manifest.get("selected_atom_indices", []))
    )
    listed_indices = sorted(
        int(index)
        for record in manifest.get("selected_ions", [])
        for index in record.get("atom_indices", [])
    )
    listed_charge = sum(
        int(record.get("integer_charge", 0))
        for record in manifest.get("selected_ions", [])
    )
    atom_count = int(manifest.get("topology_atom_count", 0))
    pdb_atom_count = int(manifest.get("pdb_atom_count", 0))
    if (
        atom_count <= 0
        or pdb_atom_count != atom_count
        or abs(float(manifest.get("system_charge_raw", 1.0))) > 5.0e-3
    ):
        raise ValueError(f"Invalid system metadata in {manifest_path}.")
    expected_mask = f"@{format_ranges(selected_indices)}" if selected_indices else ""
    if required and (
        not selected_indices
        or selected_indices[0] < 1
        or selected_indices != listed_indices
        or selected_indices[-1] > atom_count
        or selected_charge != listed_charge
        or ligand_charge + selected_charge != 0
        or int(manifest.get("ti_region_charge", ligand_charge)) != 0
        or str(manifest.get("selected_atom_mask", "")) != expected_mask
    ):
        raise ValueError(f"Inconsistent co-alchemical ion selection in {manifest_path}.")
    if not required and (selected_indices or selected_charge != 0):
        raise ValueError(f"Unexpected neutral-ligand ion selection in {manifest_path}.")


def _co_alchemical_ion_selection(ctx: BuildContext) -> dict[str, Any] | None:
    """Return the persisted DD co-ion selection, or ``None`` when unnecessary."""
    if not _co_alchemical_ion_is_enabled(ctx):
        return None

    manifest_path = ctx.window_dir / CO_ALCHEMICAL_ION_MANIFEST
    inputs = _co_alchemical_ion_inputs(ctx)
    cached = None
    if ctx.win != -1 and manifest_path.is_file():
        cached = json.loads(manifest_path.read_text())
        _validate_co_alchemical_ion_manifest(ctx, cached, manifest_path)
    if cached is not None and all(cached.get(key) == value for key, value in inputs.items()):
        manifest = cached
    else:
        manifest = _build_co_alchemical_ion_manifest(ctx, inputs)
        if cached is not None:
            # A rigid translation may change every coordinate without changing the
            # physical ion selection. Older manifests also lack content hashes.
            # Recompute in both cases, keeping the scaffold Hamiltonian fixed.
            def ion_charges_by_group(record):
                return {
                    tuple(sorted(ion["atom_indices"])): ion["integer_charge"]
                    for ion in record["selected_ions"]
                }

            if (
                cached["ligand_charge"] != manifest["ligand_charge"]
                or ion_charges_by_group(cached) != ion_charges_by_group(manifest)
                or _normalized_ion_token(cached.get("configured_counterion"))
                != _normalized_ion_token(manifest.get("configured_counterion"))
            ):
                raise ValueError(
                    f"Co-alchemical ion selection differs from the scaffold in {manifest_path}: "
                    f"{cached['selected_atom_mask']!r} at charge {cached['selected_charge']} "
                    f"versus {manifest['selected_atom_mask']!r} at charge {manifest['selected_charge']}. "
                    "Rebuild the component scaffold and its windows together."
                )
        _validate_co_alchemical_ion_manifest(ctx, manifest, manifest_path)
        atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")

    if not bool(manifest.get("required")):
        return None
    indices = [int(index) for index in manifest.get("selected_atom_indices", [])]
    if not indices or not str(manifest.get("selected_atom_mask", "")):
        raise ValueError(f"Incomplete co-alchemical ion manifest: {manifest_path}")
    logger.info(
        "[co-alchemical-ion:{}] ligand charge {:+d}; co-annihilating {} "
        "(charge {:+d}) using mask {}.",
        ctx.comp,
        int(manifest["ligand_charge"]),
        manifest.get("configured_counterion", "counterion"),
        int(manifest["selected_charge"]),
        manifest["selected_atom_mask"],
    )
    return manifest


def _apply_co_alchemical_ti_masks(
    mdin_path: Path,
    *,
    ligand_mask: str,
    selection: dict[str, Any] | None,
) -> None:
    """Co-annihilate the ligand and its opposite-charge counterion."""
    if selection is None:
        return
    expected_residue = selection.get("ligand_residue_index")
    if expected_residue is not None and ligand_mask != f":{expected_residue}":
        raise ValueError(
            f"Alchemical ligand mask {ligand_mask} in {mdin_path} differs from "
            f"the charge-validated Amber residue :{expected_residue}."
        )
    ion_mask = str(selection["selected_atom_mask"])
    combined_mask = f"{ligand_mask} | {ion_mask}"
    text = mdin_path.read_text()
    replacements = {
        "timask1": combined_mask,
        "scmask1": combined_mask,
        "timask2": "",
        "scmask2": "",
    }
    counts: dict[str, int] = {}
    for key, value in replacements.items():
        text, counts[key] = re.subn(
            rf"(?m)^\s*{key}\s*=.*$",
            f"  {key} = '{value}',",
            text,
            count=1,
        )
    if any(count != 1 for count in counts.values()):
        raise ValueError(
            f"Could not apply co-alchemical ion masks to {mdin_path}: "
            + ", ".join(f"{key} matches={count}" for key, count in counts.items())
            + "."
        )
    mdin_path.write_text(text)


def _enable_cartesian_restraint_component(
    mdin_path: Path,
    mask_component: str,
    *,
    default_force: float = CO_ALCHEMICAL_ION_RESTRAINT_FORCE,
) -> None:
    """Add one mask component to an ordinary (non-converted) ntr restraint."""
    if not mdin_path.exists():
        return
    lines = mdin_path.read_text().splitlines(True)
    out: list[str] = []
    in_cntrl = False
    saw_ntr = False
    saw_mask = False
    saw_force = False
    inserted = False
    for line in lines:
        if re.match(r"\s*&cntrl\b", line, flags=re.IGNORECASE):
            in_cntrl = True
        if in_cntrl and re.search(r"\bntr\s*=", line, flags=re.IGNORECASE):
            line = re.sub(r"\bntr\s*=\s*\d+", "ntr = 1", line)
            saw_ntr = True
        elif in_cntrl and re.search(
            r"\brestraintmask\s*=", line, flags=re.IGNORECASE
        ):
            match = re.search(
                r"restraintmask\s*=\s*['\"]([^'\"]*)['\"]",
                line,
                flags=re.IGNORECASE,
            )
            base = match.group(1).strip() if match else ""
            line = (
                f"  restraintmask = "
                f"'{_mask_with_added_component(base, mask_component)}',\n"
            )
            saw_mask = True
        elif in_cntrl and re.search(
            r"\brestraint_wt\s*=", line, flags=re.IGNORECASE
        ):
            saw_force = True
        if in_cntrl and re.match(r"\s*/\s*$", line) and not inserted:
            if not saw_ntr:
                out.append("  ntr = 1,\n")
            if not saw_force:
                out.append(f"  restraint_wt = {default_force:g},\n")
            if not saw_mask:
                out.append(f"  restraintmask = '{mask_component}',\n")
            inserted = True
            in_cntrl = False
        out.append(line)
    if not inserted:
        raise ValueError(f"Could not find &cntrl terminator in {mdin_path}.")
    mdin_path.write_text("".join(out))


def _with_ntr_enabled(text: str, mdin_path: Path) -> str:
    text, count = re.subn(
        r"(?m)^(\s*)ntr\s*=\s*\d+\s*,?",
        r"\1ntr = 1,",
        text,
        count=1,
    )
    if count == 0:
        text, count = re.subn(
            r"(?m)^(\s*)/\s*$",
            r"  ntr = 1,\n\1/",
            text,
            count=1,
        )
    if count != 1:
        raise ValueError(f"Could not enable ntr in {mdin_path}.")
    return text


def _ensure_ntr_enabled(mdin_path: Path) -> None:
    mdin_path.write_text(_with_ntr_enabled(mdin_path.read_text(), mdin_path))


def _co_alchemical_restraint_groups(
    selection: dict[str, Any] | None,
) -> list[tuple[str, float, Sequence[int]]]:
    if selection is None:
        return []
    return [
        (
            CO_ALCHEMICAL_ION_RESTRAINT_TITLE,
            float(
                selection.get(
                    "restraint_force_constant",
                    CO_ALCHEMICAL_ION_RESTRAINT_FORCE,
                )
            ),
            [int(index) for index in selection["selected_atom_indices"]],
        )
    ]


def _non_loop_mask_from_dssp_assignments(
    assignments: Sequence[str], *, min_len: int = 4, shift: int = 0,
    residue_ids: Sequence[int] | None = None,
) -> str:
    """
    Convert DSSP assignments to a compact AMBER residue range string.

    Keeps contiguous helix/sheet segments with length >= ``min_len`` and maps
    their zero-based DSSP positions to shifted AMBER residue indices.
    """
    keep = [
        (idx if residue_ids is None else residue_ids[idx]) + shift
        for idx in non_loop_dssp_indices(
            assignments,
            min_structure_size=min_len,
            trim_structure_ends=0,
        )
    ]
    return format_ranges(keep)


def _protein_renum_table(path):
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields:
            # The author chain column in a pdb4amber table can be blank.
            rows.append((fields[0], fields[-2], int(fields[-1])))
    return pd.DataFrame(rows, columns=["old_resname", "new_resname", "new_resid"])


def _fallback_non_loop_mask_from_renum(build_dir: Path, shift: int) -> str:
    """
    Fallback to all mapped protein residues when DSSP-derived mask is unavailable.
    """
    renum_txt = build_dir / "protein_renum.txt"
    if not renum_txt.exists():
        logger.warning(
            f"[dssp] Missing renumber map for fallback mask: {renum_txt}; using '@CA'."
        )
        return f"@CA"

    renum_data = _protein_renum_table(renum_txt)
    renum_data = renum_data.loc[~renum_data["new_resname"].isin(PEPTIDE_CAP_NAMES)]
    if renum_data.empty:
        logger.warning(
            f"[dssp] Empty renumber map for fallback mask: {renum_txt}; using '@CA'."
        )
        return f"@CA"

    # one-based
    ranges = renum_data["new_resid"].astype(int) + shift - 1
    ranges = format_ranges(ranges.tolist())
    if not ranges:
        logger.warning(
            f"[dssp] Failed to build fallback residue ranges from {renum_txt}; using '@CA'."
        )
        return f"@CA"
    return f':{ranges}'


def _resolve_non_loop_mask(ctx: BuildContext, shift: int) -> str:
    """
    Build the `_non_loop_` replacement mask from system_prep DSSP artifacts.
    """
    renum_dir = ctx.build_dir
    if not (renum_dir / "protein_renum.txt").is_file() and (ctx.working_dir / "protein_renum.txt").is_file():
        # Completed equilibrations retain this copy when cleaning q_build_files.
        renum_dir = ctx.working_dir
    renum_path = renum_dir / "protein_renum.txt"
    assignments, reason = _load_system_prep_dssp_results(ctx.system_root)
    if assignments is None or not renum_path.is_file():
        logger.debug("[dssp] Cannot map secondary structure: {}", reason or renum_path)
        return _fallback_non_loop_mask_from_renum(renum_dir, shift)

    renum = _protein_renum_table(renum_path)
    codes = dssp_by_topology_residue(assignments, renum["old_resname"])
    if codes is None:
        logger.warning("[dssp] Assignment columns do not match {}; using mapped protein residues.", renum_path)
        return _fallback_non_loop_mask_from_renum(renum_dir, shift)
    mask_ranges = _non_loop_mask_from_dssp_assignments(
        codes, shift=shift - 1, residue_ids=renum["new_resid"].tolist()
    )
    if not mask_ranges:
        logger.warning(
            "[dssp] No non-loop DSSP stretches with len>=4; using fallback mask."
        )
        return _fallback_non_loop_mask_from_renum(renum_dir, shift=shift)

    logger.debug(f"[dssp] Non-loop restraint mask ranges: {mask_ranges}")
    return f':{mask_ranges}'


def _format_restraint_weight(value: str | float) -> str:
    if isinstance(value, str):
        value = value.strip().rstrip(",")
    try:
        num = float(str(value).replace("D", "E").replace("d", "e"))
    except Exception:
        return str(value)
    return format(num, ".15g")


def _legacy_positional_group_lines(
    title: str,
    weight: str | float,
    atom_indices: Sequence[int],
) -> list[str]:
    indices = sorted(set(int(index) for index in atom_indices))
    if not indices or indices[0] < 1:
        raise ValueError(f"Legacy restraint group {title!r} has no valid atoms.")
    ranges = _merge_consecutive(indices)
    out = [str(title), _format_restraint_weight(weight)]
    for offset in range(0, len(ranges), 7):
        parts = [
            str(value)
            for start, end in ranges[offset : offset + 7]
            for value in (start, end)
        ]
        out.append("ATOM " + " ".join(parts))
    out.append("END")
    return out


def _convert_restraintmask_to_legacy_group_block(
    prmtop_path: Path,
    maskstr: str,
    restraint_wt: str | float,
    title: str,
    extra_restraint: tuple[str, float] | None = None,
    additional_groups: Sequence[tuple[str, float, Sequence[int]]] = (),
) -> list[str]:
    parm = pmd.load_file(prmtop_path.as_posix())

    def selected_indices(mask: str) -> set[int]:
        indices = set(AmberMask(parm, mask).Selected())
        if not indices:
            raise ValueError(f"Restraint mask {mask!r} selects no atoms in {prmtop_path}.")
        return {index + 1 for index in indices}

    base = selected_indices(maskstr) if maskstr else set()
    for _, _, indices in additional_groups:
        base.difference_update(indices)
    groups = []
    if extra_restraint is not None:
        extra_mask, extra_weight = extra_restraint
        selected = selected_indices(extra_mask)
        base.difference_update(selected)
        for group_title, group_weight, indices in additional_groups:
            if selected.intersection(indices) and extra_weight != group_weight:
                raise ValueError(
                    f"Extra positional restraint overlaps {group_title!r} at a different weight."
                )
            selected.difference_update(indices)
        if selected:
            groups.extend(
                _legacy_positional_group_lines(
                    "Extra positional restraint", extra_weight, sorted(selected)
                )
            )
    if base:
        groups = _legacy_positional_group_lines(title, restraint_wt, sorted(base)) + groups
    groups.append("END")
    return groups


def _find_prmtop_for_masks(work_dir: Path) -> Optional[Path]:
    candidates = [
        "full_merged.prmtop",
        "full.hmr.prmtop",
        "full.prmtop",
    ]
    for base in [work_dir, *work_dir.parents]:
        for name in candidates:
            path = base / name
            if path.exists():
                return path
    return None


def _apply_restraintmask_length_limit(
    mdin_path: Path,
    prmtop_path: Optional[Path],
    *,
    title: str = "Converted from restraintmask",
    cache_dir: Optional[Path] = None,
    cache_tag: Optional[str] = None,
    cache_master: bool = False,
    max_mask_chars: Optional[int] = None,
    extra_restraint: tuple[str, float] | None = None,
    additional_groups: Sequence[tuple[str, float, Sequence[int]]] = (),
) -> None:
    """Convert restraintmask input to legacy AMBER GROUP input when possible.

    By default any restraintmask is converted. Callers can pass max_mask_chars
    to keep shorter masks in restraintmask form and only convert long masks.
    """
    if not mdin_path.exists():
        return
    text = mdin_path.read_text()
    mask = None
    lines = text.splitlines(True)
    out_lines: List[str] = []
    for line in lines:
        m = re.search(r'restraintmask\s*=\s*["\']([^"\']*)["\']', line)
        if m:
            mask = m.group(1).strip()
            continue
        out_lines.append(line)

    if not mask and not additional_groups and not extra_restraint:
        return

    if (
        mask
        and not additional_groups
        and not extra_restraint
        and max_mask_chars is not None
        and len(mask) <= max_mask_chars
    ):
        return

    if extra_restraint is not None:
        # An explicit selection must not activate a template mask disabled by ntr=0.
        if re.search(r"(?im)^\s*ntr\s*=\s*0\b", text):
            mask = ""
        out_lines = [_with_ntr_enabled("".join(out_lines), mdin_path)]

    cache_path = None
    group_signature = [
        {
            "title": str(group_title),
            "weight": float(group_weight),
            "atom_indices": sorted(set(int(index) for index in group_indices)),
        }
        for group_title, group_weight, group_indices in additional_groups
    ]
    wt_match = re.search(
        r"\brestraint_wt\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)", text, flags=re.IGNORECASE
    )
    restraint_wt = wt_match.group(1) if wt_match else "0.0"
    if cache_dir is not None and cache_tag:
        topology_hash = (
            _file_sha256(prmtop_path)
            if prmtop_path is not None and prmtop_path.is_file() else None
        )
        hash_payload = json.dumps(
            {
                "mask": mask or "",
                "topology": topology_hash,
                "extra_restraint": extra_restraint,
                "restraint_wt": restraint_wt,
                "title": title,
                "additional_groups": group_signature,
            },
            sort_keys=True,
        )
        mask_hash = hashlib.sha1(hash_payload.encode("utf-8")).hexdigest()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{cache_tag}.legacy_restraint"

    if cache_path is not None and cache_path.exists() and not cache_master:
        cached = cache_path.read_text().splitlines()
        if cached and cached[0].startswith("# mask_sha1="):
            cached_hash = cached[0].split("=", 1)[1].strip()
            cache_matches = cached_hash == mask_hash
            if cache_matches:
                block = cached[1:]
                new_text = "".join(out_lines)
                if not new_text.endswith("\n"):
                    new_text += "\n"
                new_text += "&end\n"
                new_text += "\n".join(block) + "\n"
                mdin_path.write_text(new_text)
                logger.debug(
                    f"[restraintmask] Reused cached legacy block for {mdin_path.name}."
                )
                return
            logger.debug(
                "[restraintmask] Cache hash mismatch for {}; rebuilding it.",
                mdin_path.name,
            )

    if (mask or extra_restraint) and (prmtop_path is None or not prmtop_path.exists()):
        message = (
            f"[restraintmask] No prmtop found for {mdin_path.name}; "
            "leaving restraintmask as-is."
        )
        if additional_groups or extra_restraint:
            raise FileNotFoundError(message)
        logger.warning(
            message
        )
        return

    block: list[str] = []
    if mask or extra_restraint:
        try:
            assert prmtop_path is not None
            block = _convert_restraintmask_to_legacy_group_block(
                prmtop_path, mask or "", restraint_wt, title, extra_restraint, additional_groups
            )
        except Exception as exc:
            if additional_groups or extra_restraint:
                raise ValueError(
                    f"Failed to convert restraint mask for {mdin_path}: {exc}"
                ) from exc
            logger.warning(
                f"[restraintmask] Failed to convert mask for {mdin_path.name}: {exc}"
            )
            return

    if additional_groups:
        if block and block[-1] == "END":
            block.pop()
        for group_title, group_weight, group_indices in additional_groups:
            block.extend(
                _legacy_positional_group_lines(
                    group_title,
                    group_weight,
                    group_indices,
                )
            )
        block.append("END")

    new_text = "".join(out_lines)
    if not new_text.endswith("\n"):
        new_text += "\n"
    new_text += "&end\n"
    new_text += "\n".join(block) + "\n"
    mdin_path.write_text(new_text)
    if cache_path is not None:
        cache_text = "# mask_sha1=" + mask_hash + "\n" + "\n".join(block) + "\n"
        temporary = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.tmp"
        )
        try:
            temporary.write_text(cache_text)
            os.replace(temporary, cache_path)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            logger.warning(
                "[restraintmask] Could not write cache {}: {}",
                cache_path,
                exc,
            )
    logger.debug(
        f"[restraintmask] Converted restraintmask in {mdin_path.name} to legacy group block."
    )


def _first_residue_atom_mask(
    pdb_path: Path,
    *,
    resid: int | None = None,
    resname: str | None = None,
) -> str:
    """Return an AMBER atom-index mask for the first atom in one residue."""
    if resid is None and resname is None:
        raise ValueError("Either resid or resname must be provided")

    u = mda.Universe(pdb_path.as_posix())
    if resid is not None:
        atoms = u.select_atoms(f"resid {int(resid)}")
    else:
        atoms = u.select_atoms(f"resname {resname}")

    if atoms.n_atoms == 0:
        target = f"resid {resid}" if resid is not None else f"resname {resname}"
        raise ValueError(f"No atoms matched {target!r} in {pdb_path}")

    atom = atoms[0]
    return f"@{int(atom.index) + 1}"


def _solvent_ligand_restraint_mask(pdb_path: Path, *, resid: int, comp: str) -> str:
    """Return the non-lambda restraintmask component for the solvent ligand."""
    if comp == "d":
        return f":{int(resid)}"
    return _first_residue_atom_mask(pdb_path, resid=int(resid))


def _first_absolute_atom_mask(atom_indices: Sequence[int | str]) -> str:
    """Return an AMBER mask for the smallest 1-based absolute atom index."""
    tokens = sorted(
        int(str(atom).strip())
        for atom in atom_indices
        if str(atom).strip() and int(str(atom).strip()) > 0
    )
    if not tokens:
        raise ValueError("atom_indices must contain at least one positive atom index")
    return f"@{tokens[0]}"


def _write_batch_mdin_template(window_dir: Path, comp_dir: Path) -> None:
    base_template = window_dir / "mdin-template"
    if not base_template.exists():
        return
    batch_template = window_dir / "mdin-batch-template"
    batch_template.write_text(base_template.read_text())
    prefix = window_dir.relative_to(comp_dir).as_posix()
    patch_mdin_file(batch_template, prefix, add_numexchg=False)


def _mask_with_added_component(base_mask: str, new_mask_component: str) -> str:
    """Append one atom/group to a template restraintmask."""
    base = re.sub(r"\s*&\s*!@H=\s*$", "", base_mask.strip()).strip()
    if not base:
        return f"({new_mask_component}) & !@H="
    return f"({base} | {new_mask_component}) & !@H="


def _ligand_anchor_masks_from_disang(disang_path: Path) -> list[str]:
    """Return L1/L2/L3 masks recorded in a component restraint file."""
    if not disang_path.exists():
        return []

    for line in disang_path.read_text().splitlines():
        fields = line.split()
        if fields[:3] != ["#", "Anchor", "atoms"] or len(fields) < 9:
            continue
        return [
            mask
            for mask in fields[6:9]
            if mask.upper() != "NA" and "@" in mask
        ]
    return []


def _anchor_atom_name(mask: str) -> str | None:
    if "@" not in mask:
        return None
    name = mask.split("@", 1)[1].strip()
    return name or None


def _atom_is_hydrogen(atom) -> bool:
    element = str(getattr(atom, "element", "") or "").strip().upper()
    if element:
        return element == "H"
    return bool(re.match(r"^\d*H", str(atom.name).strip(), flags=re.IGNORECASE))


def _first_heavy_atom_masks(
    pdb_path: Path,
    ligand_resids: Sequence[int],
    *,
    per_residue: int = 3,
) -> list[str]:
    """Build a broad fallback anchor set when no persisted L1/L2/L3 exists."""
    if not pdb_path.exists():
        return []

    universe = mda.Universe(pdb_path.as_posix())
    masks: list[str] = []
    for resid in ligand_resids:
        residues = universe.select_atoms(f"resid {int(resid)}").residues
        if not residues:
            continue
        heavy = [atom for atom in residues[0].atoms if not _atom_is_hydrogen(atom)]
        masks.extend(
            f":{int(resid)}@{str(atom.name).strip()}"
            for atom in heavy[:per_residue]
        )
    return masks


def _ligand_resids_from_pdb(pdb_path: Path, resname: str) -> list[int]:
    if not pdb_path.exists():
        return []
    universe = mda.Universe(pdb_path.as_posix())
    return [
        int(residue.resid)
        for residue in universe.select_atoms(f"resname {resname}").residues
    ]


def _replicate_anchor_names(
    anchor_masks: Sequence[str], ligand_resids: Sequence[int]
) -> list[str]:
    names = list(
        dict.fromkeys(
            name
            for name in (_anchor_atom_name(mask) for mask in anchor_masks)
            if name
        )
    )
    return [f":{int(resid)}@{name}" for resid in ligand_resids for name in names]


def _combine_handoff_masks(masks: Sequence[str]) -> str:
    unique = list(dict.fromkeys(str(mask).strip() for mask in masks if str(mask).strip()))
    if not unique:
        raise ValueError("No ligand atoms are available for the FE handoff restraint")
    return f"({' | '.join(unique)}) & !@H="


def _ligand_handoff_restraint_mask(
    *,
    window_dir: Path,
    vac_pdb: Path,
    ligand_resids: Sequence[int],
) -> str:
    """Select persisted Boresch anchors, with a three-heavy-atom fallback."""
    anchor_masks = _ligand_anchor_masks_from_disang(window_dir / "disang.rest")
    masks = (
        _replicate_anchor_names(anchor_masks, ligand_resids)
        if ligand_resids
        else list(anchor_masks)
    )
    if not masks:
        masks = _first_heavy_atom_masks(vac_pdb, ligand_resids)
        logger.debug(
            "[fe_handoff] No persisted L1/L2/L3 masks in {}; using the first "
            "three heavy atoms of each ligand copy.",
            window_dir / "disang.rest",
        )
    return _combine_handoff_masks(masks)


def _septop_guard_anchor_masks(
    guard_path: Path,
    *,
    ref_resids: Sequence[int],
    alt_resids: Sequence[int],
) -> list[str]:
    if not guard_path.exists():
        return []
    try:
        endpoints = (json.loads(guard_path.read_text()).get("endpoints") or {})
    except Exception as exc:
        logger.warning("[fe_handoff] Could not read {}: {}", guard_path, exc)
        return []

    masks: list[str] = []
    for endpoint, resids in (("ref", ref_resids), ("alt", alt_resids)):
        final = ((endpoints.get(endpoint) or {}).get("final") or {})
        names = [
            str(record.get("name")).strip()
            for label in ("L1", "L2", "L3")
            for record in (final.get(label),)
            if isinstance(record, dict) and record.get("resolved") and record.get("name")
        ]
        masks.extend(f":{int(resid)}@{name}" for resid in resids for name in names)
    return masks


def _rbfe_handoff_restraint_mask(
    *,
    window_dir: Path,
    vac_pdb: Path,
    scmask: dict,
    ref_resids: tuple[int, int],
    alt_resids: tuple[int, int],
    septop: bool,
) -> str:
    common_keys = (
        "scmk1_cc_site_indices",
        "scmk1_cc_solvent_indices",
        "scmk2_cc_site_indices",
        "scmk2_cc_solvent_indices",
    )
    common_indices = [
        int(index)
        for key in common_keys
        for index in (scmask.get(key) or [])
    ]
    mapped_atom_count = len(scmask.get("scmk1_cc_site_indices") or [])

    # SepTop only treats the mapping as a stable handoff frame when it has at
    # least four atoms. Conventional RBFE already requires and uses its core.
    if common_indices and (not septop or mapped_atom_count > 3):
        return _combine_handoff_masks([indices_to_selection(common_indices)])

    masks: list[str] = []
    if septop:
        guard_path = next(
            (
                path
                for path in (
                    window_dir / "boresch_anchor_guard.json",
                    window_dir.parent / "x-1" / "boresch_anchor_guard.json",
                )
                if path.exists()
            ),
            window_dir / "boresch_anchor_guard.json",
        )
        masks = _septop_guard_anchor_masks(
            guard_path,
            ref_resids=ref_resids,
            alt_resids=alt_resids,
        )
    if not masks:
        masks = _first_heavy_atom_masks(
            vac_pdb,
            (*ref_resids, *alt_resids),
        )
        logger.warning(
            "[fe_handoff] RBFE common core/Boresch anchors were unavailable; "
            "using the first three heavy atoms of each ligand copy."
        )
    return _combine_handoff_masks(masks)


_FE_HANDOFF_INDEX_CACHE_SCHEMA = 2


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _positive_index_list(value: object) -> list[int] | None:
    if not isinstance(value, list) or not value:
        return None
    try:
        indices = [int(index) for index in value]
    except (TypeError, ValueError):
        return None
    if any(index <= 0 for index in indices):
        return None
    return indices


def _fe_handoff_atom_indices(
    topology_path: Path,
    restraint_mask: str,
    *,
    cache_dir: Path | None = None,
) -> tuple[list[int], list[int]]:
    """Resolve DUM/handoff indices once for all identical component windows.

    A solvated Amber topology can take several seconds and hundreds of MB to
    parse.  All lambda windows receive byte-identical topology copies, so keep
    only the small derived index lists on disk and validate them against the
    copied topology's content before reuse.
    """
    signature = _file_sha256(topology_path) if cache_dir is not None else None
    cache_path: Path | None = None
    if cache_dir is not None:
        mask_hash = hashlib.sha1(restraint_mask.encode("utf-8")).hexdigest()
        cache_path = Path(cache_dir) / f"fe-handoff-{mask_hash}.json"
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text())
                dum_indices = _positive_index_list(cached.get("dum_atom_indices"))
                ligand_indices = _positive_index_list(
                    cached.get("ligand_atom_indices")
                )
                if (
                    cached.get("schema_version") == _FE_HANDOFF_INDEX_CACHE_SCHEMA
                    and cached.get("topology") == signature
                    and cached.get("restraint_mask") == restraint_mask
                    and dum_indices is not None
                    and ligand_indices is not None
                    and not set(dum_indices).intersection(ligand_indices)
                ):
                    logger.debug(
                        "[fe_handoff] Reused cached atom indices from {}.",
                        cache_path,
                    )
                    return dum_indices, ligand_indices
            except (OSError, AttributeError, ValueError, TypeError) as exc:
                logger.debug(
                    "[fe_handoff] Ignoring invalid atom-index cache {}: {}",
                    cache_path,
                    exc,
                )

    parm = pmd.load_file(topology_path.as_posix())
    try:
        dum_indices = [
            index + 1
            for index, atom in enumerate(parm.atoms)
            if str(atom.residue.name).strip().upper() == "DUM"
        ]
        if not dum_indices:
            raise ValueError(f"No DUM atoms found in {topology_path}")
        dum_index_set = set(dum_indices)
        ligand_selection = AmberMask(parm, restraint_mask).Selection()
        ligand_indices = [
            index + 1
            for index, selected in enumerate(ligand_selection)
            if selected > 0 and index + 1 not in dum_index_set
        ]
        if not ligand_indices:
            raise ValueError(
                "The FE handoff mask selected no non-DUM atoms: "
                f"{restraint_mask!r}"
            )
    finally:
        # ParmEd structures contain cyclic object graphs.  Drop the one large
        # parse promptly; future windows use only the cached integer lists.
        del parm
        gc.collect()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": _FE_HANDOFF_INDEX_CACHE_SCHEMA,
            "topology": signature,
            "restraint_mask": restraint_mask,
            "dum_atom_indices": dum_indices,
            "ligand_atom_indices": ligand_indices,
        }
        temporary = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.tmp"
        )
        try:
            temporary.write_text(json.dumps(payload, indent=2) + "\n")
            os.replace(temporary, cache_path)
            logger.debug(
                "[fe_handoff] Cached atom indices in {}.",
                cache_path,
            )
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            logger.warning(
                "[fe_handoff] Could not write atom-index cache {}: {}",
                cache_path,
                exc,
            )

    return dum_indices, ligand_indices


def _apply_fe_handoff_restraint(
    mdin_path: Path,
    *,
    restraint_mask: str,
    total_steps: int,
    prmtop_path: Path | None = None,
    cache_dir: Path | None = None,
    start_weight: float = DEFAULT_FE_HANDOFF_RESTRAINT_START,
    end_weight: float = DEFAULT_FE_HANDOFF_RESTRAINT_END,
    stages: int = DEFAULT_FE_HANDOFF_STAGES,
    additional_groups: Sequence[tuple[str, float, Sequence[int]]] = (),
) -> list[Path]:
    """Write staged target-window EQ inputs with independent DUM/ligand weights.

    AMBER's ``&wt type='REST'`` schedule scales NMR restraints from ``DISANG``;
    it does not vary ``ntr`` Cartesian restraint weights.  Use short, restart-
    chained stages and legacy GROUP input instead.  Every DUM residue keeps the
    original EQ positional force while the ligand handoff group decreases from
    ``start_weight`` to ``end_weight``.
    """
    total_steps = int(total_steps)
    if total_steps <= 0:
        raise ValueError("FE handoff total_steps must be positive")
    stages = min(int(stages), total_steps)
    if stages < 2:
        raise ValueError("FE handoff requires at least two restraint stages")

    base_text = mdin_path.read_text()
    # A prior build may already have converted restraintmask to legacy GROUP
    # input.  Everything after this sentinel is generated restraint data.
    base_text = re.split(r"(?m)^&end\s*$", base_text, maxsplit=1)[0]
    wt_match = re.search(
        r"\brestraint_wt\s*=\s*"
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)",
        base_text,
        flags=re.IGNORECASE,
    )
    dum_weight = float(wt_match.group(1).replace("D", "E").replace("d", "e")) if wt_match else 10.0

    prmtop_path = prmtop_path or _find_prmtop_for_masks(mdin_path.parent)
    if prmtop_path is None:
        vac_pdb = mdin_path.parent / "vac.pdb"
        if vac_pdb.exists():
            prmtop_path = vac_pdb
    if prmtop_path is None or not prmtop_path.exists():
        raise FileNotFoundError(
            f"A topology is required for independent DUM/ligand handoff restraints: {mdin_path}"
        )
    dum_indices, ligand_indices = _fe_handoff_atom_indices(
        prmtop_path,
        restraint_mask,
        cache_dir=cache_dir,
    )

    def render_stage(*, stage_index: int, stage_steps: int, ligand_weight: float) -> str:
        replacements = {
            "irest": "0" if stage_index == 0 else "1",
            "ntx": "1" if stage_index == 0 else "5",
            "nstlim": str(stage_steps),
            "ntwx": "0",
            "ntwv": "0",
            "nmropt": "1",
            "ntr": "1",
            # GROUP records below carry the actual per-group force constants.
            "restraint_wt": f"{dum_weight:.8g}",
        }
        seen = {key: False for key in replacements}
        out: list[str] = []
        in_cntrl = False
        for line in base_text.splitlines(True):
            if line.startswith("! FE target-window handoff stage"):
                continue
            if re.match(r"\s*&cntrl\b", line, flags=re.IGNORECASE):
                in_cntrl = True
            if in_cntrl and re.match(r"\s*/\s*$", line):
                for key, value in replacements.items():
                    if not seen[key]:
                        out.append(f"  {key} = {value},\n")
                in_cntrl = False
            elif in_cntrl and re.search(
                r"\brestraintmask\s*=", line, flags=re.IGNORECASE
            ):
                continue
            elif in_cntrl:
                for key, value in replacements.items():
                    if re.search(rf"\b{re.escape(key)}\s*=", line, flags=re.IGNORECASE):
                        line = f"  {key} = {value},\n"
                        seen[key] = True
                        break
            if re.search(
                r"\btype\s*=\s*['\"]REST['\"]", line, flags=re.IGNORECASE
            ):
                continue
            if re.search(
                r"\btype\s*=\s*['\"]DUMPFREQ['\"]", line, flags=re.IGNORECASE
            ):
                line = re.sub(
                    r"\bistep1\s*=\s*[0-9]+",
                    f"istep1={stage_steps}",
                    line,
                    flags=re.IGNORECASE,
                )
            out.append(line)

        comment = (
            f"! FE target-window handoff stage {stage_index + 1}/{stages}: "
            f"DUM={dum_weight:.8g}, ligand={ligand_weight:.8g} kcal/mol/A^2\n"
        )
        rendered = comment + "".join(out)
        if not rendered.endswith("\n"):
            rendered += "\n"
        rendered += "&end\n"
        blocks = _legacy_positional_group_lines(
            "FE constant DUM positional restraint", dum_weight, dum_indices
        )
        if ligand_weight > 0.0:
            blocks.extend(
                _legacy_positional_group_lines(
                    "FE ligand anchor/common-core handoff positional restraint",
                    ligand_weight,
                    ligand_indices,
                )
            )
        for group_title, group_weight, group_indices in additional_groups:
            blocks.extend(
                _legacy_positional_group_lines(
                    group_title,
                    group_weight,
                    group_indices,
                )
            )
        blocks.append("END")
        return rendered + "\n".join(blocks) + "\n"

    base_steps, remainder = divmod(total_steps, stages)
    stage_steps = [base_steps + (1 if index < remainder else 0) for index in range(stages)]
    weights = np.linspace(float(start_weight), float(end_weight), num=stages)
    for stale in mdin_path.parent.glob("eq-handoff-*.in"):
        stale.unlink()

    paths: list[Path] = []
    stage_records: list[dict[str, object]] = []
    for index, (steps, weight) in enumerate(zip(stage_steps, weights)):
        path = (
            mdin_path
            if index == stages - 1
            else mdin_path.parent / f"eq-handoff-{index:02d}.in"
        )
        path.write_text(
            render_stage(
                stage_index=index,
                stage_steps=int(steps),
                ligand_weight=float(weight),
            )
        )
        paths.append(path)
        stage_records.append(
            {
                "input": path.name,
                "steps": int(steps),
                "dum_weight": dum_weight,
                "ligand_weight": float(weight),
            }
        )

    (mdin_path.parent / "eq-handoff.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "total_steps": total_steps,
                "reference_restart": "eq_init.rst7",
                "dum_atom_indices": dum_indices,
                "ligand_atom_indices": ligand_indices,
                "additional_groups": [
                    {
                        "title": str(group_title),
                        "weight": float(group_weight),
                        "atom_indices": [int(index) for index in group_indices],
                    }
                    for group_title, group_weight, group_indices in additional_groups
                ],
                "stages": stage_records,
            },
            indent=2,
        )
        + "\n"
    )
    return paths


def _fe_eq_cache_tag(comp: str, win: int) -> str:
    phase = "seed" if win == -1 else "handoff"
    return f"{comp}-{phase}-eq.in"


def _maybe_extra_mask(
    ctx: BuildContext, work: Path, *, resid_shift: int = 0
) -> tuple[Optional[str], float]:
    """
    Build an absolute atom-index mask from ctx.extra["extra_restraints"].

    The selection is evaluated against full.pdb and converted to AMBER's
    1-based @atom-index mask syntax. resid_shift is accepted for compatibility
    with existing call sites but is not used for absolute atom masks.
    Returns (mask or None, force_const).
    """
    extra = ctx.extra or {}
    extra_sel = extra.get("extra_restraints")
    if not extra_sel:
        return None, 0.0

    force_const = float(extra.get("extra_restraint_fc", 10.0))
    if not np.isfinite(force_const) or force_const < 0.0:
        raise ValueError("extra_restraint_fc must be finite and non-negative.")

    ref_pdb = work / "full.pdb"

    if not ref_pdb.exists():
        raise FileNotFoundError(f"Missing reference PDB for extra_restraints: {ref_pdb}")

    u = mda.Universe(str(ref_pdb))
    sel = u.select_atoms(f"({extra_sel})")
    if len(sel) == 0:
        raise ValueError(f"extra_restraints {extra_sel!r} selects no atoms in {ref_pdb}.")

    atom_indices = [int(idx) + 1 for idx in sel.indices]
    mask_ranges = format_ranges(atom_indices)

    mask = f"@{mask_ranges}"
    # save as json
    (work / "extra_restraints.json").write_text(json.dumps({
        "mask": mask,
        "force_const": force_const,
        "selection": str(extra_sel),
        "source": str(ref_pdb),
    }))
    logger.debug(f"[extra_restraints] Mask: {mask} (wt={force_const})")
    return mask, force_const


_FE_WATER_RESNAMES = {"WAT", "HOH", "SOL", "TIP3", "TIP3P", "TIP4P", "SPC", "SPCE"}


def _pdb_atom_record_count(pdb_path: Path) -> int:
    with pdb_path.open("rt") as handle:
        return sum(
            1 for line in handle if line.startswith(("ATOM", "HETATM"))
        )


def _leading_nonwater_pdb_atom_count(pdb_path: Path) -> int:
    count = 0
    with pdb_path.open("rt") as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[17:20].strip().upper() in _FE_WATER_RESNAMES:
                break
            count += 1
    return count


def _fe_ntwprt_atom_count(window_dir: Path, all_atoms: str) -> int:
    full_pdb = window_dir / "full.pdb"
    if str(all_atoms).lower() != "no":
        if not full_pdb.exists():
            raise FileNotFoundError(f"Missing required file: {full_pdb}")
        return _pdb_atom_record_count(full_pdb)

    vac_pdb = window_dir / "vac.pdb"
    if not vac_pdb.exists():
        raise FileNotFoundError(f"Missing required file: {vac_pdb}")
    vac_atoms = _pdb_atom_record_count(vac_pdb)

    if not full_pdb.exists():
        return vac_atoms

    reduced_atoms = _leading_nonwater_pdb_atom_count(full_pdb)
    if reduced_atoms >= vac_atoms:
        return reduced_atoms

    logger.warning(
        "[ntwprt] Leading non-water atom count in {} ({}) is smaller than "
        "vac.pdb atom count ({}); using vac.pdb count.",
        full_pdb,
        reduced_atoms,
        vac_atoms,
    )
    return vac_atoms


def build_dyna_steps_run_per_lambda(
    n_steps_run_per_lambda: int = DEFAULT_FE_SEED_STEPS_PER_STATE,
    n_lambdas: int = DEFAULT_FE_SEED_LAMBDA_STATES,
):
    dynlmb = 1 / (n_lambdas - 1)
    n_steps_run = int(n_steps_run_per_lambda * n_lambdas)
    return n_steps_run_per_lambda, n_lambdas, dynlmb, n_steps_run


def _replace_d_sdr_tokens(
    text: str,
    *,
    mk1: int,
    mk2: int,
    mk3: int,
    weight: float,
) -> str:
    if re.search(r"\btimask1\s*=", text):
        return f"  timask1 = ':{mk1},{mk3}',\n"
    if re.search(r"\btimask2\s*=", text):
        return f"  timask2 = ':{mk2}',\n"
    if re.search(r"\bscmask1\s*=", text):
        return f"  scmask1=':{mk1}',\n"
    if re.search(r"\bscmask2\s*=", text):
        return "  scmask2='',\n"
    if re.search(r"\bcrgmask\s*=", text):
        return f"  crgmask = ':{mk3}',\n"
    return (
        text.replace("lbd_val", f"{float(weight):6.5f}")
        .replace("mk1", str(mk1))
        .replace("mk2", str(mk2))
        .replace("mk3", str(mk3))
    )


def _d_sdr_ti_block(
    *,
    mk1: int,
    mk2: int,
    mk3: int,
    weight: float,
) -> str:
    return (
        f"  icfe = 1, clambda = {float(weight):6.5f},\n"
        f"  timask1 = ':{mk1},{mk3}',\n"
        f"  timask2 = ':{mk2}',\n"
        "  ifsc=1,\n"
        f"  scmask1=':{mk1}',\n"
        "  scmask2='',\n"
        f"  crgmask = ':{mk3}',\n"
        "  gti_cut   = 1,\n"
        "  gti_output = 1,\n"
        "  gti_add_sc = 25,\n"
        "  gti_scale_beta  = 1,\n"
        "  gti_lam_sch = 1,\n"
        "  gti_ele_sc  = 1,\n"
        "  gti_vdw_sc  = 1,\n"
        "  gti_cut_sc  = 2,\n"
        "  scalpha = 0.5,\n"
        "  scbeta = 1.0,\n"
        "  gti_cut_sc_on   = 7,\n"
        "  gti_cut_sc_off  = 9,\n"
        "  gti_ele_exp     = 2,\n"
        "  gti_vdw_exp     = 2,\n"
        "  gti_chg_keep    = 1,\n"
        "  gti_bat_sc      = 1,\n"
    )


def _write_d_sdr_equil_input(
    *,
    src: Path,
    dst: Path,
    replacements: dict[str, str],
    mk1: int,
    mk2: int,
    mk3: int,
    weight: float,
    restraint_mask: str,
) -> None:
    inserted_ti = False
    with src.open("rt") as fin, dst.open("wt") as fout:
        for line in fin:
            if line.lstrip().startswith("/") and not inserted_ti:
                fout.write(
                    _d_sdr_ti_block(
                        mk1=mk1,
                        mk2=mk2,
                        mk3=mk3,
                        weight=weight,
                    )
                )
                inserted_ti = True
            if "mcwat" in line:
                line = "  mcwat = 0,\n"
            elif re.search(r"\bnmropt\s*=", line):
                line = "  nmropt = 1,\n"
            elif re.search(r"\brestraintmask\s*=", line):
                line = f"  restraintmask = '{restraint_mask}',\n"
            elif re.search(r"\bntp\s*=", line):
                line = "  ntp = 1,\n"
            elif re.search(r"\bcsurften\s*=", line):
                line = "  csurften = 0,\n"
            for key, value in replacements.items():
                line = line.replace(key, value)
            line = _replace_d_sdr_tokens(
                line,
                mk1=mk1,
                mk2=mk2,
                mk3=mk3,
                weight=weight,
            )
            fout.write(line)


def _sub_write(src: Path, dst: Path, repl: dict[str, str]) -> None:
    text = Path(src).read_text()
    for k, v in repl.items():
        text = text.replace(k, v)
    dst.write_text(text)


def _force_fe_mini_constraints(line: str) -> str:
    if re.search(r"\bntf\s*=", line):
        return "  ntf = 2,\n"
    if re.search(r"\bntc\s*=", line):
        return "  ntc = 2,\n"
    return line


def _force_softcore_mini_constraints(line: str) -> str:
    if re.search(r"\bntf\s*=", line):
        return "  ntf = 1,\n"
    if re.search(r"\bntc\s*=", line):
        return "  ntc = 2,\n"
    return line


def _force_x_mini_constraints(line: str) -> str:
    if re.search(r"\bntf\s*=", line):
        return "  ntf = 1,\n"
    if re.search(r"\bntc\s*=", line):
        return "  ntc = 2,\n"
    return line


def _staged_sdr_minimizations(sim, window_dir):
    if getattr(sim, "equilibration_profile", "batter") == "batter":
        return
    from batter._internal.ops.equil_profile import MIN_RMS

    for name in ("mini.in", "mini_eq.in"):
        path = window_dir / name
        deck = path.read_text()
        # Use the same unconstrained, force-based target as staged equilibration.
        deck = re.sub(r"(?im)^(\s*nt[cf]\s*=\s*)\d+", r"\g<1>1", deck)
        deck = re.sub(r"(?im)^(\s*maxcyc\s*=\s*)\d+", rf"\g<1>5000, drms={MIN_RMS:.9f}", deck)
        path.write_text(deck)


def _sub_write_fe_mini(src: Path, dst: Path, repl: dict[str, str]) -> None:
    text = Path(src).read_text()
    text = "".join(_force_fe_mini_constraints(line) for line in text.splitlines(True))
    for k, v in repl.items():
        text = text.replace(k, v)
    dst.write_text(text)


def _merge_consecutive(indices: Sequence[int]) -> List[Tuple[int, int]]:
    """Merge sorted indices into inclusive consecutive ranges.

    Parameters
    ----------
    indices : Sequence[int]
        Integer indices. Duplicates are allowed but will be removed.

    Returns
    -------
    list[tuple[int, int]]
        List of (start, end) inclusive ranges. If start == end, it's a singleton.
    """
    uniq = sorted(set(indices))
    if not uniq:
        return []

    ranges: List[Tuple[int, int]] = []
    start = prev = uniq[0]
    for x in uniq[1:]:
        if x == prev + 1:
            prev = x
            continue
        ranges.append((start, prev))
        start = prev = x
    ranges.append((start, prev))
    return ranges


def _ranges_to_str(ranges: Sequence[Tuple[int, int]]) -> str:
    """Convert ranges to selection segments like '5-8,10,12-14'."""
    parts: List[str] = []
    for a, b in ranges:
        parts.append(f"{a}" if a == b else f"{a}-{b}")
    return ",".join(parts)


def indices_to_selection(
    indices: Iterable[int],
) -> str:
    """Build a selection string from include or exclude indices
    """
    inc = sorted(set(indices))
    if not inc:
        raise ValueError("indices must be non-empty")

    inc_ranges = _merge_consecutive(inc)
    inc_str = _ranges_to_str(inc_ranges)

    return f"@{inc_str}"


def _write_cmass_dump_block(handle, *, istep1: int | str, disang: str = "disang.rest") -> None:
    """Write the AMBER wt/DUMPAVE footer used for cv/disang-driven runs."""
    handle.write(f" &wt type='DUMPFREQ', istep1={istep1}, /\n")
    handle.write(" &wt type='END', /\n")
    handle.write(f"DISANG={disang}\n")
    handle.write("DUMPAVE=cmass.txt\n")
    handle.write("LISTIN=POUT\n")
    handle.write("LISTOUT=POUT\n")


def _mcwat_fe_enabled(sim) -> bool:
    value = getattr(sim, "mcwat_fe", "no")
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"yes", "true", "1", "on"}


def _write_mcwat_block(handle, mask: str) -> None:
    handle.write("  mcwat = 1,\n")
    handle.write("  nmd = 1000,\n")
    handle.write("  nmc = 1000,\n")
    handle.write(f"  mcwatmask = \"{mask}\",\n")
    handle.write("  mcligshift = 15,\n")
    handle.write("  mcwatretry = 3000,\n")
    handle.write("  mcresstr = \"WAT\",\n")


def _write_mcwat_fe_block(handle, sim, mask: str) -> None:
    if _mcwat_fe_enabled(sim):
        _write_mcwat_block(handle, mask)


def _component_l_cmass_dumpfreq(ntwx: int) -> int:
    """Use denser restraint-energy traces for component l than trajectory output."""
    return max(1, min(int(ntwx), 1000))


# ------------------------- generic equil files ------------------------- #

def write_sim_files(ctx: BuildContext, *, infe: bool) -> None:
    """
    Writes minimization/NVT/NPT inputs and mdin-XX files based on
    release schedule; fills in temperature, restraint file names, etc.
    Also (optionally) injects extra CA restraints via ctx.extra['extra_restraints']
    **only** into mdin-XX files (NOT eqnpt.in).
    """
    sim = ctx.sim
    work = ctx.working_dir
    amber_dir = ctx.amber_dir

    temperature = sim.temperature
    mol = ctx.residue_name
    # Keep infe disabled while nmropt/disang mirrors the cv restraints.
    infe_flag = "0"

    # disang anchor triplet (L1/L2/L3)
    with open(work / "disang.rest", "r") as f:
        parts = f.readline().split()
        L1 = parts[6].strip()
        L2 = parts[7].strip()
        L3 = parts[8].strip()



    first_residue_is_dummy = None
    if getattr(sim, "equilibration_profile", "batter") != "batter":
        from batter._internal.ops.equil_profile import write_profile
        first_residue_is_dummy = write_profile(ctx)
    else:
        if (work / "equilibration-profile.started").exists():
            raise ValueError("Cannot replace an executed az_mdrun equilibration with the BATTER profile.")
        (work / "equilibration-profile.json").unlink(missing_ok=True)
        _sub_write_fe_mini(amber_dir / "mini.in", work / "mini.in", {"_lig_name_": mol})

    # eqnvt.in
    _sub_write(
        amber_dir / "eqnvt.in",
        work / "eqnvt.in",
        {"_temperature_": f"{temperature}", "_lig_name_": mol},
    )

    # eqnpt0.in
    eqnpt0_src = amber_dir / (
        "eqnpt0.in" if sim.membrane_simulation else "eqnpt0-water.in"
    )
    _sub_write(
        eqnpt0_src,
        work / "eqnpt0.in",
        {"_temperature_": f"{temperature}", "_lig_name_": mol},
    )

    # eqnpt.in
    eqnpt_src = amber_dir / (
        "eqnpt.in" if sim.membrane_simulation else "eqnpt-water.in"
    )
    _sub_write(
        eqnpt_src,
        work / "eqnpt.in",
        {"_temperature_": f"{temperature}", "_lig_name_": mol},
    )

    # eqnpt-eq.in (longer equil with restraints on non-loop regions)
    non_loop_mask = _resolve_non_loop_mask(ctx, shift=2)
    eqnpt_src = amber_dir / (
        "eqnpt-eq.in" if sim.membrane_simulation else "eqnpt-water-eq.in"
    )
    _sub_write(
        eqnpt_src,
        work / "eqnpt_eq.in",
        {
            "_temperature_": f"{temperature}",
            "_lig_name_": mol,
            "_non_loop_": non_loop_mask,
        },
    )

    # Additional equilibration inputs for disappear/appear stages
    _sub_write(
        amber_dir / "eqnpt-disappear.in",
        work / "eqnpt_disappear.in",
        {
            "_temperature_": f"{temperature}",
            "_lig_name_": mol,
            "_enable_infe_": infe_flag,
            "disang_file": "disang",
            "_non_loop_": non_loop_mask,
        },
    )
    _sub_write(
        amber_dir / "eqnpt-appear.in",
        work / "eqnpt_appear.in",
        {
            "_temperature_": f"{temperature}",
            "_lig_name_": mol,
            "_enable_infe_": infe_flag,
            "disang_file": "disang",
            "_non_loop_": non_loop_mask,
        },
    )

    # mdin-template for runtime chunking (total_steps is the total target)
    mdin_src = amber_dir / "mdin-equil"
    base_text = mdin_src.read_text()
    if first_residue_is_dummy is False:
        # An imported Amber system may start with protein instead of a dummy.
        # Release the default frame hold while preserving explicit selections.
        base_text, removed = re.subn(r"(?m)^\s*restraintmask\s*=\s*['\"]:1['\"],\s*$", "", base_text)
        if removed:
            base_text = re.sub(r"(?m)^(\s*ntr\s*=\s*)1\b", r"\g<1>0", base_text)
    total_steps = int(getattr(sim, "eq_steps", 0) or 0)
    if total_steps <= 0:
        total_steps = 0

    # compute extra mask once for equil (applied to template)
    extra_mask, extra_fc = _maybe_extra_mask(ctx, work, resid_shift=1)

    text = (
        base_text.replace("_temperature_", f"{temperature}")
        .replace("_enable_infe_", infe_flag)
        .replace("_lig_name_", mol)
        .replace("_num-steps_", f"{total_steps}")
        .replace("disang_file", "disang")
    )

    # Prepend total eq steps marker for runtime scripts (comment starts with '!')
    text = f"! total_steps={total_steps}\n{text}"
    (work / "mdin-template").write_text(text)

    prmtop_for_masks = _find_prmtop_for_masks(work)
    _apply_restraintmask_length_limit(
        work / "mdin-template", prmtop_for_masks,
        extra_restraint=(extra_mask, extra_fc) if extra_mask else None,
    )
    _apply_restraintmask_length_limit(work / "eqnpt0.in", prmtop_for_masks)
    _apply_restraintmask_length_limit(work / "eqnpt.in", prmtop_for_masks)
    _apply_restraintmask_length_limit(work / "eqnpt_eq.in", prmtop_for_masks)
    _apply_restraintmask_length_limit(work / "eqnpt_disappear.in", prmtop_for_masks)
    _apply_restraintmask_length_limit(work / "eqnpt_appear.in", prmtop_for_masks)

    logger.debug(f"[Equil] Simulation input files written under {work}")


# ------------------------- FE components: z / d ------------------------- #


def _sim_files_d_sdr_charge_transfer(
    ctx: BuildContext,
    lambdas: Sequence[float],
    *,
    vac_atoms: int,
    vac_pdb: Path,
    ligand_resids: Sequence[int],
    non_loop_mask: str,
    prmtop_for_masks: Optional[Path],
    cache_dir: Path,
    cache_master: bool,
    extra_mask: Optional[str],
    extra_fc: float,
) -> None:
    """Write ABFE_diff d-component inputs with charge-balanced SDR bookkeeping."""
    if len(ligand_resids) != 3:
        raise ValueError(
            "ABFE_diff d-component SDR charge-transfer requires three ligand "
            f"residues in {vac_pdb}: bound ligand, solvent alchemical "
            "charge-transfer copy, and solvent neutral charge-mask copy."
        )

    sim = ctx.sim
    comp = ctx.comp
    mol = ctx.residue_name
    win = ctx.win
    windows_dir = ctx.window_dir
    amber_dir = ctx.amber_dir
    temperature = sim.temperature
    steps2 = sim.dic_n_steps[comp]
    ntwx = sim.ntwx
    weight = lambdas[win if win != -1 else 0]

    mk1, mk2, mk3 = [int(resid) for resid in ligand_resids[:3]]
    solvent_ligand_restraint_mask = f":{mk2},{mk3}"
    receptor_solvent_restraint_mask = (
        f"((@CA & {non_loop_mask}) | {solvent_ligand_restraint_mask}) & !@H="
    )
    production_restraint_mask = f"({solvent_ligand_restraint_mask}) & !@H="
    initial_equil_restraint_mask = (
        f"(@CA,C,N,P31 | {solvent_ligand_restraint_mask}) & !@H="
    )
    template_mdin = amber_dir / "mdin-diff-sdr"
    template_mini = amber_dir / "mini-diff-sdr"

    if not template_mdin.exists() or not template_mini.exists():
        missing = [
            path.name
            for path in (template_mdin, template_mini)
            if not path.exists()
        ]
        raise FileNotFoundError(
            "Missing ABFE_diff d-component template(s): " + ", ".join(missing)
        )

    n_steps_run_per_lambda, _n_lambdas, dynlmb, n_steps_run = (
        build_dyna_steps_run_per_lambda()
    )
    if win != -1:
        n_steps_run = fe_window_equil_steps(0.002)
        n_steps_run_per_lambda = n_steps_run

    eq_path = windows_dir / "eq.in"
    with template_mdin.open("rt") as fin, eq_path.open("wt") as fout:
        for line in fin:
            if "ntx = 5" in line:
                line = "ntx = 1,\n"
            elif "ntwx = " in line:
                line = f"ntwx = {n_steps_run_per_lambda},\n"
            elif "ntwprt = " in line:
                line = "\n"
            elif "irest" in line:
                line = "irest = 0,\n"
            elif "dt = " in line:
                line = "dt = 0.002,\n"
            elif "nmropt = " in line:
                line = "nmropt = 1,\n"
            elif "restraint_wt = " in line:
                line = "restraint_wt = 10,\n"
            elif "restraintmask" in line:
                line = f"restraintmask = '{receptor_solvent_restraint_mask}',\n"
            elif "gti_bat_sc" in line:
                line = "  gti_bat_sc      = 1,\n"

            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-atoms_", str(vac_atoms))
                .replace("_num-steps_", str(n_steps_run))
            )
            line = _replace_d_sdr_tokens(
                line,
                mk1=mk1,
                mk2=mk2,
                mk3=mk3,
                weight=weight,
            )
            fout.write(line)

    with eq_path.open("a") as mdin:
        mdin.write(" ntwv = -1,\n")
        if win == -1:
            mdin.write(f" dynlmb = {dynlmb},\n")
            mdin.write(f" ntave = {n_steps_run_per_lambda},\n")
        mdin.write(f" \n mbar_states = {len(lambdas):02d}\n")
        mdin.write("  mbar_lambda =")
        for lam in lambdas:
            mdin.write(f" {lam:6.5f},")
        mdin.write("\n")
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))
    if win != -1:
        _apply_fe_handoff_restraint(
            eq_path,
            restraint_mask=_ligand_handoff_restraint_mask(
                window_dir=windows_dir,
                vac_pdb=vac_pdb,
                ligand_resids=ligand_resids,
            ),
            total_steps=n_steps_run,
            cache_dir=cache_dir,
        )
    _apply_restraintmask_length_limit(
        eq_path,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag=_fe_eq_cache_tag(comp, win),
        cache_master=cache_master,
    )

    mdin_template = windows_dir / "mdin-template"
    chunk_steps = _fe_production_chunk_steps(int(steps2))
    with template_mdin.open("rt") as fin, mdin_template.open("wt") as fout:
        fout.write(f"! total_steps={steps2}\n")
        for line in fin:
            if "restraintmask" in line:
                line = f"restraintmask = '{production_restraint_mask}',\n"
            elif "gti_bat_sc" in line:
                line = "  gti_bat_sc      = 1,\n"
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-atoms_", str(vac_atoms))
                .replace("_num-steps_", str(chunk_steps))
            )
            line = _replace_d_sdr_tokens(
                line,
                mk1=mk1,
                mk2=mk2,
                mk3=mk3,
                weight=weight,
            )
            fout.write(line)

    with mdin_template.open("a") as mdin:
        _write_mcwat_fe_block(mdin, sim, f":{mk1}")
        mdin.write(f" \n mbar_states = {len(lambdas):02d}\n")
        mdin.write("  mbar_lambda =")
        for lam in lambdas:
            mdin.write(f" {lam:6.5f},")
        mdin.write("\n")
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))

    _apply_restraintmask_length_limit(
        mdin_template,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag=f"{comp}-mdin-template",
        extra_restraint=(extra_mask, extra_fc) if extra_mask else None,
        cache_master=cache_master,
    )

    for out_name in ("mini.in", "mini_eq.in"):
        with template_mini.open("rt") as fin, (windows_dir / out_name).open("wt") as fout:
            for line in fin:
                line = _force_softcore_mini_constraints(line)
                if "restraintmask" in line:
                    line = f"  restraintmask = '{initial_equil_restraint_mask}',\n"
                elif "gti_bat_sc" in line:
                    line = "  gti_bat_sc      = 1,\n"
                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("lbd_val", f"{float(weight):6.5f}")
                    .replace("_lig_name_", mol)
                )
                line = _replace_d_sdr_tokens(
                    line,
                    mk1=mk1,
                    mk2=mk2,
                    mk3=mk3,
                    weight=weight,
                )
                fout.write(line)

    _write_d_sdr_equil_input(
        src=amber_dir / "eqnpt0-uno.in",
        dst=windows_dir / "eqnpt0.in",
        replacements={"_temperature_": str(temperature), "_lig_name_": mol},
        mk1=mk1,
        mk2=mk2,
        mk3=mk3,
        weight=weight,
        restraint_mask=initial_equil_restraint_mask,
    )
    _write_d_sdr_equil_input(
        src=amber_dir / "eqnpt-uno.in",
        dst=windows_dir / "eqnpt.in",
        replacements={"_temperature_": str(temperature), "_lig_name_": mol},
        mk1=mk1,
        mk2=mk2,
        mk3=mk3,
        weight=weight,
        restraint_mask=initial_equil_restraint_mask,
    )
    _write_d_sdr_equil_input(
        src=amber_dir / "eqnpt-uno-eq.in",
        dst=windows_dir / "eqnpt_eq.in",
        replacements={
            "_temperature_": str(temperature),
            "_lig_name_": mol,
            "_non_loop_": non_loop_mask,
        },
        mk1=mk1,
        mk2=mk2,
        mk3=mk3,
        weight=weight,
        restraint_mask=receptor_solvent_restraint_mask,
    )

    (windows_dir / "lambda.sch").write_text(
        "TypeRestBA, smooth_step2, symmetric, 1.0, 0.0\n"
    )

    _staged_sdr_minimizations(sim, windows_dir)
    logger.debug(
        f"[sim_files_d] wrote charge-balanced SDR inputs in {windows_dir} "
        f"for win={win}, weight={weight:0.5f}, masks=:{mk1}/{mk2}/{mk3}"
    )


@register_sim_files("e")
@register_sim_files("f")
@register_sim_files("v")
@register_sim_files("w")
def sim_files_dd(ctx: BuildContext, lambdas: Sequence[float]) -> None:
    """Write the four traditional double-decoupling component inputs.

    Components ``e``/``f`` are the bound/solvent charge legs and use a
    two-copy linear transformation.  Components ``v``/``w`` are the
    corresponding single-topology soft-core Lennard-Jones legs.
    """
    sim = ctx.sim
    comp = ctx.comp.lower()
    if sim.dec_method != "dd":
        raise ValueError(
            f"Traditional component {comp!r} requires dec_method='dd', got {sim.dec_method!r}."
        )
    if comp not in {"e", "f", "v", "w"}:
        raise ValueError(f"Unsupported traditional DD component: {comp!r}")

    windows_dir = ctx.window_dir
    amber_dir = ctx.amber_dir
    mol = ctx.residue_name
    win = ctx.win
    temperature = sim.temperature
    ntwx = int(sim.ntwx)
    total_steps = int(sim.dic_n_steps[comp])
    weight = float(lambdas[win if win != -1 else 0])
    charge_leg = comp in {"e", "f"}
    bound_leg = comp in {"e", "v"}

    vac_pdb = windows_dir / "vac.pdb"
    if not vac_pdb.exists():
        raise FileNotFoundError(f"Missing required file: {vac_pdb}")
    ligand_resids = _ligand_resids_from_pdb(vac_pdb, mol)
    expected_copies = 2 if charge_leg else 1
    if len(ligand_resids) != expected_copies:
        raise ValueError(
            f"DD component {comp!r} requires {expected_copies} {mol!r} residue "
            f"copy/copies, found {ligand_resids} in {vac_pdb}."
        )
    mk1 = ligand_resids[0]
    mk2 = ligand_resids[1] if charge_leg else None
    template_name = "mdin-ch-dd" if charge_leg else "mdin-lj-dd"
    mini_name = "mini-ch-dd" if charge_leg else "mini-lj-dd"
    template = amber_dir / template_name
    mini_template = amber_dir / mini_name
    ntwprt_atoms = _fe_ntwprt_atom_count(windows_dir, sim.all_atoms)
    prmtop_for_masks = _find_prmtop_for_masks(windows_dir)
    cache_dir = windows_dir.parent / ".restraintmask_cache"
    cache_master = win == -1
    non_loop_mask = _resolve_non_loop_mask(ctx, shift=2) if bound_leg else ""
    extra_mask, extra_fc = _maybe_extra_mask(ctx, windows_dir) if bound_leg else (None, 0.0)

    def render_dynamic_input(
        destination: Path,
        *,
        steps: int,
        chunk_steps: int,
        seed: bool,
    ) -> None:
        restrain_solvent = not bound_leg and (
            seed or getattr(sim, "dd_solvent_restraint", "none") == "legacy_all_atoms"
        )
        with template.open("rt") as fin, destination.open("wt") as fout:
            if not seed:
                fout.write(f"! total_steps={steps}\n")
            for line in fin:
                if seed and "ntx = 5" in line:
                    line = "  ntx = 1,\n"
                elif seed and "irest = 1" in line:
                    line = "  irest = 0,\n"
                elif seed and "dt = " in line:
                    line = "  dt = 0.002,\n"
                elif seed and "ntwx = " in line and win == -1:
                    line = f"  ntwx = {chunk_steps},\n"
                elif seed and "ntwprt = " in line and win == -1:
                    # Scaffold trajectories are converted into full-system
                    # restart files for each lambda window.  A reduced
                    # trajectory cannot be read with the full topology.
                    line = "\n"
                elif not bound_leg and "nmropt = " in line:
                    line = "  nmropt = 0,\n"
                elif (seed or not bound_leg) and "ntr = " in line:
                    line = f"  ntr = {int(seed or restrain_solvent)},\n"
                elif not bound_leg and not restrain_solvent and "restraint_wt = " in line:
                    line = "  restraint_wt = 0.0,\n"
                elif "restraintmask" in line:
                    if bound_leg and seed:
                        line = (
                            "  restraintmask = "
                            f"'((@CA & {non_loop_mask}) | :{mol}) & !@H=',\n"
                        )
                    elif not bound_leg:
                        mask = f":{mol}" if restrain_solvent else ""
                        line = f"  restraintmask = '{mask}',\n"

                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("_num-atoms_", str(ntwprt_atoms))
                    .replace("_num-steps_", str(steps if seed else chunk_steps))
                    .replace("lbd_val", f"{weight:6.5f}")
                    .replace("mk1", str(mk1))
                )
                if mk2 is not None:
                    line = line.replace("mk2", str(mk2))
                fout.write(line)

        with destination.open("a") as mdin:
            if seed and win == -1:
                mdin.write("  ntwv = -1,\n")
                mdin.write(f"  dynlmb = {1.0 / (DEFAULT_FE_SEED_LAMBDA_STATES - 1)},\n")
                mdin.write(f"  ntave = {chunk_steps},\n")
            if bound_leg and not seed:
                mcwat_mask = ":" + ",".join(str(x) for x in ligand_resids)
                _write_mcwat_fe_block(mdin, sim, mcwat_mask)
            mdin.write(f"  mbar_states = {len(lambdas)}\n")
            mdin.write("  mbar_lambda =")
            for lbd in lambdas:
                mdin.write(f" {lbd:6.5f},")
            mdin.write("\n  infe = 0,\n /\n")
            if bound_leg:
                _write_cmass_dump_block(mdin, istep1=ntwx)
            else:
                mdin.write(" &wt type='END', /\n")

        if seed and win != -1 and bound_leg:
            _apply_fe_handoff_restraint(
                destination,
                restraint_mask=_ligand_handoff_restraint_mask(
                    window_dir=windows_dir,
                    vac_pdb=vac_pdb,
                    ligand_resids=ligand_resids,
                ),
                total_steps=steps,
                cache_dir=cache_dir,
            )
        _apply_restraintmask_length_limit(
            destination,
            prmtop_for_masks,
            extra_restraint=(extra_mask, extra_fc) if extra_mask and not seed else None,
            cache_dir=cache_dir,
            cache_tag=(
                _fe_eq_cache_tag(comp, win)
                if seed
                else f"{comp}-mdin-template"
            ),
            cache_master=cache_master,
        )

    seed_chunk, _seed_states, _dynlmb, seed_steps = (
        build_dyna_steps_run_per_lambda()
    )
    if win != -1:
        seed_steps = fe_window_equil_steps(0.002)
        seed_chunk = seed_steps
    render_dynamic_input(
        windows_dir / "eq.in",
        steps=int(seed_steps),
        chunk_steps=int(seed_chunk),
        seed=True,
    )
    render_dynamic_input(
        windows_dir / "mdin-template",
        steps=total_steps,
        chunk_steps=_fe_production_chunk_steps(total_steps),
        seed=False,
    )

    with mini_template.open("rt") as fin, (windows_dir / "mini.in").open("wt") as fout:
        for line in fin:
            line = _force_softcore_mini_constraints(line)
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("lbd_val", f"{weight:6.5f}")
                .replace("mk1", str(mk1))
                .replace("_lig_name_", mol)
            )
            if mk2 is not None:
                line = line.replace("mk2", str(mk2))
            fout.write(line)

    with (amber_dir / "mini.in").open("rt") as fin, (
        windows_dir / "mini_eq.in"
    ).open("wt") as fout:
        for line in fin:
            fout.write(_force_fe_mini_constraints(line).replace("_lig_name_", mol))

    # The DD charge topology contains two coincident ligand copies.  Amber's
    # TI machinery excludes the cross-topology interaction, while a plain
    # minimization sees the overlap as an infinite Lennard-Jones clash.  Keep
    # TI active from the very first minimization for the charge legs.
    if charge_leg:
        shutil.copy2(windows_dir / "mini.in", windows_dir / "mini_eq.in")

    def enable_charge_ti_for_equil(path: Path) -> None:
        if not charge_leg:
            return
        lines = path.read_text().splitlines(keepends=True)
        if any(re.search(r"\bicfe\s*=", line) for line in lines):
            return
        ti_block = [
            "  icfe = 1, clambda = 0.0,\n",
            f"  timask1 = ':{mk1}', timask2 = ':{mk2}',\n",
            "  ifsc = 0,\n",
            f"  crgmask = ':{mk2}',\n",
            "  gti_cut = 1, gti_output = 1, gti_add_sc = 25,\n",
            "  gti_scale_beta = 1,\n",
            "  gti_cut_sc_on = 7, gti_cut_sc_off = 9,\n",
            "  gti_ele_exp = 2, gti_vdw_exp = 2,\n",
            "  gti_chg_keep = 1,\n",
        ]
        for index, line in enumerate(lines):
            if line.strip() == "/":
                lines[index:index] = ti_block
                path.write_text("".join(lines))
                return
        raise ValueError(f"Could not find &cntrl terminator in DD equil input: {path}")

    if bound_leg:
        ordinary_inputs = (
            ("eqnpt0-uno.in", "eqnpt0.in"),
            ("eqnpt-uno.in", "eqnpt.in"),
            ("eqnpt-uno-eq.in", "eqnpt_eq.in"),
        )
    else:
        ordinary_inputs = (
            ("eqnpt0-lig.in", "eqnpt0.in"),
            ("eqnpt-lig.in", "eqnpt.in"),
            ("eqnpt-lig.in", "eqnpt_eq.in"),
        )
    for source_name, destination_name in ordinary_inputs:
        with (amber_dir / source_name).open("rt") as fin, (
            windows_dir / destination_name
        ).open("wt") as fout:
            for line in fin:
                if "mcwat" in line:
                    line = "  mcwat = 0,\n"
                line = line.replace("_temperature_", str(temperature)).replace(
                    "_lig_name_", mol
                )
                if bound_leg:
                    line = line.replace("_non_loop_", non_loop_mask)
                fout.write(line)
        enable_charge_ti_for_equil(windows_dir / destination_name)

    logger.debug(
        "[sim_files_dd] wrote {} leg inputs for comp={!r}, win={}, weight={:.5f}",
        "bound" if bound_leg else "solvent",
        comp,
        win,
        weight,
    )


@register_sim_files("d")
@register_sim_files("z")
def sim_files_z(ctx: BuildContext, lambdas: Sequence[float]) -> None:
    """
    Create per-window MD input files for component 'z' (UNO-REST style),
    supporting decoupling methods 'sdr' and 'dd'. Optionally applies
    extra CA restraints via ctx.extra['extra_restraints'] to mdin-XX only.
    """
    work: Path = ctx.working_dir
    sim = ctx.sim
    comp = ctx.comp
    mol = ctx.residue_name
    win = ctx.win
    windows_dir = ctx.window_dir
    cache_dir = windows_dir.parent / ".restraintmask_cache"
    cache_master = win == -1
    all_atoms = sim.all_atoms
    non_loop_mask = _resolve_non_loop_mask(ctx, shift=3)

    if not hasattr(sim, "dec_method"):
        raise AttributeError(
            "SimulationConfig is missing 'dec_method'. "
            "Set 'dec_method' to 'sdr' or 'dd' in the YAML."
        )
    dec_method = sim.dec_method
    if dec_method not in {"sdr", "dd"}:
        raise ValueError(
            f"Decoupling method '{dec_method}' not recognized. Use 'sdr' or 'dd'."
        )

    temperature = sim.temperature
    steps2 = sim.dic_n_steps[comp]
    ntwx = sim.ntwx

    weight = lambdas[win if win != -1 else 0]

    # Count the FE trajectory prefix: reduced trajectories keep the non-water
    # system prefix, including ions, while all_atoms=yes writes the full system.
    vac_pdb = windows_dir / "vac.pdb"
    if not vac_pdb.exists():
        raise FileNotFoundError(f"Missing required file: {vac_pdb}")
    ntwprt_atoms = _fe_ntwprt_atom_count(windows_dir, all_atoms)

    u = mda.Universe(vac_pdb.as_posix())
    mol_ref_ag = u.select_atoms(f'resname {mol}')
    ligand_resids_ordered = [int(res.resid) for res in mol_ref_ag.residues]
    ligand_resids = sorted(set(ligand_resids_ordered))
    if not ligand_resids:
        raise ValueError(f"No residues with resname {mol!r} found in {vac_pdb}")
    ref_resid = ligand_resids[0]
    ref_lig_in_site_mask = f':{int(ref_resid)}'

    amber_dir = ctx.amber_dir
    prmtop_for_masks = _find_prmtop_for_masks(windows_dir)
    coion_selection = _co_alchemical_ion_selection(ctx)
    coion_groups = _co_alchemical_restraint_groups(coion_selection)

    # compute extra mask once for this window root; applied to mdin-XX only
    extra_mask, extra_fc = _maybe_extra_mask(ctx, windows_dir, resid_shift=2)

    if comp == "d" and dec_method == "sdr":
        _sim_files_d_sdr_charge_transfer(
            ctx,
            lambdas,
            vac_atoms=ntwprt_atoms,
            vac_pdb=vac_pdb,
            ligand_resids=ligand_resids_ordered,
            non_loop_mask=non_loop_mask,
            prmtop_for_masks=prmtop_for_masks,
            cache_dir=cache_dir,
            cache_master=cache_master,
            extra_mask=extra_mask,
            extra_fc=extra_fc,
        )
        return

    if dec_method == "sdr":
        if len(ligand_resids_ordered) != 2:
            raise ValueError(f"SDR z requires one site and one bulk {mol!r} copy in {vac_pdb}.")
        mk1, mk2 = ligand_resids_ordered
        ref_lig_in_site_mask = f":{mk1}"
        template_mdin = amber_dir / "mdin-unorest"
        template_mini = amber_dir / "mini-unorest"

        # first write eq.in
        # it will gradually increase lambda value
        n_steps_run_per_lambda, n_lambdas, dynlmb, n_steps_run = build_dyna_steps_run_per_lambda()
        if win != -1:
            n_steps_run = fe_window_equil_steps(0.002)
            n_steps_run_per_lambda = n_steps_run
        out_path = windows_dir / "eq.in"
        with template_mdin.open("rt") as fin, out_path.open("wt") as fout:
            for line in fin:
                if "ntx = 5" in line:
                    line = "ntx = 1,\n"
                # save every lambda value
                elif "ntwx = " in line:
                    line = f"ntwx = {n_steps_run_per_lambda},\n"
                # write all atoms
                elif "ntwprt = " in line:
                    line = "\n"
                elif "irest" in line:
                    line = "irest = 0,\n"
                elif "dt = " in line:
                    line = "dt = 0.002,\n"
                elif "nmropt = " in line:
                    line = "nmropt = 1,\n"
                elif "restraint_wt = " in line:
                    line = "restraint_wt = 10,\n"
                elif "restraintmask" in line:
                    rm = line.split("=", 1)[1].strip().rstrip(",").replace("'", "")
                    if rm == "":
                        line = f"restraintmask = '((@CA & {non_loop_mask}) | :{mol}) & !@H='\n"
                        #line = f"restraintmask = '(@CA | :{mol}) & !@H='\n"
                    else:
                        #line = f"restraintmask = '(@CA | :{mol} | {rm} ) & !@H='\n"
                        line = f"restraintmask = '((@CA & {non_loop_mask}) | :{mol} | {rm} ) & !@H='\n"

                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("_num-atoms_", str(ntwprt_atoms))
                    .replace("_num-steps_", str(n_steps_run))
                    .replace("lbd_val", f"{float(weight):6.5f}")
                    .replace("mk1", str(mk1))
                    .replace("mk2", str(mk2))
                )
                fout.write(line)

        with out_path.open("a") as mdin:
            # also save velocity info
            mdin.write(f" ntwv = -1,\n")
            # run dynlmb
            # if window is -1
            if win == -1:
                mdin.write(f" dynlmb = {dynlmb},\n")
                mdin.write(f" ntave = {n_steps_run_per_lambda},\n")
            # run mcwat
            mdin.write("  mcwat = 1,\n")
            mdin.write("  nmd = 1000,\n")
            mdin.write("  nmc = 1000,\n")
            mdin.write(f"  mcwatmask = \"{ref_lig_in_site_mask}\",\n")
            mdin.write("  mcligshift = 15,\n")
            mdin.write("  mcwatretry = 3000,\n")
            mdin.write("  mcresstr = \"WAT\",\n")
            mdin.write(f" \n mbar_states = {len(lambdas):02d}\n")
            mdin.write("  mbar_lambda =")
            for lam in lambdas:
                mdin.write(f" {lam:6.5f},")
            mdin.write("\n")
            # no need to run infe as everything is restrainted
            mdin.write("  infe = 0,\n")
            mdin.write(" /\n")
            _write_cmass_dump_block(mdin, istep1=int(ntwx))
        if win != -1:
            _apply_fe_handoff_restraint(
                out_path,
                restraint_mask=_ligand_handoff_restraint_mask(
                    window_dir=windows_dir,
                    vac_pdb=vac_pdb,
                    ligand_resids=ligand_resids_ordered,
                ),
                total_steps=n_steps_run,
                cache_dir=cache_dir,
            )
        _apply_restraintmask_length_limit(
            out_path,
            prmtop_for_masks,
            cache_dir=cache_dir,
            cache_tag=_fe_eq_cache_tag(comp, win),
            cache_master=cache_master,
        )

        # end eq.in

        # write mdin-template
        n_steps_run = str(_fe_production_chunk_steps(int(steps2)))
        out_path = windows_dir / f"mdin-template"
        with template_mdin.open("rt") as fin, out_path.open("wt") as fout:
            fout.write(f"! total_steps={steps2}\n")
            for line in fin:
                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("_num-atoms_", str(ntwprt_atoms))
                    .replace("_num-steps_", str(n_steps_run))
                    .replace("lbd_val", f"{float(weight):6.5f}")
                    .replace("mk1", str(mk1))
                    .replace("mk2", str(mk2))
                )
                fout.write(line)

        with out_path.open("a") as mdin:
            _write_mcwat_fe_block(mdin, sim, ref_lig_in_site_mask)
            mdin.write(f" \n mbar_states = {len(lambdas):02d}\n")
            mdin.write("  mbar_lambda =")
            for lam in lambdas:
                mdin.write(f" {lam:6.5f},")
            mdin.write("\n")
            mdin.write("  infe = 0,\n")
            mdin.write(" /\n")
            _write_cmass_dump_block(mdin, istep1=int(ntwx))

        # Patch mdin with extra restraints (only mdin-XX)
        _apply_restraintmask_length_limit(
            out_path,
            prmtop_for_masks,
            cache_dir=cache_dir,
            cache_tag=f"{comp}-mdin-template",
            extra_restraint=(extra_mask, extra_fc) if extra_mask else None,
            cache_master=cache_master,
        )

        # end mdin-template

        # mini.in
        with (
            template_mini.open("rt") as fin,
            (windows_dir / "mini.in").open("wt") as fout,
        ):
            for line in fin:
                line = _force_softcore_mini_constraints(line)
                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("lbd_val", f"{float(weight):6.5f}")
                    .replace("mk1", str(mk1))
                    .replace("mk2", str(mk2))
                    .replace("_lig_name_", mol)
                )
                fout.write(line)
        # end mini.in

    else:  # dd
        extra_ctx = ctx.extra or {}
        if "infe" not in extra_ctx:
            raise KeyError(
                "BuildContext.extra missing 'infe'. Ensure BaseBuilder sets this flag."
            )
        # Keep infe disabled while nmropt/disang mirrors the cv restraints.
        infe_flag = 0
        mk1 = ref_resid
        template_mdin = amber_dir / "mdin-unorest-dd"
        template_mini = amber_dir / "mini-unorest-dd"

        n_steps_run_per_lambda, _, dynlmb, n_steps_run = (
            build_dyna_steps_run_per_lambda()
        )
        if win != -1:
            n_steps_run = fe_window_equil_steps(0.002)
            n_steps_run_per_lambda = n_steps_run
        eq_path = windows_dir / "eq.in"
        with template_mdin.open("rt") as fin, eq_path.open("wt") as fout:
            for line in fin:
                if "ntx = 5" in line:
                    line = "ntx = 1,\n"
                elif "irest" in line:
                    line = "irest = 0,\n"
                elif "dt = " in line:
                    line = "dt = 0.002,\n"
                elif "ntwx = " in line:
                    line = f"ntwx = {n_steps_run_per_lambda},\n"
                elif win == -1 and "ntwprt = " in line:
                    # Seed extraction uses the full topology with cpptraj, so
                    # the scaffold trajectory must contain every atom.
                    line = "\n"
                elif "restraint_wt = " in line:
                    line = "restraint_wt = 0.2,\n"
                elif "restraintmask" in line:
                    rm = (
                        line.split("=", 1)[1]
                        .strip()
                        .rstrip(",")
                        .replace("'", "")
                    )
                    if rm == "":
                        line = f"restraintmask = '((@CA & {non_loop_mask}) | :{mol}) & !@H='\n"
                        #line = f"restraintmask = '(@CA | :{mol}) & !@H='\n"
                    else:
                        line = f"restraintmask = '((@CA & {non_loop_mask}) | :{mol} | {rm} ) & !@H='\n"
                        #line = f"restraintmask = '(@CA | :{mol}) | {rm} ) & !@H='\n"
                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("_num-atoms_", str(ntwprt_atoms))
                    .replace("_num-steps_", str(n_steps_run))
                    .replace("lbd_val", f"{float(weight):6.5f}")
                    .replace("mk1", str(mk1))
                )
                fout.write(line)
        with eq_path.open("a") as mdin:
            if win == -1:
                mdin.write(" ntwv = -1,\n")
                mdin.write(f" dynlmb = {dynlmb},\n")
                mdin.write(f" ntave = {n_steps_run_per_lambda},\n")
            mdin.write(f" \n mbar_states = {len(lambdas)}\n")
            mdin.write("  mbar_lambda =")
            for lbd in lambdas:
                mdin.write(f" {lbd:6.5f},")
            mdin.write("\n")
            mdin.write(f"  infe = {infe_flag},\n")
            mdin.write(" /\n")
            _write_cmass_dump_block(mdin, istep1=int(ntwx))
        _apply_co_alchemical_ti_masks(
            eq_path,
            ligand_mask=f":{mk1}",
            selection=coion_selection,
        )
        if coion_selection is not None:
            _ensure_ntr_enabled(eq_path)
        if win != -1:
            _apply_fe_handoff_restraint(
                eq_path,
                restraint_mask=_ligand_handoff_restraint_mask(
                    window_dir=windows_dir,
                    vac_pdb=vac_pdb,
                    ligand_resids=ligand_resids_ordered,
                ),
                total_steps=n_steps_run,
                cache_dir=cache_dir,
                additional_groups=coion_groups,
            )
        _apply_restraintmask_length_limit(
            eq_path,
            prmtop_for_masks,
            cache_dir=cache_dir,
            cache_tag=_fe_eq_cache_tag(comp, win),
            cache_master=cache_master,
            additional_groups=coion_groups if win == -1 else (),
        )

        # production template
        n_steps_run = str(_fe_production_chunk_steps(int(steps2)))
        out_path = windows_dir / "mdin-template"
        with template_mdin.open("rt") as fin, out_path.open("wt") as fout:
            fout.write(f"! total_steps={steps2}\n")
            for line in fin:
                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("_num-atoms_", str(ntwprt_atoms))
                    .replace("_num-steps_", n_steps_run)
                    .replace("lbd_val", f"{float(weight):6.5f}")
                    .replace("mk1", str(mk1))
                )
                fout.write(line)

        with out_path.open("a") as mdin:
            _write_mcwat_fe_block(mdin, sim, ref_lig_in_site_mask)
            mdin.write(f" \n mbar_states = {len(lambdas)}\n")
            mdin.write("  mbar_lambda =")
            for lbd in lambdas:
                mdin.write(f" {lbd:6.5f},")
            mdin.write("\n")
            mdin.write(f"  infe = {infe_flag},\n")
            mdin.write(" /\n")
            _write_cmass_dump_block(mdin, istep1=int(ntwx))
        _apply_co_alchemical_ti_masks(
            out_path,
            ligand_mask=f":{mk1}",
            selection=coion_selection,
        )
        if coion_selection is not None:
            _ensure_ntr_enabled(out_path)
        # Patch mdin with extra restraints (only mdin-template)
        _apply_restraintmask_length_limit(
            out_path,
            prmtop_for_masks,
            cache_dir=cache_dir,
            cache_tag=f"{comp}-mdin-template",
            extra_restraint=(extra_mask, extra_fc) if extra_mask else None,
            cache_master=cache_master,
            additional_groups=coion_groups,
        )

        with (
            template_mini.open("rt") as fin,
            (windows_dir / "mini.in").open("wt") as fout,
        ):
            for line in fin:
                line = _force_softcore_mini_constraints(line)
                line = (
                    line.replace("_temperature_", str(temperature))
                    .replace("lbd_val", f"{float(weight):6.5f}")
                    .replace("mk1", str(mk1))
                    .replace("_lig_name_", mol)
                )
                fout.write(line)
        _apply_co_alchemical_ti_masks(
            windows_dir / "mini.in",
            ligand_mask=f":{mk1}",
            selection=coion_selection,
        )
        if coion_selection is not None:
            _enable_cartesian_restraint_component(
                windows_dir / "mini.in",
                str(coion_selection["selected_atom_mask"]),
            )

    # Always emit mini_eq.in, eqnpt0.in, eqnpt.in from UNO templates (no extra restraints here)
    with (
        (amber_dir / "mini.in").open("rt") as fin,
        (windows_dir / "mini_eq.in").open("wt") as fout,
    ):
        for line in fin:
            line = _force_fe_mini_constraints(line)
            fout.write(line.replace("_lig_name_", mol))

    with (
        (amber_dir / "eqnpt0-uno.in").open("rt") as fin,
        (windows_dir / "eqnpt0.in").open("wt") as fout,
    ):
        for line in fin:
            if "mcwat" in line:
                fout.write("  mcwat = 0,\n")
            else:
                fout.write(
                    line.replace("_temperature_", str(temperature)).replace(
                        "_lig_name_", mol
                    )
                )

    with (
        (amber_dir / "eqnpt-uno.in").open("rt") as fin,
        (windows_dir / "eqnpt.in").open("wt") as fout,
    ):
        for line in fin:
            if "mcwat" in line:
                fout.write("  mcwat = 0,\n")
            else:
                fout.write(
                    line.replace("_temperature_", str(temperature)).replace(
                        "_lig_name_", mol
                    )
                )
    # eqnpt-eq.in (longer equil with restraints on non-loop regions)
    non_loop_mask = _resolve_non_loop_mask(ctx, shift=2)
    eqnpt_src = amber_dir / (
        "eqnpt-uno-eq.in"
    )
    _sub_write(
        amber_dir / ("eqnpt-uno-eq.in"),
        windows_dir / "eqnpt_eq.in",
        {
            "_temperature_": str(temperature),
            "_lig_name_": mol,
            "_non_loop_": non_loop_mask,
        },
    )

    if coion_selection is not None:
        ion_mask = str(coion_selection["selected_atom_mask"])
        for ordinary_path in (
            windows_dir / "mini_eq.in",
            windows_dir / "eqnpt0.in",
            windows_dir / "eqnpt.in",
            windows_dir / "eqnpt_eq.in",
        ):
            _enable_cartesian_restraint_component(ordinary_path, ion_mask)

    (windows_dir / "lambda.sch").write_text(
        "TypeRestBA, smooth_step2, symmetric, 1.0, 0.0\n"
    )

    if dec_method == "sdr":
        _staged_sdr_minimizations(sim, windows_dir)
    logger.debug(
        f"[sim_files_z] wrote mdin/mini/eq inputs in {windows_dir} for comp='{comp}', win={win}, weight={weight:0.5f}"
    )


# ------------------------- FE component: l ------------------------- #


def _write_l_mdin_from_equil_template(
    *,
    src: Path,
    dst: Path,
    mol: str,
    replacements: dict[str, str],
    total_steps: int,
    ntwx: int,
    eq_seed: bool,
    chunk_steps: int | None = None,
    rest_ramp: tuple[float, float] | None = None,
    cmass_dumpfreq: int | None = None,
    mcwat_fe_mask: str | None = None,
) -> None:
    inserted_rest_weight = False
    mcwat_fe = bool(mcwat_fe_mask)
    mcwat_mask = mcwat_fe_mask or ""
    saw_mcwat = False
    inserted_mcwat_block = False
    nstlim_steps = int(chunk_steps if chunk_steps is not None else total_steps)
    with src.open("rt") as fin, dst.open("wt") as fout:
        if not eq_seed:
            fout.write(f"! total_steps={total_steps}\n")
        for line in fin:
            if eq_seed:
                if re.search(r"\bntx\s*=", line):
                    line = "  ntx = 1,\n"
                elif re.search(r"\birest\s*=", line):
                    line = "  irest = 0,\n"
                elif re.search(r"\bntwx\s*=", line):
                    line = f"  ntwx = {int(ntwx)},\n"
                elif re.search(r"\bntwr\s*=", line):
                    line = f"  ntwr = {int(ntwx)},\n"
                elif re.search(r"\bdt\s*=", line):
                    line = "  dt = 0.002,\n"
            if re.search(r"\bmcwat\s*=", line):
                line = "  mcwat = 1,\n" if mcwat_fe else "  mcwat = 0,\n"
                saw_mcwat = True
            elif mcwat_fe and re.search(r"\bmcwatmask\s*=", line):
                line = f"  mcwatmask = \"{mcwat_mask}\",\n"
            elif re.search(r"\bnstlim\s*=", line):
                line = f"  nstlim = {nstlim_steps},\n"
            elif re.search(r"\binfe\s*=", line):
                line = "  infe = 0,\n"
            elif (
                mcwat_fe
                and not saw_mcwat
                and not inserted_mcwat_block
                and re.match(r"\s*/\s*$", line)
            ):
                _write_mcwat_block(fout, mcwat_mask)
                inserted_mcwat_block = True
            if rest_ramp is not None and "type='DUMPFREQ'" in line and not inserted_rest_weight:
                fout.write(
                    " &wt type='REST', istep1=0, "
                    f"istep2={int(total_steps)}, value1={float(rest_ramp[0]):.8g}, "
                    f"value2={float(rest_ramp[1]):.8g}, /\n"
                )
                inserted_rest_weight = True
            if cmass_dumpfreq is not None and "type='DUMPFREQ'" in line:
                line = re.sub(
                    r"istep1\s*=\s*[^,/\s]+",
                    f"istep1={_component_l_cmass_dumpfreq(int(cmass_dumpfreq))}",
                    line,
                )
            line = (
                line.replace("_num-steps_", str(nstlim_steps))
                .replace("_lig_name_", mol)
                .replace("disang_file", "disang")
            )
            for key, value in replacements.items():
                line = line.replace(key, value)
            fout.write(line)
        if mcwat_fe and not saw_mcwat and not inserted_mcwat_block:
            _write_mcwat_block(fout, mcwat_mask)


@register_sim_files("l")
def sim_files_l(ctx: BuildContext, lambdas: Sequence[float]) -> None:
    """
    Ligand conformational-restraint component.

    No alchemical masks are used. AMBER reads ligand torsion restraints through
    ``nmropt=1``/``DISANG``; RESTMBARAnalysis later evaluates the fixed-window
    restraint Hamiltonians from the generated cpptraj traces.
    """
    sim = ctx.sim
    mol = ctx.residue_name
    comp = ctx.comp
    win = ctx.win
    windows_dir = ctx.window_dir
    amber_dir = ctx.amber_dir
    temperature = sim.temperature
    n_steps = int(sim.dic_n_steps[comp])
    ntwx = int(sim.ntwx)
    lambdas = list(lambdas)
    if not lambdas:
        raise ValueError("[sim_files:l] component l requires a lambda schedule.")
    weight = float(lambdas[win if win != -1 else 0])
    mdin_replacements = {
        "_temperature_": str(temperature),
        "_cutoff_": str(sim.cut),
        "_gamma_ln_": str(sim.gamma_ln),
        "_p_coupling_": "3" if sim.membrane_simulation else "1",
        "_c_surften_": "3" if sim.membrane_simulation else "0",
        "_barostat_": str(sim.barostat),
        "_step_": str(sim.dt),
        "_ntpr_": str(sim.ntpr),
        "_ntwr_": str(sim.ntwr),
        "_ntwe_": str(sim.ntwe),
        "_ntwx_": str(ntwx),
        "_enable_mcwat_": "0",
        "_enable_infe_": "0",
    }

    prmtop_for_masks = _find_prmtop_for_masks(windows_dir)
    cache_dir = windows_dir.parent / ".restraintmask_cache"
    cache_master = win == -1

    # Generic equilibration/minimization stages keep nmropt=0; the seed ramp is
    # applied only in eq.in after the usual density/relaxation stages.
    _sub_write_fe_mini(amber_dir / "mini.in", windows_dir / "mini_eq.in", {"_lig_name_": mol})
    _sub_write_fe_mini(amber_dir / "mini.in", windows_dir / "mini.in", {"_lig_name_": mol})

    eqnpt0_src = amber_dir / (
        "eqnpt0.in" if sim.membrane_simulation else "eqnpt0-water.in"
    )
    eqnpt_src = amber_dir / (
        "eqnpt.in" if sim.membrane_simulation else "eqnpt-water.in"
    )
    eqnpt_eq_src = amber_dir / (
        "eqnpt-eq.in" if sim.membrane_simulation else "eqnpt-water-eq.in"
    )
    non_loop_mask = _resolve_non_loop_mask(ctx, shift=2)
    _sub_write(
        eqnpt0_src,
        windows_dir / "eqnpt0.in",
        {"_temperature_": str(temperature), "_lig_name_": mol},
    )
    _sub_write(
        eqnpt_src,
        windows_dir / "eqnpt.in",
        {"_temperature_": str(temperature), "_lig_name_": mol},
    )
    _sub_write(
        eqnpt_eq_src,
        windows_dir / "eqnpt_eq.in",
        {
            "_temperature_": str(temperature),
            "_lig_name_": mol,
            "_non_loop_": non_loop_mask,
        },
    )

    n_steps_run_per_lambda, _, _, n_steps_run = (
        build_dyna_steps_run_per_lambda()
    )
    if win != -1:
        n_steps_run = fe_window_equil_steps(0.002)
        n_steps_run_per_lambda = n_steps_run

    _write_l_mdin_from_equil_template(
        src=amber_dir / "mdin-equil",
        dst=windows_dir / "eq.in",
        mol=mol,
        replacements=mdin_replacements,
        total_steps=n_steps_run,
        ntwx=n_steps_run_per_lambda,
        eq_seed=True,
        rest_ramp=(0.0, 1.0) if win == -1 else None,
        cmass_dumpfreq=n_steps_run_per_lambda,
    )
    if win != -1:
        vac_pdb = windows_dir / "vac.pdb"
        _apply_fe_handoff_restraint(
            windows_dir / "eq.in",
            restraint_mask=_ligand_handoff_restraint_mask(
                window_dir=windows_dir,
                vac_pdb=vac_pdb,
                ligand_resids=_ligand_resids_from_pdb(vac_pdb, mol),
            ),
            total_steps=n_steps_run,
            cache_dir=cache_dir,
        )
    _apply_restraintmask_length_limit(
        windows_dir / "eq.in",
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag=_fe_eq_cache_tag(comp, win),
        cache_master=cache_master,
    )

    _write_l_mdin_from_equil_template(
        src=amber_dir / "mdin-equil",
        dst=windows_dir / "mdin-template",
        mol=mol,
        replacements=mdin_replacements,
        total_steps=n_steps,
        ntwx=ntwx,
        eq_seed=False,
        chunk_steps=_fe_production_chunk_steps(n_steps),
        cmass_dumpfreq=ntwx,
        mcwat_fe_mask=f":{mol}" if _mcwat_fe_enabled(sim) else None,
    )
    _apply_restraintmask_length_limit(
        windows_dir / "mdin-template",
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag="l-mdin-template",
        cache_master=cache_master,
    )

    (windows_dir / "ligand_dihedral_schedule.json").write_text(
        json.dumps(
            {
                "component": "l",
                "window": win,
                "lambda": weight,
                "lambdas": [float(x) for x in lambdas],
                "lig_dihcf_force": float(getattr(sim, "lig_dihcf_force", 0.0) or 0.0),
                "amber_mbar": False,
                "analysis": "RESTMBARAnalysis evaluates restraint energies from restraints.in/cpptraj traces.",
            },
            indent=2,
        )
        + "\n"
    )

    logger.debug(
        f"[sim_files_l] wrote ligand-dihedral restraint inputs in {windows_dir} "
        f"for win={win}, weight={weight:0.5f}"
    )


# ------------------------- FE component: x ------------------------- #


@register_sim_files("x")
def sim_files_x(ctx: BuildContext, lambdas: Sequence[float]) -> None:
    """
    RBFE (x-component) sim_files.

    Uses mdin-ex / eqnpt-ex.in templates to build per-window inputs for
    relative transformations (ligand pair).
    """
    sim = ctx.sim
    comp = ctx.comp
    mol_ref = ctx.residue_name
    septop = str(getattr(sim, "fe_type", "")).lower() == "relative_septop"
    extra = ctx.extra or {}
    mol_alt = extra.get("residue_alt")
    non_loop_mask = _resolve_non_loop_mask(ctx, shift=3)


    if not mol_alt:
        raise ValueError(
            "RBFE component 'x' requires residue_alt in BuildContext.extra."
        )

    windows_dir = ctx.window_dir
    win = ctx.win
    cache_dir = windows_dir.parent / ".restraintmask_cache"
    cache_master = win == -1
    
    temperature = sim.temperature
    steps2 = sim.dic_n_steps[comp]
    ntwx = sim.ntwx

    weight = lambdas[ctx.win if ctx.win != -1 else 0]

    # Count the FE trajectory prefix: reduced trajectories keep the non-water
    # system prefix, including ions, while all_atoms=yes writes the full system.
    all_atoms = sim.all_atoms
    vac_pdb = windows_dir / "vac.pdb"
    if not vac_pdb.exists():
        raise FileNotFoundError(f"Missing required file: {vac_pdb}")
    ntwprt_atoms = _fe_ntwprt_atom_count(windows_dir, all_atoms)

    # Each endpoint contains one copy at the site and one in bulk. Older
    # preparations can have retained lipids, ions or cofactors between the
    # reference and alternate residues in the full nonwater prefix.
    scmk_dict = json.loads((windows_dir.parent / "x-1" / "scmask.json").read_text())
    universe = mda.Universe(vac_pdb.as_posix())
    ref_copies = universe.select_atoms(f"resname {mol_ref}").residues
    alt_copies = universe.select_atoms(f"resname {mol_alt}").residues
    if mol_ref == mol_alt or len(ref_copies) != 2 or len(alt_copies) != 2:
        raise ValueError(f"RBFE requires separate site and bulk copies of {mol_ref} and {mol_alt} in {vac_pdb}.")
    ref_site, ref_bulk = ref_copies
    alt_site, alt_bulk = alt_copies
    ref_ids = (ref_site.resindex + 1, ref_bulk.resindex + 1)
    alt_ids = (alt_site.resindex + 1, alt_bulk.resindex + 1)
    lig_in_site_mask = f":{ref_ids[0]},{alt_ids[0]}"
    mk1 = f":{ref_ids[0]},{alt_ids[1]}"
    mk2 = f":{ref_ids[1]},{alt_ids[0]}"

    for index, site, bulk in ((1, ref_site, alt_bulk), (2, alt_site, ref_bulk)):
        site_atoms = set(site.atoms.indices + 1)
        bulk_atoms = set(bulk.atoms.indices + 1)
        if (set(scmk_dict[f"scmk{index}_all_indices"]) != site_atoms | bulk_atoms
                or not set(scmk_dict[f"scmk{index}_cc_site_indices"]) <= site_atoms
                or not set(scmk_dict[f"scmk{index}_cc_solvent_indices"]) <= bulk_atoms):
            raise ValueError(f"RBFE endpoint {index} atom mapping disagrees with the ligand copies in {vac_pdb}.")

    solvent_anchors = []
    for index, residue in ((1, alt_bulk), (2, ref_bulk)):
        mapped = scmk_dict[f"scmk{index}_cc_solvent_indices"]
        heavy = [atom.index + 1 for atom in residue.atoms if not _atom_is_hydrogen(atom)]
        if not heavy:
            raise ValueError(f"No heavy atom for the bulk restraint of {residue.resname} in {vac_pdb}.")
        candidates = [atom for atom in heavy if atom in mapped] if mapped and not septop else heavy
        solvent_anchors.append(_first_absolute_atom_mask(candidates or heavy))
    ligand_cc_solvent_first_atom_mask = " | ".join(solvent_anchors)
    scmk1_all_indices = indices_to_selection(scmk_dict["scmk1_all_indices"])
    scmk2_all_indices = indices_to_selection(scmk_dict["scmk2_all_indices"])
    if septop:
        scmk1 = scmk1_all_indices
        scmk2 = scmk2_all_indices
        # During pre-window equilibration, keep all four ligand copies close to
        # their staged poses. Production uses the lighter solvent-anchor mask
        # plus lambda-dependent Boresch restraints for the bound ligands.
        eq_ligand_restraint_mask = ":" + ",".join(map(str, (*ref_ids, *alt_ids)))
    else:
        scmk1_exclude_indice = np.concatenate([
                        scmk_dict["scmk1_cc_solvent_indices"],
                        scmk_dict['scmk1_cc_site_indices']
        ])
        scmk2_exclude_indice = np.concatenate([
            scmk_dict["scmk2_cc_solvent_indices"],
            scmk_dict['scmk2_cc_site_indices']
        ])
        scmk_common_core_indice = np.concatenate([
            scmk1_exclude_indice,
            scmk2_exclude_indice,
        ])
        scmk1_exclude_indice = indices_to_selection(scmk1_exclude_indice)
        scmk2_exclude_indice = indices_to_selection(scmk2_exclude_indice)
        scmk_common_core_indice = indices_to_selection(scmk_common_core_indice)
        scmk1 = f'{scmk1_all_indices} & !{scmk1_exclude_indice}'
        scmk2 = f'{scmk2_all_indices} & !{scmk2_exclude_indice}'
        eq_ligand_restraint_mask = scmk_common_core_indice

    noshakemk = ":" + ",".join(map(str, (*ref_ids, *alt_ids)))

    amber_dir = ctx.amber_dir
    prmtop_for_masks = _find_prmtop_for_masks(windows_dir)
    cache_dir = windows_dir.parent / ".restraintmask_cache"
    cache_master = ctx.win == -1

    # optional extra restraints (only applied to mdin-template)
    extra_mask, extra_fc = _maybe_extra_mask(ctx, windows_dir, resid_shift=2)

    template_mdin = amber_dir / "mdin-ex"
    if not template_mdin.exists():
        raise FileNotFoundError(f"Missing RBFE mdin template: {template_mdin}")

    eq_path = windows_dir / "eq.in"
    n_steps_run_per_lambda, n_lambdas, dynlmb, n_steps_run = build_dyna_steps_run_per_lambda()
    if win != -1:
        n_steps_run = fe_window_equil_steps(0.002)
        n_steps_run_per_lambda = n_steps_run

    with template_mdin.open("rt") as fin, eq_path.open("wt") as fout:
        for line in fin:
            if "ntx = 5" in line:
                line = "  ntx = 1,\n"
            elif "irest" in line:
                line = "  irest = 0,\n"
            # save every lambda value
            elif "ntwx = " in line:
                line = f"ntwx = {n_steps_run_per_lambda},\n"
            # write all atoms
            elif "ntwprt = " in line:
                line = f"\n"
            elif "dt = " in line:
                line = "  dt = 0.002,\n"
            elif "restraint_wt = " in line:
                line = f"  restraint_wt = 5,\n"
            elif "nmropt = " in line:
                line = "  nmropt = 1,\n"
            elif "restraintmask" in line:
                rm = line.split("=", 1)[1].strip().rstrip(",").replace("'", "")
                if rm == "":
                    # restraining 1) non-loop C-alpha 2) ligand stabilizing masks/anchors
                    line = f"restraintmask = '((@CA & {non_loop_mask}) | ({eq_ligand_restraint_mask}) ) & !@H='\n"
                    #line = (
                    #    "restraintmask = "
                    #    f"'(@CA | ({scmk1_exclude_indice}) ) & !@H=',\n"
                    #)
                else:
                    line = f"restraintmask = '((@CA & {non_loop_mask}) | ({eq_ligand_restraint_mask}) | {rm} ) & !@H='\n"
                    #line = (
                    #    "restraintmask = "
                    #    f"'(@CA | ({scmk1_exclude_indice}) | {rm} ) & !@H=',\n"
                    #)
                if len(line) > 256:
                    logger.debug(
                        f"[restraintmask] Mask exceeds 256 chars in eq.in; conversion will be applied after write."
                    )
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-atoms_", str(ntwprt_atoms))
                .replace("_num-steps_", str(n_steps_run))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("timk1", mk1)
                .replace("timk2", mk2)
                .replace("scmk1", scmk1)
                .replace("scmk2", scmk2)
                .replace("noshakemk", noshakemk)
            )
            fout.write(line)
            if septop and re.search(r"\bgti_vdw_exp\b", line):
                fout.write("  gti_bat_sc      = 1\n")
    with eq_path.open("a") as mdin:
        # also write velocity info
        mdin.write(f" ntwv = -1,\n")
        # run dynlmb
        if win == -1:
            mdin.write(f" dynlmb = {dynlmb},\n")
            mdin.write(f" ntave = {n_steps_run_per_lambda},\n")
        # run mcwat
        mdin.write(f"  mcwat = 1,\n")
        mdin.write(f"  nmd = 1000,\n")
        mdin.write(f"  nmc = 1000,\n")
        mdin.write(f"  mcwatmask = \"{lig_in_site_mask}\",\n")
        mdin.write(f"  mcligshift = 15,\n")
        mdin.write(f"  mcwatretry = 3000,\n")
        mdin.write(f"  mcresstr = \"WAT\",\n")
        mdin.write(f" \n mbar_states = {len(lambdas):02d}\n")
        mdin.write("  mbar_lambda =")
        for lam in lambdas:
            mdin.write(f" {lam:6.5f},")
        mdin.write("\n")
        # no need to run infe as everything is restrainted
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))
    if win != -1:
        _apply_fe_handoff_restraint(
            eq_path,
            restraint_mask=_rbfe_handoff_restraint_mask(
                window_dir=windows_dir,
                vac_pdb=vac_pdb,
                scmask=scmk_dict,
                ref_resids=ref_ids,
                alt_resids=alt_ids,
                septop=septop,
            ),
            total_steps=n_steps_run,
            cache_dir=cache_dir,
        )
    _apply_restraintmask_length_limit(
        eq_path,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag=_fe_eq_cache_tag(comp, win),
        cache_master=cache_master,
    )

    # --- mdin-template (production) ---
    chunk_steps = _fe_production_chunk_steps(int(steps2))
    out_path = windows_dir / "mdin-template"
    with template_mdin.open("rt") as fin, out_path.open("wt") as fout:
        fout.write(f"! total_steps={steps2}\n")
        for line in fin:
            if "restraintmask" in line:
                rm = line.split("=", 1)[1].strip().rstrip(",").replace("'", "")
                line = (
                    "restraintmask = "
                    f"'{_mask_with_added_component(rm, ligand_cc_solvent_first_atom_mask)}',\n"
                )
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-atoms_", str(ntwprt_atoms))
                .replace("_num-steps_", str(chunk_steps))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("timk1", str(mk1))
                .replace("timk2", str(mk2))
                .replace("scmk1", scmk1)
                .replace("scmk2", scmk2)
                .replace("noshakemk", noshakemk)
            )
            fout.write(line)
            if septop and re.search(r"\bgti_vdw_exp\b", line):
                fout.write("  gti_bat_sc      = 1\n")
    with out_path.open("a") as mdin:
        _write_mcwat_fe_block(mdin, sim, lig_in_site_mask)
        mdin.write(f" \n  mbar_states = {len(lambdas):02d}\n")
        mdin.write("  mbar_lambda =")
        for lam in lambdas:
            mdin.write(f" {lam:6.5f},")
        mdin.write("\n")
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))
    # Patch mdin with extra restraints (only mdin-template)
    _apply_restraintmask_length_limit(
        out_path,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag="x-mdin-template",
        extra_restraint=(extra_mask, extra_fc) if extra_mask else None,
        cache_master=cache_master,
    )

    # --- mini.in / mini_eq.in ---
    with (amber_dir / "mini-ex").open("rt") as fin, (windows_dir / "mini.in").open(
        "wt"
    ) as fout:
        for line in fin:
            line = _force_x_mini_constraints(line)
            line = (
                line.replace("_lig1_name_", mol_ref)
                .replace("_lig2_name_", mol_alt)
                .replace("timk1", mk1)
                .replace("timk2", mk2)
                .replace("scmk1", scmk1)
                .replace("scmk2", scmk2)
                .replace("noshakemk", noshakemk)
                .replace('lbd_val', f"{float(weight):6.5f}")
            )
            fout.write(line)
            if septop and re.search(r"\bgti_vdw_exp\b", line):
                fout.write("  gti_bat_sc      = 1\n")

    with (amber_dir / "mini-ex").open("rt") as fin, (windows_dir / "mini_eq.in").open(
        "wt"
    ) as fout:
        for line in fin:
            line = _force_fe_mini_constraints(line)
            line = (
                line.replace("_lig1_name_", mol_ref)
                .replace("_lig2_name_", mol_alt)
                .replace("timk1", str(mk1))
                .replace("timk2", str(mk2))
                .replace("scmk1", scmk1)
                .replace("scmk2", scmk2)
                .replace("noshakemk", noshakemk)
                .replace('lbd_val', f"{float(weight):6.5f}")
            )
            fout.write(line)
            if septop and re.search(r"\bgti_vdw_exp\b", line):
                fout.write("  gti_bat_sc      = 1\n")

    if septop:
        (windows_dir / "lambda.sch").write_text(
            "TypeRestBA, smooth_step2, symmetric, 1.0, 0.0\n"
        )

    _staged_sdr_minimizations(sim, windows_dir)
    logger.debug(
        f"[sim_files_x] wrote mdin/mini/eq inputs in {windows_dir} "
        f"for comp='x', win={ctx.win}, weight={weight:0.5f}"
    )


# ------------------------- FE component: y ------------------------- #


@register_sim_files("y")
def sim_files_y(ctx: BuildContext, lambdas: Sequence[float]) -> None:
    """
    Generate MD input files for ligand-only component 'y'.
    (No extra CA restraints apply to ligand-only eq inputs.)
    """
    sim = ctx.sim
    mol = ctx.residue_name
    windows_dir = ctx.window_dir
    cache_dir = windows_dir.parent / ".restraintmask_cache"
    cache_master = ctx.win == -1

    temperature = sim.temperature
    n_steps = sim.dic_n_steps["y"]
    ntwx = sim.ntwx

    weight = lambdas[ctx.win if ctx.win != -1 else 0]
    mk1 = 2  # ligand-only marker convention
    vac_pdb = windows_dir / "vac.pdb"
    if not vac_pdb.exists():
        raise FileNotFoundError(f"Missing required file: {vac_pdb}")
    # The solvent leg contains one DUM reference atom followed by the ligand.
    # Keep only that fixed reference in the production Cartesian restraint;
    # the ligand is held relative to it by the NMR distance restraint written
    # to disang.rest.
    dum_first_atom_mask = _first_residue_atom_mask(vac_pdb, resname="DUM")

    amber_dir = ctx.amber_dir
    prmtop_for_masks = _find_prmtop_for_masks(windows_dir)
    coion_selection = _co_alchemical_ion_selection(ctx)
    coion_groups = _co_alchemical_restraint_groups(coion_selection)

    # mini.in from ligand template
    with (
        (amber_dir / "mini-unorest-lig").open("rt") as fin,
        (windows_dir / "mini.in").open("wt") as fout,
    ):
        for line in fin:
            line = _force_softcore_mini_constraints(line)
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("mk1", str(mk1))
                .replace("_lig_name_", mol)
            )
            fout.write(line)
    _apply_co_alchemical_ti_masks(
        windows_dir / "mini.in",
        ligand_mask=f":{mk1}",
        selection=coion_selection,
    )
    if coion_selection is not None:
        _enable_cartesian_restraint_component(
            windows_dir / "mini.in",
            str(coion_selection["selected_atom_mask"]),
        )

    # mini_eq.in from generic mini template
    with (
        (amber_dir / "mini.in").open("rt") as fin,
        (windows_dir / "mini_eq.in").open("wt") as fout,
    ):
        for line in fin:
            line = _force_fe_mini_constraints(line)
            fout.write(line.replace("_lig_name_", mol))

    # eqnpt.in / eqnpt0.in / eqnpt_eq.in from ligand templates
    with (
        (amber_dir / "eqnpt-lig.in").open("rt") as fin,
        (windows_dir / "eqnpt.in").open("wt") as fout,
    ):
        for line in fin:
            fout.write(
                line.replace("_temperature_", str(temperature)).replace(
                    "_lig_name_", mol
                )
            )
    with (
        (amber_dir / "eqnpt0-lig.in").open("rt") as fin,
        (windows_dir / "eqnpt0.in").open("wt") as fout,
    ):
        for line in fin:
            fout.write(
                line.replace("_temperature_", str(temperature)).replace(
                    "_lig_name_", mol
                )
            )
    with (
        (amber_dir / "eqnpt-lig.in").open("rt") as fin,
        (windows_dir / "eqnpt_eq.in").open("wt") as fout,
    ):
        for line in fin:
            fout.write(
                line.replace("_temperature_", str(temperature)).replace(
                    "_lig_name_", mol
                )
            )

    if coion_selection is not None:
        ion_mask = str(coion_selection["selected_atom_mask"])
        for ordinary_path in (
            windows_dir / "mini_eq.in",
            windows_dir / "eqnpt0.in",
            windows_dir / "eqnpt.in",
            windows_dir / "eqnpt_eq.in",
        ):
            _enable_cartesian_restraint_component(ordinary_path, ion_mask)

    template = amber_dir / "mdin-unorest-lig"

    # short equilibration input
    seed_steps_per_state, _, seed_dynlmb, seed_total_steps = (
        build_dyna_steps_run_per_lambda()
    )
    eq_steps = (
        seed_total_steps
        if ctx.win == -1
        else fe_window_equil_steps(0.001)
    )
    eq_path = windows_dir / "eq.in"
    with template.open("rt") as fin, eq_path.open("wt") as fout:
        for line in fin:
            if "ntx = 5" in line:
                line = "  ntx = 1,\n"
            elif "irest" in line:
                line = "  irest = 0,\n"
            elif "dt = " in line:
                line = "  dt = 0.001,\n"
            elif ctx.win == -1 and "ntwx = " in line:
                line = f"  ntwx = {seed_steps_per_state},\n"
            elif "restraintmask" in line:
                rm = (
                    line.split("=", 1)[1]
                    .strip()
                    .rstrip(",")
                    .replace("'", "")
                )
                if rm == "":
                    line = f"  restraintmask = '(@CA | :{mol}) & !@H='\n"
                else:
                    line = f"  restraintmask = '(@CA | :{mol} | {rm}) & !@H='\n"
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-steps_", str(eq_steps))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("mk1", str(mk1))
                .replace("disang_file", "disang")
                .replace("_lig_name_", mol)
            )
            fout.write(line)

    with eq_path.open("a") as mdin:
        if ctx.win == -1:
            mdin.write("  ntwv = -1,\n")
            mdin.write(f"  dynlmb = {seed_dynlmb},\n")
            mdin.write(f"  ntave = {seed_steps_per_state},\n")
        mdin.write(f" \n  mbar_states = {len(lambdas)}\n")
        mdin.write("  mbar_lambda =")
        for lbd in lambdas:
            mdin.write(f" {lbd:6.5f},")
        mdin.write("\n")
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))
    _apply_co_alchemical_ti_masks(
        eq_path,
        ligand_mask=f":{mk1}",
        selection=coion_selection,
    )
    if coion_selection is not None:
        _ensure_ntr_enabled(eq_path)
    if ctx.win != -1:
        _apply_fe_handoff_restraint(
            eq_path,
            restraint_mask=_ligand_handoff_restraint_mask(
                window_dir=windows_dir,
                vac_pdb=vac_pdb,
                ligand_resids=_ligand_resids_from_pdb(vac_pdb, mol),
            ),
            total_steps=fe_window_equil_steps(0.001),
            cache_dir=cache_dir,
            additional_groups=coion_groups,
        )
    _apply_restraintmask_length_limit(
        eq_path,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag=_fe_eq_cache_tag("y", ctx.win),
        cache_master=cache_master,
        additional_groups=coion_groups if ctx.win == -1 else (),
    )

    # production template
    chunk_steps = _fe_production_chunk_steps(int(n_steps))
    out_path = windows_dir / "mdin-template"
    with template.open("rt") as fin, out_path.open("wt") as fout:
        fout.write(f"! total_steps={n_steps}\n")
        for line in fin:
            if "nmropt = " in line:
                line = "  nmropt = 1,\n"
            elif "restraintmask" in line:
                line = f"  restraintmask = '{dum_first_atom_mask}',\n"
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-steps_", str(chunk_steps))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("mk1", str(mk1))
                .replace("disang_file", "disang")
                .replace("_lig_name_", mol)
            )
            fout.write(line)

    with out_path.open("a") as mdin:
        _write_mcwat_fe_block(mdin, sim, f":{mol}")
        mdin.write(f" \n mbar_states = {len(lambdas)}\n")
        mdin.write("  mbar_lambda =")
        for lbd in lambdas:
            mdin.write(f" {lbd:6.5f},")
        mdin.write("\n")
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))
    _apply_co_alchemical_ti_masks(
        out_path,
        ligand_mask=f":{mk1}",
        selection=coion_selection,
    )
    if coion_selection is not None:
        _ensure_ntr_enabled(out_path)
    _apply_restraintmask_length_limit(
        out_path,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag="y-mdin-template",
        cache_master=cache_master,
        additional_groups=coion_groups,
    )

    logger.debug(
        f"[sim_files_y] wrote mdin/mini/eq inputs in {windows_dir} for comp='y', weight={weight:0.5f}"
    )


@register_sim_files("m")
def sim_files_m(ctx: BuildContext, lambdas: Sequence[float]) -> None:
    """
    Generate MD input files for vaccum ligand-only component 'm'.
    """
    sim = ctx.sim
    mol = ctx.residue_name
    windows_dir = ctx.window_dir
    cache_dir = windows_dir.parent / ".restraintmask_cache"
    cache_master = ctx.win == -1

    temperature = sim.temperature
    n_steps = sim.dic_n_steps["m"]
    ntwx = sim.ntwx

    weight = lambdas[ctx.win if ctx.win != -1 else 0]
    mk1 = 2  # ligand-only marker convention

    amber_dir = ctx.amber_dir
    vac_pdb = windows_dir / "vac.pdb"
    prmtop_for_masks = _find_prmtop_for_masks(windows_dir)

    # mini.in from ligand template
    with (
        (amber_dir / "mini-unorest-vacuum").open("rt") as fin,
        (windows_dir / "mini_eq.in").open("wt") as fout,
    ):
        for line in fin:
            line = _force_softcore_mini_constraints(line)
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("mk1", str(mk1))
                .replace("_lig_name_", mol)
            )
            fout.write(line)

    template = amber_dir / "mdin-unorest-vacuum"

    # short equilibration input
    eq_path = windows_dir / "eq.in"
    with template.open("rt") as fin, eq_path.open("wt") as fout:
        for line in fin:
            if "ntx = 5" in line:
                line = "  ntx = 1,\n"
            elif "irest" in line:
                line = "  irest = 0,\n"
            elif "dt = " in line:
                line = "  dt = 0.001,\n"
            elif "restraintmask" in line:
                rm = (
                    line.split("=", 1)[1]
                    .strip()
                    .rstrip(",")
                    .replace("'", "")
                )
                if rm == "":
                    line = f"  restraintmask = '(@CA | :{mol}) & !@H='\n"
                else:
                    line = f"  restraintmask = '(@CA | :{mol} | {rm}) & !@H='\n"
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-steps_", str(fe_window_equil_steps(0.001)))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("mk1", str(mk1))
                .replace("disang_file", "disang")
                .replace("_lig_name_", mol)
            )
            fout.write(line)

    with eq_path.open("a") as mdin:
        mdin.write(f" \n mbar_states = {len(lambdas)}\n")
        mdin.write("  mbar_lambda =")
        for lbd in lambdas:
            mdin.write(f" {lbd:6.5f},")
        mdin.write("\n")
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))
    if ctx.win != -1:
        _apply_fe_handoff_restraint(
            eq_path,
            restraint_mask=_ligand_handoff_restraint_mask(
                window_dir=windows_dir,
                vac_pdb=vac_pdb,
                ligand_resids=_ligand_resids_from_pdb(vac_pdb, mol),
            ),
            total_steps=fe_window_equil_steps(0.001),
            cache_dir=cache_dir,
        )
    _apply_restraintmask_length_limit(
        eq_path,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag=_fe_eq_cache_tag("m", ctx.win),
        cache_master=cache_master,
    )

    # production template
    chunk_steps = _fe_production_chunk_steps(int(n_steps))
    out_path = windows_dir / "mdin-template"
    with template.open("rt") as fin, out_path.open("wt") as fout:
        fout.write(f"! total_steps={n_steps}\n")
        for line in fin:
            line = (
                line.replace("_temperature_", str(temperature))
                .replace("_num-steps_", str(chunk_steps))
                .replace("lbd_val", f"{float(weight):6.5f}")
                .replace("mk1", str(mk1))
                .replace("disang_file", "disang")
                .replace("_lig_name_", mol)
            )
            fout.write(line)

    with out_path.open("a") as mdin:
        mdin.write(f" \n mbar_states = {len(lambdas)}\n")
        mdin.write("  mbar_lambda =")
        for lbd in lambdas:
            mdin.write(f" {lbd:6.5f},")
        mdin.write("\n")
        mdin.write("  infe = 0,\n")
        mdin.write(" /\n")
        _write_cmass_dump_block(mdin, istep1=int(ntwx))
    _apply_restraintmask_length_limit(
        out_path,
        prmtop_for_masks,
        cache_dir=cache_dir,
        cache_tag="m-mdin-template",
        cache_master=cache_master,
    )

    logger.debug(
        f"[sim_files_m] wrote mdin/mini/eq inputs in {windows_dir} for comp='m', weight={weight:0.5f}"
    )
