"""Prepare complex systems (protein/ligand/membrane) for simulations."""

from __future__ import annotations

from collections import Counter
import contextlib
import itertools
import json
import os
import shutil
import string
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.analysis import align
from MDAnalysis.analysis.dssp import DSSP
from MDAnalysis.lib.distances import self_capped_distance
from loguru import logger

from batter.config.utils import is_apo_ligand_path
from batter._internal.templates import BUILD_FILES_DIR as build_files_orig
from batter.orchestrate.state_registry import register_phase_state
from batter.pipeline.payloads import StepPayload, SystemParams
from batter.pipeline.step import ExecResult, Step
from batter.systemprep.artifacts import (
    docked_system_pdb_path,
    ligand_pdb_path,
    manifest_artifact_path,
)
from batter.systemprep.helpers import AMINO_ACID_SELECTION
from batter.systems.core import SimSystem
from batter.utils.builder_utils import (
    find_anchor_atoms,
    resolve_receptor_anchor_atoms,
)

_PROTEIN_BREAK_CA_DISTANCE_CUTOFF_A = 10.0
_PROTEIN_CAP_BOND_DISTANCE_CUTOFF_A = 1.9
_PROTEIN_PEPTIDE_BOND_DISTANCE_CUTOFF_A = 1.9
_PROTEIN_BREAK_CN_DISTANCE_CUTOFF_A = 2.5
_CHAIN_ID_ALPHABET = string.ascii_uppercase + string.ascii_lowercase + string.digits
_XY_ROTATION_REFINE_DEGREES = (45.0, 15.0, 5.0, 1.0)
_PROTEIN_TERMINAL_CAP_RESNAMES = "ACE NMA NME NHE"
_PROTEIN_TERMINAL_CAP_RESNAME_SET = set(_PROTEIN_TERMINAL_CAP_RESNAMES.split())
_PROTEIN_WITH_TERMINAL_CAPS = (
    f"(protein or resname {_PROTEIN_TERMINAL_CAP_RESNAMES})"
)

_DSSP_BACKBONE_NAME_GROUPS = (("N",), ("CA",), ("C",), ("O", "O1", "OT1"))
_PROTEIN_CAP_LINK_ATOMS = {
    "ACE": ("C", "N"),
    "NMA": ("N", "C"),
    "NME": ("N", "C"),
    "NHE": ("N", "C"),
}


def _membrane_lipid_contacts(lipids: mda.AtomGroup) -> dict:
    """Count severe inter-residue heavy-atom overlaps in the supplied periodic cell."""
    heavy = lipids[[not name.lstrip("0123456789").upper().startswith(("H", "D"))
                    for name in lipids.names]]
    pairs, distances = self_capped_distance(
        heavy.positions, max_cutoff=1.0, box=lipids.dimensions, method="nsgrid",
    )
    keep = heavy.resindices[pairs[:, 0]] != heavy.resindices[pairs[:, 1]]
    pairs, distances = pairs[keep], distances[keep]
    result = {"cutoff_angstrom": 1.0, "pair_count": len(pairs)}
    if len(pairs):
        index = int(np.argmin(distances))
        result["closest_distance_angstrom"] = float(distances[index])
        result["closest_pair"] = [
            {"index_1based": int(atom.index) + 1, "resid": int(atom.resid),
             "resname": atom.resname, "name": atom.name}
            for atom in heavy[pairs[index]]
        ]
        logger.warning(
            "Membrane has {} inter-residue lipid heavy-atom contacts within 1 Å "
            "under periodic boundaries (minimum {:.3f} Å). Inspect the input cell "
            "and lipid packing before production.", len(pairs), distances[index],
        )
    return result


def _as_abs(p: str | Path | None, base: Path) -> Path | None:
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else (base / p).resolve()


def _select_anchor_reference_ligand(
    ligand_order: Sequence[str],
    ligand_paths: Mapping[str, Any],
) -> tuple[str, bool]:
    """
    Return the ligand to use for receptor-anchor and L1 geometry setup.

    Mixed MD runs can include an apo dummy plus one or more real ligands. The
    dummy keeps downstream ligand-oriented setup code wired, but it should not
    drive ligand-pose receptor-anchor selection when a real ligand pose exists.
    """
    if not ligand_paths:
        raise ValueError("No ligands available for anchor reference selection.")

    ordered_names = [name for name in ligand_order if name in ligand_paths]
    seen_names = set(ordered_names)
    ordered_names.extend(
        name for name in sorted(ligand_paths, key=str) if name not in seen_names
    )
    for name in ordered_names:
        if not is_apo_ligand_path(ligand_paths[name]):
            return name, False
    return ordered_names[0], True


def _ligand_sdf_reference(path: Any, *, is_apo: bool) -> str | None:
    if is_apo:
        return None
    p = Path(path)
    if p.suffix.lower() != ".sdf":
        return None
    return str(p)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _normalize_input_ions(atoms) -> None:
    mapping = {"SOD": "Na+", "NA": "Na+", "POT": "K+", "K": "K+", "CLA": "Cl-", "CL": "Cl-"}
    for name, amber_name in mapping.items():
        group = atoms[atoms.resnames == name]
        if len(group):
            group.names = amber_name
            group.residues.resnames = amber_name


def _chain_id_from_index(index: int) -> str:
    if index >= len(_CHAIN_ID_ALPHABET):
        raise ValueError(
            "Too many protein fragments to encode in single-character PDB chain IDs. "
            f"Found fragment index {index + 1}, but only {len(_CHAIN_ID_ALPHABET)} IDs are available."
        )
    return _CHAIN_ID_ALPHABET[index]


def _single_atom_position(residue, name: str) -> np.ndarray | None:
    atoms = residue.atoms[residue.atoms.names == name]
    if len(atoms) != 1:
        return None
    return atoms.positions[0]


def _pdb_termini(universe: mda.Universe) -> set[int]:
    """Zero-based indices of atoms immediately before a source PDB TER record."""
    if hasattr(universe, "_batter_pdb_termini"):
        return universe._batter_pdb_termini
    indices = set()
    source = getattr(universe, "filename", None)
    if source and Path(source).suffix.lower() == ".pdb":
        last = -1
        with open(source) as stream:
            for line in stream:
                record = line[:6].strip()
                if record == "ENDMDL":
                    break
                if record in {"ATOM", "HETATM"}:
                    last += 1
                elif record == "TER" and last >= 0:
                    indices.add(last)
    if indices:
        residue_indices = universe.atoms.resindices
        for index in indices:
            if index + 1 < len(residue_indices) and residue_indices[index] == residue_indices[index + 1]:
                raise ValueError(
                    f"{source}: TER inside a parsed residue at atom {index + 1}. "
                    "Give residues on either side distinct chain IDs or residue identifiers."
                )
    universe._batter_pdb_termini = indices
    return indices


def _rotation_matrix_x(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=float,
    )


def _rotation_matrix_y(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=float,
    )


def _rotation_matrix_z(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def _apply_rotation(coords: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Apply a column-vector rotation matrix to row-vector coordinates."""
    return np.asarray(coords, dtype=float) @ rotation.T


def _fit_receptor_frame(u_prot, u_sys, selection):
    """Fit an imported system whose preparation transform is unknown."""
    mobile = u_prot.select_atoms(selection).select_atoms(
        "name CA and not resname ACE NMA NME NHE"
    )
    ref = u_sys.select_atoms(selection).select_atoms(
        "name CA and not resname ACE NMA NME NHE"
    )

    if mobile.n_atoms != ref.n_atoms:
        raise ValueError(
            f"Number of atoms in the alignment selection is different: protein_input: "
            f"{mobile.n_atoms} and system_input {ref.n_atoms} \n"
            f"The selection string is {selection} and name CA and not resname ACE NMA NME NHE\n"
            f"protein selected resids: {mobile.residues.resids}\n"
            f"system selected resids: {ref.residues.resids}\n"
            "set `protein_align` to a selection string that has the same number of atoms in both files"
            "when running `create_system`."
        )
    if not mobile.n_atoms:
        raise ValueError(f"Alignment selection {selection!r} matched no C-alpha atoms.")
    mobile_com = mobile.center(weights=None)
    ref_com = ref.center(weights=None)
    mobile_coord = mobile.positions - mobile_com
    ref_coord = ref.positions - ref_com

    rotation, _ = align.rotation_matrix(mobile_coord, ref_coord)
    if not np.isfinite(rotation).all():
        raise ValueError("Protein alignment did not yield a finite rotation.")
    return rotation, ref_com - _apply_rotation(mobile_com, rotation)


def _xy_box_score(coords: np.ndarray) -> tuple[float, float, float]:
    spans = np.ptp(coords, axis=0)
    return (
        float(spans[0] * spans[1]),
        float(spans[2]),
        float(spans[0] + spans[1]),
    )


def _score_lt(
    candidate: tuple[float, float, float],
    current: tuple[float, float, float],
    *,
    tol: float = 1e-6,
) -> bool:
    for cand_val, curr_val in zip(candidate, current):
        if cand_val < curr_val - tol:
            return True
        if cand_val > curr_val + tol:
            return False
    return False


def _principal_axis_rotations(coords: np.ndarray) -> list[np.ndarray]:
    _, _, vh = np.linalg.svd(coords, full_matrices=False)
    axes = vh.T
    if np.linalg.det(axes) < 0.0:
        axes[:, -1] *= -1.0

    rotations: list[np.ndarray] = [np.eye(3, dtype=float)]
    for perm in itertools.permutations(range(3)):
        permuted = axes[:, perm]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            basis = permuted * np.asarray(signs, dtype=float)
            if np.linalg.det(basis) <= 0.0:
                continue
            rotations.append(basis.T)
    return rotations


def _refine_xy_box_rotation(
    coords: np.ndarray,
    initial_rotation: np.ndarray,
    *,
    step_degrees: tuple[float, ...] = _XY_ROTATION_REFINE_DEGREES,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    best_rotation = np.asarray(initial_rotation, dtype=float)
    best_score = _xy_box_score(_apply_rotation(coords, best_rotation))

    for step_deg in step_degrees:
        while True:
            improved = False
            local_best_rotation = best_rotation
            local_best_score = best_score
            delta_values = (-step_deg, 0.0, step_deg)

            for dx, dy, dz in itertools.product(delta_values, repeat=3):
                if dx == dy == dz == 0.0:
                    continue
                delta_rotation = (
                    _rotation_matrix_z(dz)
                    @ _rotation_matrix_y(dy)
                    @ _rotation_matrix_x(dx)
                )
                candidate_rotation = delta_rotation @ best_rotation
                candidate_score = _xy_box_score(
                    _apply_rotation(coords, candidate_rotation)
                )
                if _score_lt(candidate_score, local_best_score):
                    local_best_rotation = candidate_rotation
                    local_best_score = candidate_score
                    improved = True

            if not improved:
                break
            best_rotation = local_best_rotation
            best_score = local_best_score

    return best_rotation, best_score


def _find_min_xy_box_rotation(
    coords: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(
            f"Expected an (N, 3) coordinate array for XY box optimization, got {coords.shape}."
        )
    if coords.shape[0] < 2:
        score = _xy_box_score(coords if len(coords) else np.zeros((1, 3), dtype=float))
        return np.eye(3, dtype=float), score, score

    centered = coords - coords.mean(axis=0, keepdims=True)
    before_score = _xy_box_score(centered)
    best_rotation = np.eye(3, dtype=float)
    best_score = before_score

    for rotation in _principal_axis_rotations(centered):
        refined_rotation, refined_score = _refine_xy_box_rotation(centered, rotation)
        if _score_lt(refined_score, best_score):
            best_rotation = refined_rotation
            best_score = refined_score

    return best_rotation, before_score, best_score


def _load_structure(path: str) -> mda.Universe:
    """Distinguish ordinary PDB insertion codes from five-digit XPDB numbering."""
    if Path(path).suffix.lower() != ".pdb":
        return mda.Universe(path)
    with open(path) as source:
        fields = []
        for line in source:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM  ", "HETATM")):
                fields.append(line[22:27])
    extended = any(field.isdigit() for field in fields)
    if extended and not any(field[-1:].isalpha() for field in fields):
        return mda.Universe(path, format="XPDB")

    universe = mda.Universe(path)
    if extended or np.any(universe.residues.resids >= 10000):
        # The PDB reader infers wrapping when a number falls by >5000. In
        # membrane inputs the protein can restart at 1 after thousands of waters.
        # Restore the on-disk numbers while retaining real insertion codes.
        _, first_atoms = np.unique(universe.atoms.resindices, return_index=True)
        numbers = universe.residues.resids.copy()
        codes = universe.residues.icodes.copy()
        for i, atom in enumerate(first_atoms):
            field = fields[atom]
            if field.isdigit():
                numbers[i] = int(field)
                codes[i] = ""
            elif field[:4].strip().lstrip("-").isdigit():
                numbers[i] = int(field[:4])
        universe.residues.resids = numbers
        universe.residues.icodes = codes
    return universe


def _load_restart_coordinates(universe: mda.Universe, path: str) -> None:
    """Load an Amber ASCII restart, retaining its optional periodic cell."""
    topology_box = universe.dimensions if hasattr(universe, "trajectory") else None
    universe.load_new(path, format="INPCRD")
    # The MDAnalysis INPCRD reader stops after the coordinates. A box, if
    # present, follows a whole coordinate block and optionally a velocity block.
    lines_per_block = (len(universe.atoms) + 1) // 2
    with open(path) as stream:
        next(stream)  # title
        next(stream)  # atom count and optional time
        count = 0
        last = ""
        for line in stream:
            if line.strip():
                count += 1
                last = line.rstrip()
    if count in (lines_per_block, 2 * lines_per_block):
        universe.dimensions = topology_box
        return
    if count not in (lines_per_block + 1, 2 * lines_per_block + 1):
        raise ValueError(f"Unexpected number of coordinate records in {path}.")
    fields = last.split()
    if len(fields) not in (3, 6):
        fields = [last[start:start + 12] for start in range(0, len(last), 12)]
    box = [float(field) for field in fields]
    if len(box) == 3:
        box.extend([90.0] * 3)
    if (len(box) != 6 or not np.isfinite(box).all() or min(box[:3]) <= 0
            or min(box[3:]) <= 0 or max(box[3:]) >= 180):
        raise ValueError(f"Invalid periodic cell in {path}: {box}")
    universe.dimensions = box


def _consecutive_residues(previous: int, previous_code: str, current: int, code: str) -> bool:
    return current == previous + 1 or (
        current == previous and len(code) == 1
        and (code == "A" if not previous_code else ord(code) == ord(previous_code) + 1)
    )


def _split_residues_on_breaks(
    residues,
    *,
    segid: str,
    chain_id: str,
    ca_distance_cutoff: float = _PROTEIN_BREAK_CA_DISTANCE_CUTOFF_A,
) -> tuple[list[list[Any]], list[str]]:
    residue_list = list(residues)
    if not residue_list:
        return [], []

    termini = _pdb_termini(residue_list[0].universe)
    fragments: list[list[Any]] = [[residue_list[0]]]
    warnings: list[str] = []

    for prev_residue, curr_residue in zip(residue_list, residue_list[1:]):
        reasons: list[str] = []
        prev_resid = int(prev_residue.resid)
        curr_resid = int(curr_residue.resid)
        prev_is_cap = (
            str(prev_residue.resname).strip() in _PROTEIN_TERMINAL_CAP_RESNAME_SET
        )
        curr_is_cap = (
            str(curr_residue.resname).strip() in _PROTEIN_TERMINAL_CAP_RESNAME_SET
        )

        distance = None
        if not (prev_is_cap or curr_is_cap):
            prev_c = _single_atom_position(prev_residue, "C")
            curr_n = _single_atom_position(curr_residue, "N")
            if prev_c is not None and curr_n is not None:
                distance = float(np.linalg.norm(prev_c - curr_n))
                if distance > _PROTEIN_BREAK_CN_DISTANCE_CUTOFF_A:
                    reasons.append(f"peptide C–N distance {distance:.2f} Å > {_PROTEIN_BREAK_CN_DISTANCE_CUTOFF_A} Å")
        if (
            int(prev_residue.atoms.indices[-1]) in termini
            or {"OXT", "OT2"}.intersection(prev_residue.atoms.names)
            or prev_residue.resname in {"NME", "NMA", "NHE"}
            or curr_residue.resname == "ACE"
        ):
            reasons.append("explicit chain terminus")
        peptide_connected = distance is not None and distance <= _PROTEIN_PEPTIDE_BOND_DISTANCE_CUTOFF_A
        if not peptide_connected and not _consecutive_residues(
            prev_resid, getattr(prev_residue, "icode", ""),
            curr_resid, getattr(curr_residue, "icode", ""),
        ) and not (
            curr_is_cap and curr_resid in {prev_resid, prev_resid + 1}
        ):
            reasons.append(f"resid discontinuity ({prev_resid} -> {curr_resid})")

        prev_ca = _single_atom_position(prev_residue, "CA")
        curr_ca = _single_atom_position(curr_residue, "CA")
        if (
            prev_ca is not None
            and curr_ca is not None
            and not (prev_is_cap or curr_is_cap)
        ):
            ca_distance = float(np.linalg.norm(curr_ca - prev_ca))
            if ca_distance > ca_distance_cutoff:
                reasons.append(
                    f"C-alpha distance {ca_distance:.1f} A > {ca_distance_cutoff:.1f} A"
                )

        if reasons:
            warnings.append(
                "Detected a protein break in system_prep "
                f"(segid={segid or '?'}, chain={chain_id or '?'}) "
                f"between residues {prev_resid} and {curr_resid}: "
                + "; ".join(reasons)
                + ". BATTER will split these residues into separate segments/chains."
            )
            fragments.append([])

        fragments[-1].append(curr_residue)

    return fragments, warnings


def _group_residues_by_source_identity(residues) -> list[list[Any]]:
    residue_list = list(residues)
    if not residue_list:
        return []

    groups: list[list[Any]] = [[residue_list[0]]]
    prev_chain_id = str(residue_list[0].atoms.chainIDs[0]).strip() if len(residue_list[0].atoms) else ""
    prev_segid = str(residue_list[0].segid).strip()

    for residue in residue_list[1:]:
        chain_id = str(residue.atoms.chainIDs[0]).strip() if len(residue.atoms) else ""
        segid = str(residue.segid).strip()
        if chain_id != prev_chain_id or segid != prev_segid:
            groups.append([])
        groups[-1].append(residue)
        prev_chain_id = chain_id
        prev_segid = segid

    return groups


def _residue_has_dssp_backbone(residue) -> bool:
    names = list(residue.atoms.names)
    return all(
        sum(names.count(atom_name) for atom_name in atom_names) == 1
        for atom_names in _DSSP_BACKBONE_NAME_GROUPS
    )


def _residue_label(residue) -> str:
    chain_id = str(residue.atoms.chainIDs[0]).strip() if len(residue.atoms) else ""
    segid = str(residue.segid).strip()
    chain_label = chain_id or segid or "?"
    return f"{residue.resname} {chain_label}:{int(residue.resid)}"


def _atomgroup_from_residues(residues: Sequence[Any]) -> mda.AtomGroup:
    universe = residues[0].universe
    return universe.residues[[int(residue.resindex) for residue in residues]].atoms


def _split_residues_for_dssp(residues) -> tuple[list[list[Any]], list[Any]]:
    """
    Build DSSP fragments from source chains while excluding incomplete residues.
    """
    dssp_fragments: list[list[Any]] = []
    skipped_residues: list[Any] = []

    for source_group in _group_residues_by_source_identity(residues):
        chain_id = (
            str(source_group[0].atoms.chainIDs[0]).strip()
            if len(source_group[0].atoms)
            else ""
        )
        segid = str(source_group[0].segid).strip()
        source_fragments, _ = _split_residues_on_breaks(
            source_group, segid=segid, chain_id=chain_id
        )

        for source_fragment in source_fragments:
            current: list[Any] = []
            for residue in source_fragment:
                if _residue_has_dssp_backbone(residue):
                    current.append(residue)
                    continue
                skipped_residues.append(residue)
                if current:
                    dssp_fragments.append(current)
                    current = []
            if current:
                dssp_fragments.append(current)

    return dssp_fragments, skipped_residues


def _run_dssp_by_chain_fragments(protein_atoms: mda.AtomGroup) -> np.ndarray:
    residues = protein_atoms.residues
    if residues.n_residues == 0:
        return np.array([])

    residue_positions = {
        int(residue.resindex): idx for idx, residue in enumerate(residues)
    }
    dssp_fragments, skipped_residues = _split_residues_for_dssp(residues)
    if skipped_residues:
        skipped_labels = ", ".join(_residue_label(res) for res in skipped_residues[:8])
        suffix = "..." if len(skipped_residues) > 8 else ""
        logger.warning(
            "Skipping {} protein residues with incomplete DSSP backbone atoms: {}{}",
            len(skipped_residues),
            skipped_labels,
            suffix,
        )

    dssp_array: np.ndarray | None = None
    for fragment in dssp_fragments:
        fragment_atoms = _atomgroup_from_residues(fragment)
        try:
            fragment_dssp = np.asarray(DSSP(fragment_atoms).run().results["dssp"])
        except Exception as exc:
            logger.warning(
                "Failed to run DSSP on protein fragment {}-{}: {}",
                _residue_label(fragment[0]),
                _residue_label(fragment[-1]),
                exc,
            )
            continue

        if fragment_dssp.size == 0:
            continue
        if fragment_dssp.ndim == 1:
            fragment_dssp = fragment_dssp.reshape(1, -1)
        if fragment_dssp.shape[1] != len(fragment):
            logger.warning(
                "Skipping DSSP result for protein fragment {}-{} because result "
                "length {} does not match residue count {}",
                _residue_label(fragment[0]),
                _residue_label(fragment[-1]),
                fragment_dssp.shape[1],
                len(fragment),
            )
            continue

        if dssp_array is None:
            dssp_array = np.full(
                (fragment_dssp.shape[0], residues.n_residues),
                "-",
                dtype=fragment_dssp.dtype,
            )
        elif fragment_dssp.shape[0] != dssp_array.shape[0]:
            logger.warning(
                "Skipping DSSP result for protein fragment {}-{} because frame "
                "count {} does not match previous DSSP frame count {}",
                _residue_label(fragment[0]),
                _residue_label(fragment[-1]),
                fragment_dssp.shape[0],
                dssp_array.shape[0],
            )
            continue

        columns = [residue_positions[int(residue.resindex)] for residue in fragment]
        dssp_array[:, columns] = fragment_dssp

    if dssp_array is None:
        return np.array([])
    return dssp_array


def _protein_segid_overrides(universe: mda.Universe) -> tuple[dict[int, str], int]:
    """
    Build per-atom segid overrides to canonicalize segids within each protein residue.

    Some input PDBs carry a segid on heavy atoms but leave hydrogens blank.
    MDAnalysis then parses those atoms as separate residues/segments on reload.
    A related case occurs when an entire terminal cap has a blank segid even
    though it is covalently attached to a protein residue with a segid. Compute
    residue-level canonical segids so aligned intermediates can be rewritten
    consistently before they are reloaded.
    """
    try:
        universe.atoms.segids
    except AttributeError:
        return {}, 0

    protein_atoms = universe.select_atoms(_PROTEIN_WITH_TERMINAL_CAPS)
    if protein_atoms.n_atoms == 0:
        return {}, 0

    residue_atom_indices: dict[tuple[str, int, str, str], list[int]] = {}
    for atom in protein_atoms:
        chain_id = str(getattr(atom, "chainID", "")).strip()
        insertion_code = str(getattr(atom, "icode", "")).strip()
        residue_key = (
            chain_id,
            int(atom.resid),
            insertion_code,
            str(atom.resname).strip(),
        )
        residue_atom_indices.setdefault(residue_key, []).append(int(atom.index))

    segid_overrides: dict[int, str] = {}
    normalized_residue_keys: set[tuple[str, int, str, str]] = set()
    residue_segids: dict[tuple[str, int, str, str], str] = {}
    ambiguous_residue_keys: set[tuple[str, int, str, str]] = set()
    for residue_key, atom_indices in residue_atom_indices.items():
        atom_group = universe.atoms[atom_indices]
        segids = [str(segid).strip() for segid in atom_group.segids]
        nonempty_segids = [segid for segid in segids if segid]
        unique_nonempty_segids = set(nonempty_segids)
        if len(unique_nonempty_segids) > 1:
            # Extended-PDB readers can collapse different insertion-code caps
            # onto the same fallback resid. Preserve their explicit segids
            # rather than choosing one segment for both logical residues.
            residue_segids[residue_key] = ""
            ambiguous_residue_keys.add(residue_key)
            continue
        canonical_segid = (
            Counter(nonempty_segids).most_common(1)[0][0]
            if nonempty_segids
            else ""
        )
        residue_segids[residue_key] = canonical_segid

        unique_segids = set(segids)
        if len(unique_segids) <= 1:
            continue

        for atom_index in atom_indices:
            segid_overrides[atom_index] = canonical_segid
        normalized_residue_keys.add(residue_key)

    termini = _pdb_termini(universe)
    # Some membrane/protein builders change or omit the segid in the middle of
    # an otherwise continuous peptide chain.  Grouping residues by both chainID
    # and segid would then create artificial termini at that transition.  TLeap
    # adds OXT/H1/H2/H3 atoms at those false termini, and the added atoms can
    # overlap the original peptide junction badly enough to make minimization
    # impossible. A peptide-like C–N distance supports continuity across
    # author numbering gaps, unless the source declares a chain terminus.
    ordered_residue_keys = list(residue_atom_indices)
    peptide_components: list[list[tuple[str, int, str, str]]] = []
    current_component: list[tuple[str, int, str, str]] = []
    for residue_key in ordered_residue_keys:
        if not current_component:
            current_component = [residue_key]
            continue

        prev_key = current_component[-1]
        prev_chain_id, _, _, prev_resname = prev_key
        chain_id, _, _, resname = residue_key
        peptide_connected = False
        if (
            prev_key not in ambiguous_residue_keys
            and residue_key not in ambiguous_residue_keys
            and chain_id == prev_chain_id
            and residue_atom_indices[prev_key][-1] not in termini
            and not {"OXT", "OT2"}.intersection(universe.atoms[residue_atom_indices[prev_key]].names)
            and prev_resname not in _PROTEIN_TERMINAL_CAP_RESNAME_SET
            and resname not in _PROTEIN_TERMINAL_CAP_RESNAME_SET
        ):
            prev_c = universe.atoms[residue_atom_indices[prev_key]].select_atoms(
                "name C"
            )
            curr_n = universe.atoms[residue_atom_indices[residue_key]].select_atoms(
                "name N"
            )
            if prev_c.n_atoms == 1 and curr_n.n_atoms == 1:
                peptide_distance = float(
                    np.linalg.norm(prev_c.positions[0] - curr_n.positions[0])
                )
                peptide_connected = (
                    peptide_distance <= _PROTEIN_PEPTIDE_BOND_DISTANCE_CUTOFF_A
                )

        if peptide_connected:
            current_component.append(residue_key)
        else:
            peptide_components.append(current_component)
            current_component = [residue_key]
    if current_component:
        peptide_components.append(current_component)

    for component in peptide_components:
        component_segids = [
            residue_segids[residue_key]
            for residue_key in component
            if residue_segids[residue_key]
        ]
        if not component_segids:
            continue
        canonical_segid = Counter(component_segids).most_common(1)[0][0]
        for residue_key in component:
            atom_indices = residue_atom_indices[residue_key]
            atom_segids = {
                str(segid).strip() for segid in universe.atoms[atom_indices].segids
            }
            if atom_segids != {canonical_segid}:
                for atom_index in atom_indices:
                    segid_overrides[atom_index] = canonical_segid
                normalized_residue_keys.add(residue_key)
            residue_segids[residue_key] = canonical_segid

    # Some membrane builders omit the segid from a whole terminal cap. Do not
    # group such a cap as a separate protein chain: inherit the segid from the
    # protein residue to which its peptide C-N bond is actually connected. The
    # distance check avoids assigning a blank cap merely because it is adjacent
    # in PDB/residue order (chain IDs are often reused across membrane fragments).
    for residue_key, atom_indices in residue_atom_indices.items():
        chain_id, _, _, resname = residue_key
        if (
            residue_key in ambiguous_residue_keys
            or resname not in _PROTEIN_CAP_LINK_ATOMS
            or residue_segids[residue_key]
        ):
            continue

        cap_atom_name, protein_atom_name = _PROTEIN_CAP_LINK_ATOMS[resname]
        cap_atoms = universe.atoms[atom_indices].select_atoms(f"name {cap_atom_name}")
        if cap_atoms.n_atoms == 0:
            continue

        closest: tuple[float, str] | None = None
        for candidate_key, candidate_indices in residue_atom_indices.items():
            candidate_chain_id, _, _, candidate_resname = candidate_key
            candidate_segid = residue_segids[candidate_key]
            if (
                candidate_chain_id != chain_id
                or candidate_resname in _PROTEIN_TERMINAL_CAP_RESNAME_SET
                or not candidate_segid
            ):
                continue

            protein_link_atoms = universe.atoms[candidate_indices].select_atoms(
                f"name {protein_atom_name}"
            )
            if protein_link_atoms.n_atoms == 0:
                continue

            distances = np.linalg.norm(
                cap_atoms.positions[:, np.newaxis, :]
                - protein_link_atoms.positions[np.newaxis, :, :],
                axis=2,
            )
            distance = float(np.min(distances))
            if closest is None or distance < closest[0]:
                closest = (distance, candidate_segid)

        if closest is None or closest[0] > _PROTEIN_CAP_BOND_DISTANCE_CUTOFF_A:
            continue

        for atom_index in atom_indices:
            segid_overrides[atom_index] = closest[1]
        residue_segids[residue_key] = closest[1]
        normalized_residue_keys.add(residue_key)

    return segid_overrides, len(normalized_residue_keys)


def _write_pdb_with_normalized_protein_segids(
    universe: mda.Universe,
    output_path: Path,
) -> int:
    """
    Write a PDB while normalizing incomplete or inconsistent protein segids.
    """
    segid_overrides, normalized_count = _protein_segid_overrides(universe)
    termini = _pdb_termini(universe)
    universe.atoms.write(output_path.as_posix())
    if not segid_overrides and not termini:
        return normalized_count

    rewritten_lines: list[str] = []
    atom_counter = 0
    for line in output_path.read_text().splitlines(True):
        if line[:6].strip() == "TER" and atom_counter - 1 in termini:
            continue
        if line.startswith(("ATOM", "HETATM")):
            atom = universe.atoms[atom_counter]
            atom_counter += 1
            canonical_segid = segid_overrides.get(int(atom.index))
            if canonical_segid is not None:
                stripped = line.rstrip("\n")
                if len(stripped) < 76:
                    stripped = stripped.ljust(76)
                line = f"{stripped[:72]}{canonical_segid:<4}{stripped[76:]}\n"
        rewritten_lines.append(line)
        if line.startswith(("ATOM", "HETATM")) and atom_counter - 1 in termini:
            rewritten_lines.append("TER\n")

    output_path.write_text("".join(rewritten_lines))
    return normalized_count


def _select_fragment_atoms(
    universe: mda.Universe,
    residues: list[Any],
    *,
    chain_id: str,
    segid: str,
):
    atom_indices = [
        int(atom.index)
        for residue in residues
        for atom in residue.atoms
    ]
    if atom_indices:
        selection = universe.atoms[atom_indices]
        if selection.n_residues == len(residues):
            return selection

    resid_seq = " ".join(str(int(residue.resid)) for residue in residues)
    selectors: list[str] = []
    if chain_id:
        selectors.append(
            f"{_PROTEIN_WITH_TERMINAL_CAPS} and chainID {chain_id} and resid {resid_seq}"
        )
    if segid:
        selectors.append(
            f"{_PROTEIN_WITH_TERMINAL_CAPS} and segid {segid} and resid {resid_seq}"
        )
    selectors.append(f"{_PROTEIN_WITH_TERMINAL_CAPS} and resid {resid_seq}")

    for selector in selectors:
        selection = universe.select_atoms(selector)
        if selection.n_residues == len(residues):
            return selection

    raise ValueError(
        "Could not match a protein fragment back to the aligned protein using "
        f"segid={segid!r}, chainID={chain_id!r}, residues={[int(r.resid) for r in residues]}."
    )


def _ensure_pdb(lig_path: Path, out_dir: Path) -> Path:
    """
    Ensure a PDB exists for ligand file; if not PDB, convert via RDKit.
    Returns the path to a PDB file.
    """
    if lig_path.suffix.lower() == ".pdb":
        return lig_path

    try:
        from rdkit import Chem
    except Exception as e:
        raise RuntimeError(
            f"Ligand {lig_path} is not PDB; RDKit is required to convert SDF/MOL2 → PDB."
        ) from e

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdb = out_dir / f"{lig_path.stem}.pdb"

    if lig_path.suffix.lower() == ".sdf":
        suppl = Chem.SDMolSupplier(str(lig_path), removeHs=False)
        mols = [m for m in suppl if m is not None]
        if not mols:
            raise ValueError(f"RDKit could not read any molecule from {lig_path}")
        Chem.MolToPDBFile(mols[0], str(out_pdb))
    elif lig_path.suffix.lower() == ".mol2":
        mol = Chem.MolFromMol2File(str(lig_path), removeHs=False, sanitize=False)
        if mol is None:
            raise ValueError(f"RDKit could not read {lig_path}")
        Chem.MolToPDBFile(mol, str(out_pdb))
    elif lig_path.suffix.lower() == "pdb":
        _copy(lig_path, out_pdb)
    else:
        raise ValueError(f"Unsupported ligand format: {lig_path.suffix} for {lig_path}")
    return out_pdb


class _SystemPrepRunner:
    def __init__(self, system: SimSystem, yaml_dir: Path) -> None:
        self.system = system
        self.yaml_dir = yaml_dir

        self.output_dir = system.root
        self.ligands_folder = self.output_dir / "all-ligands"
        self.ligandff_folder = self.output_dir / "artifacts" / "ligands"
        self.ligandff_folder.mkdir(parents=True, exist_ok=True)

        # state
        self._system_name: str = ""
        self._protein_input: str = ""
        self._system_topology: str | None = None
        self._system_coordinate: str | None = None

        self.receptor_segment: str | None = None
        self.protein_align: str = "name CA and resid 60 to 250"
        self.receptor_ff: str = "protein.ff14SB"
        self.retain_lig_prot: bool = True
        self.native_receptor_preparation = False
        self.native_membrane_receptor = None
        self.packing_transform: tuple[np.ndarray, np.ndarray] | None = None
        self.ligand_ph: float = 7.4
        self.lipid_mol: List[str] = []
        self.membrane_simulation: bool = False
        self.lipid_contacts: dict | None = None
        self.lipid_ff: str = "lipid21"
        self.overwrite: bool = False
        self.verbose: bool = False

        self.ligand_dict: Dict[str, str] = {}
        self.ligand_order: List[str] = []
        self.unique_mol_names: List[str] = []
        self.system_dimensions = np.zeros(3)

        # alignment intermediates
        self._protein_aligned_pdb: str | None = None
        self._system_aligned_pdb: str | None = None
        self.alignment_rotation: np.ndarray | None = None
        self.alignment_translation: np.ndarray | None = None
        self.box_rotation_matrix: np.ndarray = np.eye(3)

        # anchors
        self.anchor_atoms: List[str] = []
        self.ligand_anchor_atom: str | None = None
        self.l1_x = self.l1_y = self.l1_z = None
        self.l1_range = None
        self.p1 = self.p2 = self.p3 = None

    @property
    def system_name(self) -> str:
        return self._system_name

    def _resolve_input_path(self, p: str) -> str:
        ap = _as_abs(p, self.yaml_dir)
        if ap is None:
            raise ValueError("unexpected None path")
        return str(ap)

    @contextlib.contextmanager
    def _change_dir(self, path: Path):
        cwd = Path.cwd()
        try:
            os.chdir(path)
            yield
        finally:
            os.chdir(cwd)

    def _prepare_membrane(self):
        """
        Convert input lipid names to lipid21 set (PC/PA/OL for POPC) via lookup CSV.
        """
        logger.debug("Input: membrane system")

        # read charmmlipid2amber file
        charmm_csv_path = resources.files("batter") / "data/charmmlipid2amber.csv"
        charmm_amber_lipid_df = pd.read_csv(charmm_csv_path, header=1, sep=",")

        lipid_mol = list(self.lipid_mol)
        logger.debug(f"Converting lipid input: {lipid_mol}")
        amber_lipid_mol = charmm_amber_lipid_df.query("residue in @lipid_mol")[
            "replace"
        ]
        amber_lipid_mol = (
            amber_lipid_mol.apply(lambda x: x.split()[1]).unique().tolist()
        )

        # extend instead of replacing so that we can have both
        lipid_mol.extend(amber_lipid_mol)
        self.lipid_mol = lipid_mol
        logger.debug(f"New lipid_mol list: {self.lipid_mol}")

    def _run_input_protein_dssp(self) -> Dict[str, Any]:
        """
        Run DSSP on the input protein structure and persist the assignments.
        """
        dssp_npy = self.ligands_folder / "protein_input_dssp.npy"
        dssp_json = self.ligands_folder / "protein_input_dssp.json"
        try:
            u_prot = _load_structure(self._protein_input)
            _, normalized_residue_count = _protein_segid_overrides(u_prot)
            if normalized_residue_count:
                # PDBs produced by some membrane builders assign a segid only to
                # heavy atoms. MDAnalysis then represents each physical residue as
                # separate heavy-atom and hydrogen-only residues, which breaks the
                # chain fragments passed to DSSP. Reuse the same normalization used
                # for aligned structures and reload the corrected topology first.
                with tempfile.TemporaryDirectory(prefix="batter-dssp-") as tmpdir:
                    normalized_path = Path(tmpdir) / "protein.pdb"
                    _write_pdb_with_normalized_protein_segids(
                        u_prot, normalized_path
                    )
                    normalized_protein = mda.Universe(normalized_path)
                    protein_atoms = normalized_protein.select_atoms(
                        AMINO_ACID_SELECTION
                    )
                    dssp_array = _run_dssp_by_chain_fragments(protein_atoms)
                logger.debug(
                    "Detected incomplete or inconsistent protein segid assignments; normalized "
                    f"segids for {normalized_residue_count} residue(s) before DSSP."
                )
            else:
                protein_atoms = u_prot.select_atoms(AMINO_ACID_SELECTION)
                dssp_array = _run_dssp_by_chain_fragments(protein_atoms)
        except Exception as exc:
            logger.warning(
                f"Failed to run DSSP on protein input {self._protein_input}: {exc}. No secondary-structure conditioned restraints. "
                "If you want to debug, please run `DSSP` in MDAnalysis on the input protein file."
            )
            dssp_array = np.array([])

        np.save(dssp_npy, dssp_array)
        dssp_json.write_text(json.dumps(dssp_array.tolist()))
        return {
            "npy": str(dssp_npy),
            "json": str(dssp_json),
            "shape": list(dssp_array.shape),
            "results": dssp_array.tolist(),
        }

    def _get_alignment(self):
        """
        Prepare for the alignment of the protein and ligand to the system.
        """
        logger.debug("Getting the alignment of the protein and ligand to the system")

        u_prot = _load_structure(self._protein_input)

        u_sys = _load_structure(self._system_input_pdb)

        if self.packing_transform is None:
            rotation, translation = _fit_receptor_frame(u_prot, u_sys, self.protein_align)
        else:
            rotation, translation = self.packing_transform
        u_prot.atoms.positions = _apply_rotation(u_prot.atoms.positions, rotation) + translation

        # Center the entire complex in the fitted protein frame, including solvent.
        center = u_prot.select_atoms("protein and name CA C N O").center_of_geometry()
        u_prot.atoms.positions -= center
        u_sys.atoms.positions -= center

        self.box_rotation_matrix = np.eye(3)
        if self._system_topology is None and not self._system_coordinate and not self.membrane_simulation:
            protein_atoms = u_prot.select_atoms("protein and not resname NMA ACE")
            if protein_atoms.n_atoms >= 2:
                rotation_matrix, score_before, score_after = _find_min_xy_box_rotation(
                    protein_atoms.positions
                )
                if _score_lt(score_after, score_before):
                    u_prot.atoms.positions = _apply_rotation(
                        u_prot.atoms.positions, rotation_matrix
                    )
                    u_sys.atoms.positions = _apply_rotation(
                        u_sys.atoms.positions, rotation_matrix
                    )
                    self.box_rotation_matrix = rotation_matrix
                    logger.info(
                        "Optimized protein orientation for smaller XY box area without system_input: "
                        f"{score_before[0]:.2f} -> {score_after[0]:.2f} A^2 "
                        f"(z span {score_before[1]:.2f} -> {score_after[1]:.2f} A)."
                    )

        # Reuse this exact affine transform for ligand coordinates. Refitting
        # the C-alphas loses rotations about a collinear alignment selection.
        self.alignment_rotation = self.box_rotation_matrix @ rotation
        self.alignment_translation = _apply_rotation(translation - center, self.box_rotation_matrix)

        protein_aligned_path = self.ligands_folder / "protein_aligned.pdb"
        system_aligned_path = self.ligands_folder / "system_aligned.pdb"
        normalized_prot_residues = _write_pdb_with_normalized_protein_segids(
            u_prot, protein_aligned_path
        )
        normalized_sys_residues = _write_pdb_with_normalized_protein_segids(
            u_sys, system_aligned_path
        )
        if normalized_prot_residues or normalized_sys_residues:
            logger.debug(
                "Detected incomplete or inconsistent protein segid assignments; normalized segids "
                f"for {normalized_prot_residues} residue(s) in the aligned protein and "
                f"{normalized_sys_residues} residue(s) in the aligned system before grouping."
            )

        self._protein_aligned_pdb = str(protein_aligned_path)
        self._system_aligned_pdb = str(system_aligned_path)

    def _process_system(self):
        """
        Generate the protein, reference, and lipid (if applicable) files.
        We will align the protein_input to the system_topology because
        the system_topology is generated by dabble and may be shifted;
        we want to align the protein to the system so the membrane is
        properly positioned.
        """
        logger.debug("Processing the system")

        if not self._protein_aligned_pdb or not self._system_aligned_pdb:
            raise RuntimeError("Alignment not computed. Call _get_alignment() first.")

        u_prot = mda.Universe(self._protein_aligned_pdb)
        u_sys = _load_structure(self._system_aligned_pdb)
        try:
            u_sys.atoms.chainIDs
        except AttributeError:
            u_sys.add_TopologyAttr("chainIDs")
        try:
            u_prot.atoms.chainIDs
        except AttributeError:
            u_prot.add_TopologyAttr("chainIDs")

        memb_seg = u_sys.add_Segment(segid="MEMB")
        water_seg = u_sys.add_Segment(segid="WATR")

        protein_fragment_groups: list[tuple[Any, str]] = []
        fragment_chain_index = 0
        protein_source_groups = _group_residues_by_source_identity(
            u_prot.select_atoms(_PROTEIN_WITH_TERMINAL_CAPS).residues
        )

        for source_group in protein_source_groups:
            chain_id = (
                str(source_group[0].atoms.chainIDs[0]).strip() if len(source_group[0].atoms) else ""
            )
            segid = str(source_group[0].segid).strip()
            residue_groups, split_warnings = _split_residues_on_breaks(
                source_group,
                segid=segid,
                chain_id=chain_id,
            )
            for warning_message in split_warnings:
                logger.warning(warning_message)

            for residues in residue_groups:
                new_chain_id = _chain_id_from_index(fragment_chain_index)
                fragment_chain_index += 1

                prot_selection = _select_fragment_atoms(
                    u_prot,
                    residues,
                    chain_id=chain_id,
                    segid=segid,
                )

                prot_selection.atoms.chainIDs = new_chain_id
                protein_fragment_groups.append((prot_selection, new_chain_id))

        comp_2_combined = []

        if self.receptor_segment:
            protein_anchor = u_prot.select_atoms(
                f"segid {self.receptor_segment} and {_PROTEIN_WITH_TERMINAL_CAPS}"
            )
            other_protein = u_prot.select_atoms(
                f"not segid {self.receptor_segment} and {_PROTEIN_WITH_TERMINAL_CAPS}"
            )
            comp_2_combined.append(protein_anchor)
            comp_2_combined.append(other_protein)
        else:
            comp_2_combined.append(u_prot.select_atoms(_PROTEIN_WITH_TERMINAL_CAPS))

        for prot_selection, new_chain_id in protein_fragment_groups:
            prot_selection.residues.segments = u_prot.add_Segment(segid=new_chain_id)

        if self.membrane_simulation:
            membrane_ag = u_sys.select_atoms(f'resname {" ".join(self.lipid_mol)}')
            if len(membrane_ag) == 0:
                logger.warning(
                    f"No membrane atoms found with resname {self.lipid_mol}. Available resnames are {list(np.unique(u_sys.atoms.resnames))}. "
                    "Please check the lipid_mol parameter.",
                )
            else:
                self.lipid_contacts = _membrane_lipid_contacts(membrane_ag)
                with open(f"{build_files_orig}/memb_opls2charmm.json", "r") as f:
                    MEMB_OPLS_2_CHARMM_DICT = json.load(f)
                if np.any(membrane_ag.names == "O1"):
                    if np.any(membrane_ag.residues.resnames != "POPC"):
                        raise ValueError(
                            f"Found OPLS lipid name {membrane_ag.residues.resnames}, only 'POPC' is supported."
                        )
                    # convert the lipid names to CHARMM names
                    membrane_ag.names = [
                        MEMB_OPLS_2_CHARMM_DICT.get(name, name)
                        for name in membrane_ag.names
                    ]
                    logger.info("Converting OPLS lipid names to CHARMM names.")
                membrane_ag.chainIDs = "M"
                membrane_ag.residues.segments = memb_seg
                logger.debug(f"Number of lipid molecules: {membrane_ag.n_residues}")
                comp_2_combined.append(membrane_ag)
        else:
            membrane_ag = u_sys.atoms[[]]  # empty selection

        # gather water (and ions) around protein/membrane
        water_ag = u_sys.select_atoms(
            "byres (((resname SPC and name O) or water) and around 15 (protein or group memb))",
            memb=membrane_ag,
        )
        logger.debug(f"Number of water molecules: {water_ag.n_residues}")
        ion_ag = u_sys.select_atoms(
            "byres (resname SOD POT CLA NA CL and around 5 (protein))"
        )
        logger.debug(f"Number of ion molecules: {ion_ag.n_residues}")
        if self.native_receptor_preparation or self.native_membrane_receptor is not None:
            # The receptor coordinates, including retained structural solvent,
            # received the same rigid alignment as the receptor heavy atoms.
            receptor_water = u_prot.select_atoms("water or resname SPC SOL")
            ion_names = "SOD NA Na+ CLA CL Cl- POT K K+"
            receptor_ions = u_prot.select_atoms(f"resname {ion_names}")
            known = (u_prot.select_atoms(_PROTEIN_WITH_TERMINAL_CAPS) | receptor_water | receptor_ions)
            if self.lipid_mol:
                known |= u_prot.select_atoms(f"resname {' '.join(self.lipid_mol)}")
            unknown = u_prot.atoms - known
            if len(unknown):
                sites = [f"{r.resname} {r.atoms.chainIDs[0]}:{r.resid}{r.icode}" for r in unknown.residues]
                raise ValueError(
                    "Native receptor includes retained components without a supported BATTER "
                    f"Amber topology path: {', '.join(sites)}. Supply a supported receptor or "
                    "explicitly choose remove_resnames for components to omit."
                )
            # Replace an overlapping bath residue with the exact receptor copy.
            # 2 Å is below a water–water oxygen separation in normal liquid water.
            if len(receptor_water) or len(receptor_ions):
                donors = receptor_water.select_atoms("name O OW OH2") | receptor_ions
                if len(donors) != len(receptor_water.residues) + len(receptor_ions.residues):
                    raise ValueError("A structural water or monatomic ion has ambiguous identity.")
                for result in (water_ag, ion_ag):
                    centres = result.select_atoms("name O OW OH2") if result is water_ag else result
                    if len(centres):
                        from MDAnalysis.lib.distances import capped_distance
                        pairs = capped_distance(centres.positions, donors.positions, max_cutoff=2.,
                                                box=u_sys.dimensions, return_distances=False)
                        overlap = np.unique(centres.resindices[pairs[:, 0]])
                        retained = result[~np.isin(result.resindices, overlap)]
                        if result is water_ag:
                            water_ag = retained
                        else:
                            ion_ag = retained
                structural = mda.Merge(receptor_water | receptor_ions)
                _normalize_input_ions(structural.atoms)
                structural.atoms.chainIDs = "W"
                comp_2_combined.append(structural.atoms)
        _normalize_input_ions(ion_ag)

        water_ag = water_ag + ion_ag
        water_ag.chainIDs = "W"
        water_ag.residues.segments = water_seg
        if len(water_ag) == 0:
            logger.warning(
                f"No water molecules found in the system. Available resnames are {np.unique(u_sys.atoms.resnames)}. "
                "Please check the system_topology and system_coordinate files.",
            )
        else:
            comp_2_combined.append(water_ag)

        u_merged = mda.Merge(*comp_2_combined)

        water = u_merged.select_atoms("water or resname SPC")
        if len(water) != 0:
            logger.debug(
                f"Number of water molecules in merged system: {water.n_residues}"
            )
            logger.debug(f"Water atom names: {water.residues[0].atoms.names}")

        # Normalize water O names for tleap
        water.select_atoms("name OW").names = "O"
        water.select_atoms("name OH2").names = "O"

        box_dim = np.zeros(6)
        if len(self.system_dimensions) == 3:
            box_dim[:3] = self.system_dimensions
            box_dim[3:] = 90.0
        elif len(self.system_dimensions) == 6:
            box_dim = self.system_dimensions
        else:
            raise ValueError(f"Invalid system_dimensions: {self.system_dimensions}")
        u_merged.dimensions = box_dim

        charmm_2_std_resname_map = {
            "HIS": "HIE",   # generic HIS → HIE
            "HSD": "HID",   # δ-protonated
            "HSE": "HIE",   # ε-protonated
            "HIP": "HIP",   # doubly protonated
        }
        def infer_histidine_resname(res) -> str:
            """
            Infer HID/HIE/HIP from explicit hydrogens, if present.
            Falls back to HIE when ambiguous or hydrogens absent.
            """
            # Atom names are the most informative for histidine protonation
            atom_names = {a.name.upper() for a in res.atoms}

            # Common naming across force fields: HD1 on ND1, HE2 on NE2
            has_hd1 = "HD1" in atom_names
            has_he2 = "HE2" in atom_names

            if has_hd1 and has_he2:
                logger.warning(f"Found both HD1 and HE2 in residue {res.resname} {res.resid}; setting to HIP")
                return "HIP"
            if has_hd1:
                return "HID"
            if has_he2:
                return "HIE"

            # If hydrogens exist but aren't named HD1/HE2, we can't reliably infer
            # (or hydrogens are absent entirely). Default to HIE.
            return "HIE"

        # replace CHARMM specific resname
        for res in u_merged.residues:
            # if the protein contains hydrogen and use a generic HIS name, get the correct resname based on protonation
            if res.resname == "HIS":
                new_name = infer_histidine_resname(res)
            else:
                new_name = charmm_2_std_resname_map.get(res.resname, res.resname)
            res.resname = new_name

        charmm_2_std_resname_map = {
            ("ILE", "CD"): "CD1",
        }
        # replace CHARMM specific atom name
        for atom in u_merged.atoms:
            new_name = charmm_2_std_resname_map.get((atom.resname, atom.name), atom.name)
            atom.name = new_name

        docked_path = docked_system_pdb_path(self.output_dir)
        docked_path.parent.mkdir(parents=True, exist_ok=True)
        u_merged.atoms.write(docked_path)
        protein_ref = u_prot.select_atoms(_PROTEIN_WITH_TERMINAL_CAPS)
        protein_ref.write(f"{self.ligands_folder}/reference.pdb")

    def _align_2_system(self, mobile_atoms):
        """
        Apply the stored rigid-body transform to bring a ligand into system frame.
        """
        if self.alignment_rotation is None or self.alignment_translation is None:
            raise RuntimeError("Alignment not computed. Call _get_alignment() first.")
        mobile_atoms.positions = (
            _apply_rotation(mobile_atoms.positions, self.alignment_rotation)
            + self.alignment_translation
        )

    def _prepare_all_ligands(self):
        """
        Prepare ligand ligands for the system from input ligand files (PDB/SDF/MOL2).
        """
        logger.debug("prepare ligands")
        new_ligand_dict: Dict[str, str] = {}
        # name order is deterministic
        for i, (name, ligand_path) in enumerate(sorted(self.ligand_dict.items())):
            name_up = name.upper()
            ligand_file = _ensure_pdb(Path(ligand_path), self.ligandff_folder)

            u = mda.Universe(str(ligand_file))
            try:
                u.atoms.chainIDs
            except AttributeError:
                u.add_TopologyAttr("chainIDs")
            lig_seg = u.add_Segment(segid="LIG")
            u.atoms.chainIDs = "L"
            u.atoms.residues.segments = lig_seg
            u.atoms.residues.resnames = "lig"

            logger.debug(f"Processing ligand {i}: {ligand_path}")
            self._align_2_system(u.atoms)
            out_ligand = ligand_pdb_path(self.output_dir, name)
            out_ligand.parent.mkdir(parents=True, exist_ok=True)
            u.atoms.write(out_ligand)

            new_ligand_dict[name] = str(out_ligand)
        self.ligand_dict = new_ligand_dict

    # -----------------------
    # Orchestrated entry
    # -----------------------
    def run(
        self,
        *,
        system_name: str,
        protein_input: str,
        ligand_paths: Dict[str, str],
        anchor_atoms: List[str],
        system_topology: str | None = None,
        ligand_anchor_atom: str | None = None,
        receptor_segment: str | None = None,
        system_coordinate: str | None = None,
        protein_align: str = "name CA and resid 60 to 250",
        receptor_ff: str = "protein.ff14SB",
        retain_lig_prot: bool = True,
        ligand_ph: float = 7.4,
        receptor_prep: dict | None = None,
        membrane_build: dict | None = None,
        lipid_mol: List[str] = [],
        lipid_ff: str = "lipid21",
        unbound_threshold: float | None = None,
        min_adis: float = 3.0,
        max_adis: float = 7.0,
        overwrite: bool = False,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        self._system_name = system_name
        self._protein_input = self._resolve_input_path(protein_input)
        self._system_topology = self._resolve_input_path(system_topology) if system_topology else None
        self._system_coordinate = (
            self._resolve_input_path(system_coordinate)
            if system_coordinate
            else None
        )

        self.ligand_dict = {
            k: self._resolve_input_path(v) for k, v in ligand_paths.items()
        }
        self.ligand_order = list(ligand_paths.keys())
        # prefer the provided keys for naming
        self.unique_mol_names = [k.upper() for k in ligand_paths.keys()]

        self.receptor_segment = receptor_segment
        self.protein_align = protein_align
        self.receptor_ff = receptor_ff
        self.retain_lig_prot = retain_lig_prot
        self.ligand_ph = ligand_ph
        self.overwrite = overwrite

        self.lipid_mol = lipid_mol or []
        self.membrane_simulation = bool(self.lipid_mol)
        self.lipid_ff = lipid_ff

        # sanity checks
        if not Path(self._protein_input).exists():
            raise FileNotFoundError(f"Protein input file not found: {protein_input}")
        for p in self.ligand_dict.values():
            if not Path(p).exists():
                raise FileNotFoundError(f"Ligand file not found: {p}")
        if self._system_coordinate and not Path(self._system_coordinate).exists():
            raise FileNotFoundError(
                f"System coordinate file not found: {system_coordinate}"
            )

        # Directories
        self.ligands_folder.mkdir(parents=True, exist_ok=True)
        prep_files = {}
        if receptor_prep is not None:
            from batter.config.receptor import ReceptorPrepConfig
            from batter.systemprep.receptor import prepare_receptor

            directory = self.ligands_folder / "receptor-preparation"
            self._protein_input = str(prepare_receptor(
                Path(self._protein_input), directory, ReceptorPrepConfig.model_validate(receptor_prep)
            ))
            self.native_receptor_preparation = True
            for filename in ("receptor.pdb", "preparation.json", "atom_map.json"):
                prep_files[filename] = manifest_artifact_path(self.output_dir, directory / filename)
        if membrane_build is not None:
            from batter.config.membrane import MembraneBuildConfig
            from batter.systemprep.membrane import build_membrane

            if not self.native_receptor_preparation:
                from batter.systemprep.receptor import inspect_membrane_receptor
                self.native_membrane_receptor = inspect_membrane_receptor(Path(self._protein_input))
                accepted_source = self.ligands_folder / "membrane-build/receptor-input.pdb"
                accepted_source.parent.mkdir(parents=True, exist_ok=True)
                if accepted_source.resolve() != Path(self._protein_input).resolve():
                    shutil.copyfile(self._protein_input, accepted_source)
                self._protein_input = str(accepted_source)
                self.native_membrane_receptor["source"] = manifest_artifact_path(
                    self.output_dir, accepted_source
                )
            config = MembraneBuildConfig.model_validate(membrane_build)
            directory = self.ligands_folder / "membrane-build"
            poses = [
                _ensure_pdb(Path(path), directory / "poses" / str(index))
                for index, path in enumerate(self.ligand_dict.values())
                if not is_apo_ligand_path(path)
            ]
            self._system_topology = str(build_membrane(
                Path(self._protein_input), directory, config, ligand_pdbs=poses
            ))
            report = json.loads((directory / "membrane.json").read_text())
            self.packing_transform = (
                np.asarray(report["rotation_row_vectors"], dtype=float).T,
                np.asarray(report["translation_angstrom"], dtype=float),
            )
            self.lipid_mol = config.lipid_names
            self.membrane_simulation = True
            for filename in ("membrane.pdb", "membrane.json"):
                prep_files[filename] = manifest_artifact_path(self.output_dir, directory / filename)
        dssp_result = self._run_input_protein_dssp()

        # Box dimensions
        if self.membrane_simulation or self._system_topology or self._system_coordinate:
            u_sys = _load_structure(self._system_topology or self._protein_input)
            if self._system_coordinate:
                _load_restart_coordinates(u_sys, self._system_coordinate)
            if u_sys.dimensions is not None:
                self.system_dimensions = u_sys.dimensions.copy()
            elif self.membrane_simulation:
                raise ValueError("No box dimensions found in system inputs for a membrane system.")
            else:
                protein = u_sys.select_atoms("protein")
                self.system_dimensions = np.ptp(protein.positions, axis=0) + 20.0
                logger.warning(
                    "No box dimensions in system inputs. Using 10 Å padding around protein: {}",
                    self.system_dimensions,
                )
            u_sys.atoms.write(f"{self.ligands_folder}/system_input.pdb")
            self._system_input_pdb = f"{self.ligands_folder}/system_input.pdb"
        else:
            self._system_input_pdb = self._protein_input
        # membrane remapping (if any)
        if self.membrane_simulation:
            self._prepare_membrane()

        # Align protein to system, save aligned files, compute translation
        self._get_alignment()

        # Build reference & docked PDBs
        self._process_system()

        # Make <ligand>.pdb for each ligand by translation-only
        self._prepare_all_ligands()

        # Anchors from a real ligand + protein when available, otherwise apo protein geometry.
        u_prot = mda.Universe(f"{self.output_dir}/all-ligands/reference.pdb")
        anchor_ligand_name, anchor_ligand_is_apo = _select_anchor_reference_ligand(
            self.ligand_order,
            ligand_paths,
        )
        if (
            self.ligand_order
            and anchor_ligand_name != self.ligand_order[0]
            and not anchor_ligand_is_apo
        ):
            logger.info(
                "[system_prep] Using real ligand '{}' for anchor reference instead of apo dummy '{}'.",
                anchor_ligand_name,
                self.ligand_order[0],
            )
        anchor_ligand_path = self.ligand_dict[anchor_ligand_name]
        u_lig = mda.Universe(anchor_ligand_path)
        lig_sdf = _ligand_sdf_reference(
            ligand_paths[anchor_ligand_name],
            is_apo=anchor_ligand_is_apo,
        )
        resolved_anchor_atoms = list(anchor_atoms or [])
        resolved_anchor_atoms = resolve_receptor_anchor_atoms(
            u_prot,
            u_lig,
            lig_sdf,
            resolved_anchor_atoms,
            protein_dssp=dssp_result.get("results"),
            apo_ligand=anchor_ligand_is_apo,
        )

        l1_x, l1_y, l1_z, p1, p2, p3, l1_range = find_anchor_atoms(
            u_prot,
            u_lig,
            lig_sdf,
            resolved_anchor_atoms,
            ligand_anchor_atom,
            unbound_threshold=unbound_threshold,
            protein_dssp=dssp_result.get("results"),
            apo_ligand=anchor_ligand_is_apo,
            apo_ligand_distance=(float(min_adis) + float(max_adis)) / 2.0,
            ligand_name=anchor_ligand_name,
        )
        self.anchor_atoms = resolved_anchor_atoms
        self.ligand_anchor_atom = ligand_anchor_atom
        self.l1_x, self.l1_y, self.l1_z = l1_x, l1_y, l1_z
        self.p1, self.p2, self.p3 = p1, p2, p3
        self.l1_range = l1_range

        # manifest for downstream steps
        manifest = {
            "layout_version": 2,
            "preparation": prep_files,
            **({"native_membrane_receptor": self.native_membrane_receptor} if self.native_membrane_receptor is not None else {}),
            "system_name": self._system_name,
            "reference": str(self.ligands_folder / "reference.pdb"),
            "docked": manifest_artifact_path(
                self.output_dir, docked_system_pdb_path(self.output_dir)
            ),
            "ligands": {
                name: manifest_artifact_path(self.output_dir, path)
                for name, path in self.ligand_dict.items()
            },
            "dssp": dssp_result,
            "anchors": {"p1": self.p1, "p2": self.p2, "p3": self.p3},
            "anchor_atom_selections": list(self.anchor_atoms),
            "l1": {
                "x": self.l1_x,
                "y": self.l1_y,
                "z": self.l1_z,
                "range": self.l1_range,
            },
            "membrane": (
                {"lipid_mol": self.lipid_mol, "lipid_ff": self.lipid_ff,
                 "lipid_contacts": self.lipid_contacts}
                if self.membrane_simulation
                else None
            ),
        }
        (self.ligands_folder / "manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )
        logger.debug("System loaded and prepared.")
        return manifest


def system_prep(step: Step, system: SimSystem, params: Dict[str, Any]) -> ExecResult:
    """Prepare a system by aligning components and generating reference structures.

    Parameters
    ----------
    step : Step
        Pipeline metadata (unused).
    system : SimSystem
        Simulation system descriptor.
    params : dict
        Handler payload validated into :class:`StepPayload`.

    Returns
    -------
    ExecResult
        Paths to generated reference structures and a metadata dictionary with
        anchor and membrane information.
    """
    logger.info(f"[system_prep] Preparing system in {system.root}")
    payload = StepPayload.model_validate(params)
    sys_params = payload.sys_params or SystemParams()
    yaml_dir = Path(sys_params["yaml_dir"]).resolve()
    threshold_val = sys_params.get(
        "unbound_threshold",
        getattr(payload.sim, "unbound_threshold", 8.0),
    )
    unbound_threshold = (
        float(threshold_val) if threshold_val is not None else None
    )
    ligand_paths = dict(sys_params["ligand_paths"])
    apo_only = bool(ligand_paths) and all(
        is_apo_ligand_path(path) for path in ligand_paths.values()
    )
    if apo_only:
        logger.info("[system_prep] Apo dummy ligand detected; skipping unbound check.")
        unbound_threshold = None

    runner = _SystemPrepRunner(system, yaml_dir)
    manifest = runner.run(
        system_name=sys_params["system_name"],
        protein_input=sys_params["protein_input"],
        system_topology=sys_params.get("system_input", None),
        receptor_prep=sys_params.get("receptor_prep"),
        membrane_build=sys_params.get("membrane_build"),
        ligand_paths=ligand_paths,
        anchor_atoms=list(sys_params.get("anchor_atoms", [])),
        ligand_anchor_atom=sys_params.get("ligand_anchor_atom"),
        receptor_segment=sys_params.get("receptor_segment"),
        system_coordinate=sys_params.get("system_coordinate"),
        protein_align=sys_params.get("protein_align", "name CA and resid 60 to 250"),
        receptor_ff=sys_params.get("receptor_ff", "protein.ff14SB"),
        retain_lig_prot=bool(sys_params.get("retain_lig_prot", True)),
        ligand_ph=float(sys_params.get("ligand_ph", 7.4)),
        lipid_mol=list(sys_params.get("lipid_mol", [])),
        lipid_ff=sys_params.get("lipid_ff", "lipid21"),
        unbound_threshold=unbound_threshold,
        min_adis=float(sys_params.get("min_adis", 3.0)),
        max_adis=float(sys_params.get("max_adis", 7.0)),
        overwrite=bool(sys_params.get("overwrite", False)),
        verbose=bool(sys_params.get("verbose", False)),
    )

    outputs = [
        system.root / "all-ligands" / "reference.pdb",
        docked_system_pdb_path(system.root),
    ]
    updates = {
        "p1": manifest["anchors"]["p1"],
        "p2": manifest["anchors"]["p2"],
        "p3": manifest["anchors"]["p3"],
        "l1_x": manifest["l1"]["x"],
        "l1_y": manifest["l1"]["y"],
        "l1_z": manifest["l1"]["z"],
        "l1_range": manifest["l1"]["range"],
        "lipid_mol": manifest["membrane"]["lipid_mol"] if manifest["membrane"] else [],
    }
    (manifest_dir := (system.root / "artifacts" / "config")).mkdir(
        parents=True, exist_ok=True
    )
    overrides_path = system.root / "artifacts" / "config" / "sim_overrides.json"
    overrides_path.write_text(json.dumps(updates, indent=2))

    marker_rel = overrides_path.relative_to(system.root).as_posix()
    prepared = [f"all-ligands/{item}" for item in manifest.get("preparation", {}).values()]
    outputs.extend(system.root / item for item in prepared)
    markers = [marker_rel, *prepared]
    register_phase_state(
        system.root,
        "system_prep",
        required=[markers],
        success=[markers],
    )

    logger.info(f"[system_prep] System preparation complete.")
    info = {"system_prep_ok": True, **manifest, "sim_updates": updates}
    return ExecResult(outputs, info)
