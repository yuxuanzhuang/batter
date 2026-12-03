from __future__ import annotations

from pathlib import Path
import json
import pickle
import os
from typing import Any, Iterable, List, Mapping, Tuple, Optional, Set, Sequence
import shutil
import shlex
import sys
import re
import random

from batter.utils.builder_utils import get_buffer_z
from loguru import logger

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align

from batter._internal.parmed_compat import import_parmed
from batter._internal.builders.fe_registry import register_create_simulation
from batter._internal.builders.interfaces import BuildContext
from batter._internal.ops.helpers import (
    load_anchors,
    save_anchors,
    Anchors,
    get_sdr_dist,
    copy_if_exists as _copy_if_exists,
    is_atom_line as _is_atom_line,
    field_slice as _field,
    select_protein_com_atoms,
)

from batter.utils import run_with_log
from batter.config.simulation import SimulationConfig
from rdkit import Chem
from rdkit.Geometry import Point3D
from rdkit.Chem import rdMolAlign, AllChem

ION_NAMES = {"Na+", "K+", "Cl-", "NA", "CL", "K"}
ABFE_DIFF_BULK_COPY_SEPARATION = 10.0


# ---------------------- small utils ----------------------
def _executable_path(command: str) -> str | None:
    path = shutil.which(command)
    if path:
        return path
    env_path = Path(sys.executable).resolve().parent / command
    if env_path.exists() and os.access(env_path, os.X_OK):
        return str(env_path)
    return None


def _rel_symlink(target: Path, link_path: Path) -> None:
    """Create/replace a relative symlink at link_path → target."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    rel = os.path.relpath(target, start=link_path.parent)
    link_path.symlink_to(rel)


def _run_pdb4amber(input_pdb: Path, output_pdb: Path) -> None:
    executable = _executable_path("pdb4amber")
    if executable is None:
        raise FileNotFoundError(
            "pdb4amber is required but was not found in PATH. "
            "Activate the batter_dev/AmberTools environment before building complexes."
        )
    run_with_log(
        f"{shlex.quote(executable)} -i {shlex.quote(str(input_pdb))} "
        f"-o {shlex.quote(str(output_pdb))} -y"
    )


def _read_nonblank_lines(p: Path) -> List[str]:
    return [ln.rstrip("\n") for ln in p.read_text().splitlines() if ln.strip()]


def _heavy_or_all_center_of_mass(atoms: mda.core.groups.AtomGroup) -> np.ndarray:
    heavy = atoms.select_atoms("not name H*")
    if heavy.n_atoms:
        return heavy.center_of_mass()
    return atoms.center_of_mass()


def _first_atom_position(atoms: mda.core.groups.AtomGroup) -> np.ndarray:
    if atoms.n_atoms == 0:
        raise ValueError("Cannot place DUM atom from an empty atom group.")
    return np.asarray(atoms[0].position, dtype=float).copy()


def _safe_resid(resid: int) -> int:
    """Clamp resid into PDB 1..9999 domain."""
    r = resid % 10000
    return r if r != 0 else 1


def _fmt_atom_line(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resid: int,
    x: float,
    y: float,
    z: float,
) -> str:
    name4 = f"{name:>4s}"[:4]
    res3 = f"{resname:>3s}"[:3]
    chain1 = (chain or " ")[:1]
    resid4 = _safe_resid(resid)
    return (
        f"ATOM  {serial:5d} {name4} {res3} {chain1}{resid4:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}"
        f"{0.00:6.2f}{0.00:6.2f}"
    )


LigandBlock = List[Tuple[str, str, int, str, float, float, float]]


def _read_first_ligand_template_block(pdb_path: Path, lig: str) -> LigandBlock:
    """Read the first ligand residue from a template PDB.

    Prefer records already named like ``lig``. If the template is a ligand-only
    PDB with a generic residue name, use its first atom-containing residue.
    """
    atom_records: LigandBlock = []
    matched_records: LigandBlock = []
    first_key: tuple[str, int, str] | None = None
    match_key: tuple[str, int, str] | None = None

    for ln in pdb_path.read_text().splitlines():
        if not _is_atom_line(ln):
            continue
        resname = _field(ln, 17, 21)
        chain = _field(ln, 21, 22)
        resid = int(_field(ln, 22, 26) or 0)
        name = _field(ln, 12, 16)
        x = float(_field(ln, 30, 38) or 0.0)
        y = float(_field(ln, 38, 46) or 0.0)
        z = float(_field(ln, 46, 54) or 0.0)
        record = (name, resname, resid, chain, x, y, z)
        atom_records.append(record)
        if resname == lig:
            if match_key is None:
                match_key = (chain, resid, resname)
            if (chain, resid, resname) == match_key:
                matched_records.append(record)
        if first_key is None:
            first_key = (chain, resid, resname)

    if matched_records:
        return matched_records
    if first_key is None:
        raise ValueError(f"No atom records found in ligand template PDB: {pdb_path}")

    chain0, resid0, resname0 = first_key
    return [
        record
        for record in atom_records
        if record[1] == resname0 and record[2] == resid0 and record[3] == chain0
    ]


def _coords_from_ligand_block(block: LigandBlock) -> np.ndarray:
    return np.asarray([(x, y, z) for *_rest, x, y, z in block], dtype=float)


def _split_ligand_residue_blocks(block: LigandBlock) -> list[LigandBlock]:
    """Split a ligand atom block into residue-contiguous ligand copies."""
    out: list[LigandBlock] = []
    current: LigandBlock = []
    current_key: tuple[str, int, str] | None = None
    for record in block:
        _name, resname, resid, chain, *_coords = record
        key = (chain, resid, resname)
        if current and key != current_key:
            out.append(current)
            current = []
        current.append(record)
        current_key = key
    if current:
        out.append(current)
    return out


def _validated_extra_ligand_template(
    source_pdb: Path | None,
    *,
    lig: str,
    bound_ligand_block: LigandBlock,
) -> LigandBlock | None:
    if source_pdb is None:
        return None

    template = _read_first_ligand_template_block(source_pdb, lig)
    bound_names = [name for name, *_ in bound_ligand_block]
    template_names = [name for name, *_ in template]
    if bound_names != template_names:
        raise ValueError(
            "Shifted ligand template atom names do not match the bound ligand "
            f"for {lig}. Source={source_pdb}; bound names={bound_names}; "
            f"template names={template_names}."
        )
    return template


def _append_ligand_to_build(build_pdb: Path, lig_pdb: Path, *, resname: str) -> None:
    """Append ligand atoms from lig_pdb to build_pdb as a new residue."""
    if not build_pdb.exists():
        raise FileNotFoundError(f"Missing build file: {build_pdb}")
    if not lig_pdb.exists():
        raise FileNotFoundError(f"Missing ligand PDB: {lig_pdb}")

    lines = build_pdb.read_text().splitlines()
    # strip END lines
    while lines and lines[-1].strip().startswith("END"):
        lines.pop()

    last_serial = 0
    last_resid = 0
    for ln in lines:
        if _is_atom_line(ln):
            try:
                last_serial = max(last_serial, int(_field(ln, 6, 11) or 0))
            except Exception:
                pass
            try:
                last_resid = max(last_resid, int(_field(ln, 22, 26) or 0))
            except Exception:
                pass

    new_resid = last_resid + 1 if last_resid else 1
    serial = last_serial + 1
    appended: List[str] = []
    for ln in lig_pdb.read_text().splitlines():
        if not _is_atom_line(ln):
            continue
        name = _field(ln, 12, 16) or "C"
        chain = _field(ln, 21, 22) or "A"
        try:
            x = float(_field(ln, 30, 38) or 0.0)
            y = float(_field(ln, 38, 46) or 0.0)
            z = float(_field(ln, 46, 54) or 0.0)
        except Exception:
            x, y, z = 0.0, 0.0, 0.0
        appended.append(
            _fmt_atom_line(serial, name, resname, chain, new_resid, x, y, z)
        )
        serial += 1

    if not appended:
        raise RuntimeError(f"No atoms found in ligand PDB: {lig_pdb}")

    lines.append("TER")
    lines.extend(appended)
    lines.append("TER")
    lines.append("END")
    build_pdb.write_text("\n".join(lines) + "\n")


def _set_dummy_position(
    build_pdb: Path, pos: np.ndarray, target_resid: int | None = None
) -> bool:
    """Update DUM atom coordinates in build_pdb. Returns True if updated."""
    if not build_pdb.exists():
        raise FileNotFoundError(f"Missing build file: {build_pdb}")

    lines = build_pdb.read_text().splitlines()
    out: List[str] = []
    updated = False
    for ln in lines:
        if _is_atom_line(ln):
            resname = _field(ln, 17, 20)
            if resname == "DUM":
                try:
                    serial = int(_field(ln, 6, 11) or 1)
                except Exception:
                    serial = 1
                name = _field(ln, 12, 16) or "Pb"
                chain = _field(ln, 21, 22) or "Z"
                try:
                    resid = int(_field(ln, 22, 26) or 1)
                except Exception:
                    resid = 1
                if target_resid is not None and resid != target_resid:
                    out.append(ln)
                    continue
                out.append(
                    _fmt_atom_line(
                        serial,
                        name,
                        "DUM",
                        chain,
                        resid,
                        float(pos[0]),
                        float(pos[1]),
                        float(pos[2]),
                    )
                )
                updated = True
                continue
        out.append(ln)

    if updated:
        build_pdb.write_text("\n".join(out) + "\n")
    return updated


def _append_dummy_atom(
    build_pdb: Path, pos: np.ndarray, target_resid: int | None = None
) -> None:
    """Append a new DUM atom to build_pdb (best-effort fallback)."""
    lines = build_pdb.read_text().splitlines()
    # strip END lines
    while lines and lines[-1].strip().startswith("END"):
        lines.pop()
    last_serial = 0
    last_resid = 0
    for ln in lines:
        if _is_atom_line(ln):
            try:
                last_serial = max(last_serial, int(_field(ln, 6, 11) or 0))
            except Exception:
                pass
            try:
                last_resid = max(last_resid, int(_field(ln, 22, 26) or 0))
            except Exception:
                pass
    serial = last_serial + 1
    resid = target_resid
    if resid is None:
        resid = last_resid + 1 if last_resid else 1
    lines.append(
        _fmt_atom_line(
            serial,
            "Pb",
            "DUM",
            "Z",
            resid,
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
        )
    )
    lines.append("TER")
    lines.append("END")
    build_pdb.write_text("\n".join(lines) + "\n")


def _write_build_dry_no_water(build_pdb: Path, out_dry: Path) -> None:
    """Write build-dry.pdb by filtering out water residues (WAT)."""
    with build_pdb.open("rt") as fin, out_dry.open("wt") as fout:
        for ln in fin:
            if _is_atom_line(ln) and len(ln) >= 20 and ln[17:20] == "WAT":
                continue
            fout.write(ln)

def filter_exclude_hydrogen_atoms(
    molA: Chem.Mol, molB: Chem.Mol, mapping: dict[int, int]
) -> dict[int, int]:
    """Force a mapping to exclude H atoms."""
    filtered_mapping = {}
    for i, j in mapping.items():
        if (
            molA.GetAtomWithIdx(i).GetAtomicNum() == 1
            or molB.GetAtomWithIdx(j).GetAtomicNum() == 1
        ):
            continue
        filtered_mapping[i] = j
    return filtered_mapping


def filter_exclude_hydroge_atoms(
    molA: Chem.Mol, molB: Chem.Mol, mapping: dict[int, int]
) -> dict[int, int]:
    """Deprecated spelling; use filter_exclude_hydrogen_atoms."""
    return filter_exclude_hydrogen_atoms(molA, molB, mapping)


def filter_element_changes(
    molA: Chem.Mol, molB: Chem.Mol, mapping: dict[int, int]
) -> dict[int, int]:
    """Forces a mapping to exclude any alchemical element changes in the core"""
    filtered_mapping = {}

    for i, j in mapping.items():
        if (
            molA.GetAtomWithIdx(i).GetAtomicNum()
            != molB.GetAtomWithIdx(j).GetAtomicNum()
        ):
            continue
        filtered_mapping[i] = j

    return filtered_mapping


def filter_mismatched_attached_h_count(
    molA: Chem.Mol, molB: Chem.Mol, mapping: dict[int, int]
) -> dict[int, int]:
    """
    Exclude mapped heavy-atom pairs where the number of directly attached H differs.
    This helps avoid HMR mass mismatches for 'common/core' atoms.
    """
    filtered = {}
    for i, j in mapping.items():
        a = molA.GetAtomWithIdx(i)
        b = molB.GetAtomWithIdx(j)

        hA = a.GetTotalNumHs(includeNeighbors=True)
        hB = b.GetTotalNumHs(includeNeighbors=True)

        if hA != hB:
            continue

        filtered[i] = j
    return filtered


def _mapper_options_dict(options: Any | None) -> dict[str, Any]:
    if options is None:
        return {}
    if hasattr(options, "model_dump"):
        return dict(options.model_dump(exclude_none=True, exclude_unset=True))
    if isinstance(options, Mapping):
        return {str(key): value for key, value in options.items() if value is not None}
    return dict(options)


def _lomap_mapper_kwargs(options: Any | None = None) -> dict[str, Any]:
    kwargs = {
        "time": 20,
        "threed": True,
        "max3d": 1.5,
        "element_change": False,
        "shift": True,
    }
    kwargs.update(_mapper_options_dict(options))
    return kwargs


def _kartograf_mapper_kwargs(
    options: Any | None = None,
    *,
    atom_map_hydrogens_default: bool,
) -> dict[str, Any]:
    mapper_options = _mapper_options_dict(options)
    use_element_filter = mapper_options.pop("filter_element_changes", True)
    use_attached_h_filter = mapper_options.pop("filter_mismatched_attached_h_count", False)
    mapper_options.pop("atom_map_hydrogens", None)
    mapper_options.pop("map_hydrogens_on_hydrogens_only", None)

    kwargs = {
        "atom_max_distance": 0.95,
        "map_hydrogens_on_hydrogens_only": True,
        "atom_map_hydrogens": atom_map_hydrogens_default,
        "map_exact_ring_matches_only": True,
        "allow_partial_fused_rings": True,
        "allow_bond_breaks": False,
    }
    kwargs.update(mapper_options)

    additional_mapping_filter_functions = []
    if use_element_filter:
        additional_mapping_filter_functions.append(filter_element_changes)
    from batter.rbfe import filter_chirality_flips

    additional_mapping_filter_functions.append(filter_chirality_flips)
    if use_attached_h_filter:
        additional_mapping_filter_functions.append(filter_mismatched_attached_h_count)
    kwargs["additional_mapping_filter_functions"] = additional_mapping_filter_functions
    return kwargs


def _build_current_kartograf_atom_mapper_for_simprep_x(
    kartograf_options: Any | None = None,
):
    """Return the Kartograf mapper currently used by RBFE simprep x-component."""
    from kartograf.atom_mapper import KartografAtomMapper

    return KartografAtomMapper(
        **_kartograf_mapper_kwargs(
            kartograf_options,
            atom_map_hydrogens_default=True,
        )
    )


def _load_prepared_rbfe_mapping(
    prepared_dir: Path | str | None,
    dest_dir: Path,
) -> tuple[dict[int, int], Any | None, bool]:
    """Load and copy a mapping produced by prepare_rbfe, if present."""
    if not prepared_dir:
        return {}, None, False
    source_dir = Path(prepared_dir)
    source_json = source_dir / "mapping.json"
    if not source_json.is_file():
        return {}, None, False

    data = json.loads(source_json.read_text())
    if not isinstance(data, Mapping):
        raise ValueError(f"Prepared RBFE mapping must be a JSON object: {source_json}")
    map_b_to_a = {int(key): int(value) for key, value in data.items()}

    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in ("mapping.json", "mapping.pkl", "mapping.png", "mapping_status.json"):
        source = source_dir / name
        if not source.exists():
            continue
        target = dest_dir / name
        try:
            if source.resolve() == target.resolve():
                continue
        except FileNotFoundError:
            pass
        shutil.copy2(source, target)

    atom_mapping_obj = None
    source_pkl = source_dir / "mapping.pkl"
    if source_pkl.is_file():
        try:
            with source_pkl.open("rb") as fh:
                atom_mapping_obj = pickle.load(fh)
        except Exception as exc:
            logger.debug(f"Could not load prepared RBFE mapping pickle: {exc}")

    return map_b_to_a, atom_mapping_obj, True


def set_mol_positions(mol: Chem.Mol, xyz: np.ndarray, conf_id: int = -1) -> Chem.Mol:
    """
    Set atomic coordinates for mol from xyz (shape: (n_atoms, 3)).
    Creates a conformer if needed; otherwise overwrites existing.
    Returns the same mol (mutated).
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (mol.GetNumAtoms(), 3):
        raise ValueError(f"xyz must be shape {(mol.GetNumAtoms(), 3)}, got {xyz.shape}")

    # Ensure we have a conformer
    if mol.GetNumConformers() == 0:
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetId(0)
        mol.AddConformer(conf, assignId=True)
        conf_id = 0

    conf = mol.GetConformer(conf_id)

    for i, (x, y, z) in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))

    return mol

def set_alt_coords_from_ref_mapping(
    ref: Chem.Mol,
    alt: Chem.Mol,
    ref_to_alt: Dict[int, int],
) -> Chem.Mol:
    """
    Return a copy of `alt` where coordinates of mapped atoms are overwritten
    to match those atoms' coordinates in `ref`.

    Assumptions:
      - `ref` and `alt` each have exactly one conformer (3D coords exist).
      - `ref_to_alt` maps 0-based atom indices: {ref_idx: alt_idx}.
    """
    ref_conf = ref.GetConformer()  # only one
    alt_out = Chem.Mol(alt)        # copy
    alt_conf = alt_out.GetConformer()

    for ref_idx, alt_idx in ref_to_alt.items():
        p = ref_conf.GetAtomPosition(ref_idx)
        alt_conf.SetAtomPosition(alt_idx, Point3D(p.x, p.y, p.z))

    return alt_out



def force_mapped_coords_and_minimize(
    lig1: Chem.Mol,
    lig2: Chem.Mol,
    atom_map_1to2: list[tuple[int, int]],
    ff: str = "MMFF",
    maxIters: int = 500,
    restrain_instead_of_freeze: bool = False,
    k: float = 1e6,
):
    """
    lig1, lig2 must have at least one conformer each.
    atom_map_1to2: list of (idx_in_lig1, idx_in_lig2), 0-based indices.
    Returns lig2 (modified) with minimized geometry.
    """
    if lig1.GetNumConformers() == 0 or lig2.GetNumConformers() == 0:
        raise ValueError("Both ligands must already have 3D conformers.")

    conf1 = lig1.GetConformer()
    conf2 = lig2.GetConformer()

    # 1) Align lig2 -> lig1 based on mapped atoms (moves lig2 conformer)
    # rdMolAlign uses (probeAtomIdx, refAtomIdx) pairs for atomMap
    atomMap_probe_to_ref = [(j, i) for (i, j) in atom_map_1to2]
    rdMolAlign.AlignMol(lig2, lig1, atomMap=atomMap_probe_to_ref)

    # 2) Overwrite mapped atom coordinates in lig2 to EXACTLY match lig1
    for i1, i2 in atom_map_1to2:
        p = conf1.GetAtomPosition(i1)
        conf2.SetAtomPosition(i2, p)

    mapped2 = sorted({i2 for _, i2 in atom_map_1to2})
    if len(mapped2) >= lig2.GetNumAtoms():
        logger.debug(
            "Skipping constrained RDKit minimization because all atoms are fixed."
        )
        return Chem.Mol(lig2)

    # 3) Build force field
    lig2_ffmol = Chem.Mol(lig2)  # keep same object; just being explicit
    if ff.upper() == "MMFF":
        props = AllChem.MMFFGetMoleculeProperties(lig2_ffmol, mmffVariant="MMFF94s")
        if props is None:
            raise ValueError("MMFF properties failed (missing params?). Try ff='UFF'.")
        ffobj = AllChem.MMFFGetMoleculeForceField(lig2_ffmol, props)
    elif ff.upper() == "UFF":
        ffobj = AllChem.UFFGetMoleculeForceField(lig2_ffmol)
    else:
        raise ValueError("ff must be 'MMFF' or 'UFF'")

    # 4) Freeze or strongly restrain mapped atoms, then minimize
    if restrain_instead_of_freeze:
        # Keep atoms near their exact target coords; still allows tiny relaxation
        # (maxDispl=0.0 means hard constraint in practice; you can set small >0 if needed)
        for a in mapped2:
            ffobj.AddPositionConstraint(a, maxDispl=0.0, forceConstant=k)
    else:
        # Truly freeze atoms at their current coordinates
        for a in mapped2:
            ffobj.AddFixedPoint(a)

    ffobj.Initialize()
    ffobj.Minimize(maxIts=maxIters)

    return lig2_ffmol

def rigid_align_lig2_to_lig1(
    lig1: Chem.Mol,
    lig2: Chem.Mol,
    atom_map_1to2: list[tuple[int, int]],
    conf_id1: int = -1,
    conf_id2: int = -1,
    copy: bool = True,
) -> Chem.Mol:
    """Rigidly align ``lig2`` onto ``lig1`` using a mapped atom correspondence.

    This function applies a rigid-body transformation (rotation + translation)
    to the conformer of ``lig2`` so that the mapped atoms in ``lig2`` align as
    closely as possible to the corresponding mapped atoms in ``lig1``.
    Internal geometry of ``lig2`` is preserved.

    Parameters
    ----------
    lig1
        Reference molecule. Must contain at least one conformer.
    lig2
        Mobile molecule to be aligned. Must contain at least one conformer.
    atom_map_1to2
        List of atom-index pairs ``(idx_in_lig1, idx_in_lig2)`` using 0-based
        indices.
    conf_id1
        Conformer ID of ``lig1``. Default is ``-1``, meaning the default
        conformer.
    conf_id2
        Conformer ID of ``lig2``. Default is ``-1``, meaning the default
        conformer.
    copy
        If ``True``, return a copied molecule and leave the input ``lig2``
        unchanged. If ``False``, modify ``lig2`` in place and return it.

    Returns
    -------
    Chem.Mol
        The aligned molecule.

    Raises
    ------
    ValueError
        If either molecule has no conformer, the atom map is empty, or any
        mapped atom index is invalid.
    """
    if lig1.GetNumConformers() == 0:
        raise ValueError("lig1 must contain at least one conformer.")
    if lig2.GetNumConformers() == 0:
        raise ValueError("lig2 must contain at least one conformer.")
    if not atom_map_1to2:
        raise ValueError("atom_map_1to2 must not be empty.")

    n_atoms_1 = lig1.GetNumAtoms()
    n_atoms_2 = lig2.GetNumAtoms()

    for idx1, idx2 in atom_map_1to2:
        if not 0 <= idx1 < n_atoms_1:
            raise ValueError(f"lig1 atom index out of range: {idx1}")
        if not 0 <= idx2 < n_atoms_2:
            raise ValueError(f"lig2 atom index out of range: {idx2}")

    out = Chem.Mol(lig2) if copy else lig2

    # RDKit expects (probe_atom_idx, ref_atom_idx), i.e. (lig2_idx, lig1_idx)
    atom_map_probe_to_ref: list[tuple[int, int]] = [
        (idx2, idx1) for idx1, idx2 in atom_map_1to2
    ]

    rdMolAlign.AlignMol(
        prbMol=out,
        refMol=lig1,
        prbCid=conf_id2,
        refCid=conf_id1,
        atomMap=atom_map_probe_to_ref,
    )

    return out

# ---------------------- unified writer ----------------------


def write_build_from_aligned(
    *,
    lig: str,
    window_dir: Path,
    build_dir: Path,
    aligned_pdb: Path,
    other_mol: Iterable[str],
    lipid_mol: Iterable[str],
    ion_mol: Iterable[str],
    extra_ligand_shift: List = [],
    sdr_dist: float = 0.0,
    start_off_set: int = 0,
    use_ter_markers: bool = False,
    ter_residues: Optional[Set[Tuple[str, int]]] = None,
    extra_ligand_source_pdb: Path | None = None,
    extra_ligand_source_pdbs: Sequence[Path | None] | None = None,
    extra_ligand_offsets: Sequence[Tuple[float, float, float] | None] | None = None,
    extra_ligand_target_indices: Sequence[int] | None = None,
    extra_ligand_duplicate_coordinates: bool = False,
) -> int:
    """
    Write build.pdb and build-dry.pdb from an aligned system PDB file,
    adding dummy atoms and categorizing residues.

    Returns the last receptor residue id.
    """
    ter_residues = ter_residues or set()

    # ---- read aligned system
    lines = [ln for ln in aligned_pdb.read_text().splitlines() if ln.strip()]

    # ---- load ALL dumN.pdb. If none, synthesize one at origin.
    coords_dum: List[Tuple[float, float, float]] = []
    atom_dum: List[Tuple[str, str, int, str]] = []  # (name, resname, resid, chain)
    x_max = float(0.0)
    y_max = float(0.0)
    for dfile in sorted(build_dir.glob("dum[0-9]*.pdb")):
        dlines = [ln for ln in dfile.read_text().splitlines() if ln.strip()]
        atom_line = next((ln for ln in dlines if _is_atom_line(ln)), None)
        if atom_line is not None:
            x = float(_field(atom_line, 30, 38) or 0.0)
            y = float(_field(atom_line, 38, 46) or 0.0)
            z = float(_field(atom_line, 46, 54) or 0.0)
            name = _field(atom_line, 12, 16) or "Pb"
            resname = _field(atom_line, 17, 20) or "DUM"
            resid = int(float(_field(atom_line, 22, 26) or 1))
            chain = _field(atom_line, 21, 22) or "A"
            coords_dum.append((x, y, z))
            atom_dum.append((name, resname, resid, chain))
    if not coords_dum:
        coords_dum.append((0.0, 0.0, 0.0))
        atom_dum.append(("Pb", "DUM", 1, "Z"))

    dum_count = len(coords_dum)

    # ---- categorize atoms
    om = set(other_mol or [])
    lm = set(lipid_mol or [])
    im = set(ion_mol or [])
    recep_block: List[Tuple[str, str, int, str, float, float, float]] = []
    lig_block: List[Tuple[str, str, int, str, float, float, float]] = []
    oth_block: List[Tuple[str, str, int, str, float, float, float]] = []
    recep_last_resid = 0

    for ln in lines:
        if not _is_atom_line(ln):
            continue
        resname = _field(ln, 17, 21)
        chain = _field(ln, 21, 22)
        resid = int(_field(ln, 22, 26) or 0)
        name = _field(ln, 12, 16)
        x = float(_field(ln, 30, 38) or 0.0)
        y = float(_field(ln, 38, 46) or 0.0)
        z = float(_field(ln, 46, 54) or 0.0)
        if (
            resname not in {lig, "DUM", "WAT"}
            and resname not in om
            and resname not in lm
            and resname not in im
        ):
            recep_block.append((name, resname, resid - start_off_set, chain, x, y, z))
            recep_last_resid = max(recep_last_resid, resid - start_off_set)
            x_max = max(x_max, x)
            y_max = max(y_max, y)
        elif resname == lig:
            lig_block.append((name, resname, resid - start_off_set, chain, x, y, z))
        else:
            oth_block.append((name, resname, resid - start_off_set, chain, x, y, z))

    lig_residue_blocks = _split_ligand_residue_blocks(lig_block)
    bound_ligand_block = lig_residue_blocks[0] if lig_residue_blocks else lig_block

    extra_ligand_template = _validated_extra_ligand_template(
        extra_ligand_source_pdb,
        lig=lig,
        bound_ligand_block=bound_ligand_block,
    )
    if (
        extra_ligand_source_pdbs is not None
        and len(extra_ligand_source_pdbs) != len(extra_ligand_shift)
    ):
        raise ValueError(
            "extra_ligand_source_pdbs must have the same length as "
            "extra_ligand_shift."
        )
    if (
        extra_ligand_offsets is not None
        and len(extra_ligand_offsets) != len(extra_ligand_shift)
    ):
        raise ValueError(
            "extra_ligand_offsets must have the same length as extra_ligand_shift."
        )
    if (
        extra_ligand_target_indices is not None
        and len(extra_ligand_target_indices) != len(extra_ligand_shift)
    ):
        raise ValueError(
            "extra_ligand_target_indices must have the same length as "
            "extra_ligand_shift."
        )
    per_copy_templates: list[LigandBlock | None] | None = None
    if extra_ligand_source_pdbs is not None:
        per_copy_templates = [
            _validated_extra_ligand_template(
                source_pdb,
                lig=lig,
                bound_ligand_block=bound_ligand_block,
            )
            for source_pdb in extra_ligand_source_pdbs
        ]

    # ---- write build.pdb
    out_build = window_dir / "build.pdb"
    out_build.parent.mkdir(parents=True, exist_ok=True)
    with out_build.open("w") as fout:
        serial = 1

        # Dummy blocks (all)
        for (name, resname, resid, chain), (x, y, z) in zip(atom_dum, coords_dum):
            fout.write(
                _fmt_atom_line(serial, name, resname, chain, resid, x, y, z) + "\n"
            )
            fout.write("TER\n")
            serial += 1
            recep_last_resid += 1
        fout.write("TER\n")

        # Receptor (+dum_count)
        prev_chain = None
        previous_write_was_ter = False
        for idx, (name, resname, resid, chain, x, y, z) in enumerate(recep_block):
            if (
                prev_chain is not None
                and chain != prev_chain
                and resname not in om
                and resname != "WAT"
                and not previous_write_was_ter
            ):
                fout.write("TER\n")
                previous_write_was_ter = True
            prev_chain = chain
            fout.write(
                _fmt_atom_line(serial, name, resname, chain, resid + dum_count, x, y, z)
                + "\n"
            )
            previous_write_was_ter = False
            serial += 1
            if use_ter_markers:
                original_residue_key = (chain, resid + start_off_set)
                next_residue_key = None
                if idx + 1 < len(recep_block):
                    _next_name, _next_resname, next_resid, next_chain, *_ = (
                        recep_block[idx + 1]
                    )
                    next_residue_key = (next_chain, next_resid)
                if (
                    original_residue_key in ter_residues
                    and (chain, resid) != next_residue_key
                ):
                    fout.write("TER\n")
                    previous_write_was_ter = True
        fout.write("TER\n")

        # Ligand at lig_resid
        for name, resname, resid, chain, x, y, z in lig_block:
            fout.write(
                _fmt_atom_line(serial, name, resname, chain, resid + dum_count, x, y, z)
                + "\n"
            )
            serial += 1
        fout.write("TER\n")

        # Optional shifted ligand copy (+sdr_dist along z) for z/v/o with SDR/EXCHANGE
        # extra_ligand_shift is a list of whether to shift the ligand or not
        duplicated_extra_coords: np.ndarray | None = None
        for i, shift in enumerate(extra_ligand_shift, start=1):
            shift_sdr_dist = sdr_dist if shift else 0.0
            if extra_ligand_target_indices is not None:
                target_idx = int(extra_ligand_target_indices[i - 1])
                try:
                    target_block = lig_residue_blocks[target_idx]
                except IndexError as exc:
                    raise ValueError(
                        f"extra_ligand_target_indices[{i - 1}]={target_idx} "
                        f"does not exist; found {len(lig_residue_blocks)} ligand "
                        "residue block(s)."
                    ) from exc
            else:
                target_block = bound_ligand_block
            source_block = (
                per_copy_templates[i - 1]
                if per_copy_templates is not None
                else extra_ligand_template
            ) or target_block
            if (
                extra_ligand_offsets is not None
                and extra_ligand_offsets[i - 1] is not None
            ):
                offset = np.asarray(extra_ligand_offsets[i - 1], dtype=float)
            else:
                target_center = _coords_from_ligand_block(target_block).mean(axis=0)
                offset = np.asarray(
                    [
                        x_max
                        + (i - 1) * ABFE_DIFF_BULK_COPY_SEPARATION
                        - float(target_center[0]),
                        y_max - float(target_center[1]),
                        float(shift_sdr_dist),
                    ],
                    dtype=float,
                )
            target_coords = _coords_from_ligand_block(target_block) + offset
            source_coords = _coords_from_ligand_block(source_block)
            if duplicated_extra_coords is not None:
                if source_coords.shape != duplicated_extra_coords.shape:
                    raise ValueError(
                        "Duplicated ligand source and cached coordinates differ: "
                        f"source={source_coords.shape[0]}, "
                        f"cached={duplicated_extra_coords.shape[0]}."
                    )
                output_coords = duplicated_extra_coords
            elif source_coords.shape != target_coords.shape:
                raise ValueError(
                    "Shifted ligand source and target atom counts differ: "
                    f"source={source_coords.shape[0]}, target={target_coords.shape[0]}."
                )
            else:
                translation = target_coords.mean(axis=0) - source_coords.mean(axis=0)
                output_coords = source_coords + translation
                if extra_ligand_duplicate_coordinates:
                    duplicated_extra_coords = output_coords.copy()
            chain = lig_block[0][3] if lig_block else "S"
            base_resid = (
                lig_block[-1][2] + dum_count
                if lig_block
                else recep_last_resid
            )
            for atom_idx, (name, _, __, _chain, x, y, z) in enumerate(source_block):
                px, py, pz = output_coords[atom_idx]
                fout.write(
                    _fmt_atom_line(
                        serial,
                        name,
                        lig,
                        chain,
                        base_resid + i,
                        float(px),
                        float(py),
                        float(pz),
                    )
                    + "\n"
                )
                serial += 1
            fout.write("TER\n")

        # Others (+dum_count plus optional ligand offset)
        last_resid = None
        for name, resname, resid, chain, x, y, z in oth_block:
            out_resid = resid + dum_count + len(extra_ligand_shift)
            if last_resid is not None and out_resid != last_resid:
                fout.write("TER\n")
            last_resid = out_resid
            fout.write(
                _fmt_atom_line(serial, name, resname, chain, out_resid, x, y, z) + "\n"
            )
            serial += 1

        fout.write("TER\nEND\n")

    # ---- build-dry.pdb (until first water)
    out_dry = window_dir / "build-dry.pdb"
    with out_build.open() as fin, out_dry.open("w") as fout:
        for ln in fin:
            if len(ln) >= 20 and ln[17:20] == "WAT":
                break
            fout.write(ln)
    return recep_last_resid


# ---------------------- create_simulation_dir: EQUIL ----------------------


def _read_protein_anchors(txt: Path) -> Tuple[str, str, str]:
    """protein_anchors.txt is expected to have 3 lines: P1, P2, P3."""
    if not txt.exists():
        raise FileNotFoundError(f"[simprep] Missing required protein anchors: {txt}")
    lines = _read_nonblank_lines(txt)
    if len(lines) < 3:
        raise ValueError(f"[simprep] protein_anchors.txt malformed: {txt}")
    return lines[0], lines[1], lines[2]


def _read_ligand_anchor_names(
    txt: Path,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if not txt.exists():
        logger.warning(f"[simprep] anchors file not found: {txt}")
        return None, None, None
    lines = _read_nonblank_lines(txt)
    if not lines:
        logger.warning(f"[simprep] anchors file empty: {txt}")
        return None, None, None
    line = lines[0]
    parts = line.split()
    padded = (parts + [None, None, None])[:3]
    return padded[0], padded[1], padded[2]


def _mask(resid: int, atom: Optional[str]) -> Optional[str]:
    return f":{resid}@{atom}" if atom else None


def create_simulation_dir_eq(ctx: BuildContext) -> None:
    """
    Create the simulation directory layout and utility files for equil.
    """
    work = ctx.working_dir
    comp = ctx.comp
    win = ctx.win
    if win != -1:
        raise ValueError("create_simulation_dir_eq should only be called for win == -1")
    lig = ctx.ligand
    mol = ctx.residue_name

    # folders
    build_dir = ctx.build_dir
    window_dir = ctx.window_dir
    window_dir.mkdir(parents=True, exist_ok=True)

    # sources
    src_equil = build_dir / f"equil-{mol}.pdb"
    src_lig_noh = build_dir / f"{mol}-noh.pdb"
    src_anchors = build_dir / f"anchors-{lig}.txt"
    src_prot_anchors = build_dir / "protein_anchors.txt"
    src_dum_prmtop = build_dir / "dum.prmtop"
    src_dum_inpcrd = build_dir / "dum.inpcrd"
    src_dum_frcmod = build_dir / "dum.frcmod"
    src_dum_mol2 = build_dir / "dum.mol2"

    # destinations
    dst_equil = window_dir / f"equil-{mol}.pdb"
    dst_ref = window_dir / "equil-reference.pdb"
    dst_lig = window_dir / f"{mol}.pdb"
    dst_anchors = window_dir / "anchors.txt"
    dst_dum_prmtop = window_dir / "dum.prmtop"
    dst_dum_inpcrd = window_dir / "dum.inpcrd"
    dst_dum_frcmod = window_dir / "dum.frcmod"
    dst_dum_mol2 = window_dir / "dum.mol2"

    # copy inputs
    for s, d in [
        (src_equil, dst_equil),
        (src_equil, dst_ref),
        (src_lig_noh, dst_lig),
        (src_anchors, dst_anchors),
        (src_dum_prmtop, dst_dum_prmtop),
        (src_dum_inpcrd, dst_dum_inpcrd),
        (src_dum_frcmod, dst_dum_frcmod),
        (src_dum_mol2, dst_dum_mol2),
    ]:
        _copy_if_exists(s, d)

    if not dst_equil.exists():
        raise FileNotFoundError(f"[simprep] Missing required input {src_equil}")

    # anchors: protein + ligand atom names
    P1, P2, P3 = _read_protein_anchors(src_prot_anchors)
    l1_name, l2_name, l3_name = _read_ligand_anchor_names(src_anchors)

    # write build.pdb / build-dry.pdb
    recep_last = write_build_from_aligned(
        lig=mol,
        window_dir=window_dir,
        build_dir=build_dir,
        aligned_pdb=dst_equil,
        other_mol=ctx.sim.other_mol,
        lipid_mol=ctx.sim.lipid_mol,
        ion_mol=ION_NAMES,
        extra_ligand_shift=[],
        sdr_dist=0.0,
        start_off_set=0,
        use_ter_markers=False,
    )

    # compute residue numbers for REMARK and anchors.json
    lig_resid = recep_last + 1
    L1 = _mask(lig_resid, l1_name)
    L2 = _mask(lig_resid, l2_name)
    L3 = _mask(lig_resid, l3_name)

    # prepend REMARK A to equil-<lig>.pdb
    first_res = 1
    remark = f"REMARK A  {P1:6s}  {P2:6s}  {P3:6s}  {L1 or 'NA':6s}  {L2 or 'NA':6s}  {L3 or 'NA':6s}  {first_res:4d}  {recep_last:4d}\n"
    orig = dst_equil.read_text().splitlines(True)
    # keep original first line content after remark
    dst_equil.write_text(remark + "".join(orig[1:]))

    # persist anchors.json
    anchors = Anchors(P1=P1, P2=P2, P3=P3, L1=L1, L2=L2, L3=L3, lig_res=str(lig_resid))
    save_anchors(ctx.working_dir, anchors)
    logger.debug("[simprep:equil] wrote build files in {}", window_dir)


# ---------------------- create_simulation_dir: Z ----------------------
def _write_pre_fe_equil_reference_pdb(
    *,
    sys_root: Path,
    ligand: str,
    dest_pdb: Path,
) -> bool:
    """Write a water-free PDB from the pre-equilibrated SDR z-1 system."""
    pre_fe = sys_root / "simulations" / ligand / "pre_fe" / "z" / "z-1"
    ref_pdb = pre_fe / "full.pdb"
    ref_coord = pre_fe / "eq_output.pdb"
    if not ref_pdb.exists() or not ref_coord.exists():
        return False

    try:
        u_ref = mda.Universe(ref_pdb.as_posix(), ref_coord.as_posix())
        ion_names = " ".join(sorted(ION_NAMES))
        try:
            sel = u_ref.select_atoms(f"not resname WAT {ion_names} DUM")
        except Exception:
            sel = u_ref.select_atoms("not resname WAT DUM")
        if sel.n_atoms == 0:
            raise ValueError("pre_fe_equil reference selection is empty")
        dest_pdb.parent.mkdir(parents=True, exist_ok=True)
        sel.write(dest_pdb.as_posix())
    except Exception as exc:
        raise RuntimeError(
            f"Failed to build pre_fe_equil reference PDB from {ref_pdb} "
            f"and {ref_coord}: {exc}"
        ) from exc

    logger.info(
        f"[ABFE_diff] Using pre_fe_equil z-1 coordinates as d-component "
        f"reference: {ref_coord}"
    )
    return True


def _copy_abfe_diff_pre_fe_reference_parts(
    *,
    sys_root: Path,
    ligand: str,
    dest_dir: Path,
) -> None:
    """Stage pre-fe topology pieces for x-style ABFE_diff d construction."""
    pre_fe = sys_root / "simulations" / ligand / "pre_fe" / "z" / "z-1"
    required = [
        (pre_fe / "vac.prmtop", dest_dir / "ref_vac.prmtop"),
        (pre_fe / "vac.pdb", dest_dir / "ref_vac.pdb"),
        (pre_fe / "other_parts.prmtop", dest_dir / "other_parts.prmtop"),
        (pre_fe / "other_parts.pdb", dest_dir / "other_parts.pdb"),
        (pre_fe / "build_amber_renum.txt", dest_dir / "build_amber_renum.txt"),
    ]
    optional = [
        (pre_fe / "full.prmtop", dest_dir / "ref_full.prmtop"),
        (pre_fe / "full.pdb", dest_dir / "ref_full.pdb"),
        (pre_fe / "eq_output.pdb", dest_dir / "ref_eq_output.pdb"),
        (pre_fe / "other_parts.inpcrd", dest_dir / "other_parts.inpcrd"),
        (pre_fe / "vac.inpcrd", dest_dir / "ref_vac.inpcrd"),
    ]

    missing = [str(src) for src, _ in required if not src.exists()]
    if missing:
        raise FileNotFoundError(
            "[ABFE_diff] d component requires completed pre_fe z-1 topology "
            "pieces before x-style topology construction. Missing: "
            + ", ".join(missing)
        )

    for src, dst in required + optional:
        _copy_if_exists(src, dst)

    ref_full = dest_dir / "ref_full.pdb"
    ref_coord = dest_dir / "ref_eq_output.pdb"
    ref_vac = dest_dir / "ref_vac.pdb"
    other_parts = dest_dir / "other_parts.pdb"
    if ref_full.exists() and ref_coord.exists():
        try:
            u_ref = mda.Universe(ref_full.as_posix(), ref_coord.as_posix())
            u_vac = mda.Universe(ref_vac.as_posix())
            if u_ref.atoms.n_atoms < u_vac.atoms.n_atoms:
                raise ValueError(
                    f"reference atom count {u_ref.atoms.n_atoms} < vac atom count {u_vac.atoms.n_atoms}"
                )
            u_vac.atoms.positions = u_ref.atoms.positions[: u_vac.atoms.n_atoms]
            u_vac.dimensions = u_ref.dimensions
            u_vac.atoms.write(ref_vac.as_posix())

            if other_parts.exists():
                u_other = mda.Universe(other_parts.as_posix())
                start = u_vac.atoms.n_atoms
                stop = start + u_other.atoms.n_atoms
                if u_ref.atoms.n_atoms < stop:
                    raise ValueError(
                        f"reference atom count {u_ref.atoms.n_atoms} < vac+other atom count {stop}"
                    )
                u_other.atoms.positions = u_ref.atoms.positions[start:stop]
                u_other.dimensions = u_ref.dimensions
                u_other.atoms.write(other_parts.as_posix())
        except Exception as exc:
            raise RuntimeError(
                f"Failed to update ABFE_diff d pre_fe topology-piece coordinates "
                f"from {ref_full} and {ref_coord}: {exc}"
            ) from exc


@register_create_simulation("d")
@register_create_simulation("e")
@register_create_simulation("v")
@register_create_simulation("z")
def create_simulation_dir_z(ctx: BuildContext) -> None:
    """
    Create the initial simulation directory for component 'z' at window `-1`
    (the FE-equil bootstrap). No chdir; all paths handled explicitly.
    """
    comp = ctx.comp.lower()
    ligand = ctx.ligand
    mol = ctx.residue_name
    sim = ctx.sim
    membrane_builder = sim.membrane_simulation
    buffer_z = sim.buffer_z

    # paths
    sys_root = ctx.system_root
    build_dir = ctx.build_dir
    amber_dir = ctx.amber_dir
    dest_dir = ctx.equil_dir
    ff_dir = sys_root / "simulations" / ligand / "params"

    dest_dir.mkdir(parents=True, exist_ok=True)

    # link amber files
    _rel_symlink(amber_dir, dest_dir / "amber_files")

    # bring build outputs
    for p in build_dir.glob("vac_ligand*"):
        _copy_if_exists(p, dest_dir / p.name)

    for s, d in [
        (build_dir / f"{mol}.pdb", dest_dir / f"{mol}.pdb"),
        (build_dir / f"fe-{mol}.pdb", dest_dir / "build-ini.pdb"),
        (build_dir / f"fe-{mol}.pdb", dest_dir / f"fe-{mol}.pdb"),
        (build_dir / f"anchors-{ligand}.txt", dest_dir / f"anchors-{ligand}.txt"),
        (build_dir / "sdr_info.txt", dest_dir / "sdr_info.txt"),
        (build_dir / "equil-reference.pdb", dest_dir / "equil-reference.pdb"),
        (build_dir / "dum.inpcrd", dest_dir / "dum.inpcrd"),
        (build_dir / "dum.prmtop", dest_dir / "dum.prmtop"),
        (build_dir / "rec_file.pdb", dest_dir / "rec_file.pdb"),
    ]:
        _copy_if_exists(s, d)

    # Copy FF files (ligand + dum).  Keep the pose-derived PDB staged above:
    # parameterization also emits ``<mol>.pdb``, but that file can retain the
    # generic ``lig`` residue name and therefore cannot be matched to the
    # renamed MOL2 template by tleap.
    for p in ff_dir.glob(f"{mol}.*"):
        if p.suffix.lower() == ".pdb":
            continue
        _copy_if_exists(p, dest_dir / p.name)
    for p in build_dir.glob("dum.*"):
        _copy_if_exists(p, dest_dir / p.name)

    # derive TER list from rec_file (no waters)
    rec_clean = dest_dir / "rec_file-clean.pdb"
    rec_amber = dest_dir / "rec_amber.pdb"
    with (dest_dir / "rec_file.pdb").open() as fin, rec_clean.open("w") as fout:
        for ln in fin:
            if len(ln) >= 22 and ln[17:20] != "WAT":
                fout.write(ln)

    _run_pdb4amber(rec_clean, rec_amber)
    ter_residues: List[Tuple[str, int]] = []
    with rec_amber.open() as f:
        for ln in f:
            if ln.startswith("TER"):
                try:
                    chain = _field(ln, 21, 22)
                    resid = int(_field(ln, 22, 26))
                    ter_residues.append((chain, resid))
                except Exception:
                    pass

    # open sdr_info to read SDR distance
    sdr_dist, abs_z, buffer_z_left = map(float, open(dest_dir / "sdr_info.txt").read().split())

    using_pre_fe_reference = False
    if comp == "d" and sim.dec_method == "sdr":
        using_pre_fe_reference = _write_pre_fe_equil_reference_pdb(
            sys_root=sys_root,
            ligand=ligand,
            dest_pdb=dest_dir / "build-ini.pdb",
        )
        if not using_pre_fe_reference:
            raise FileNotFoundError(
                "[ABFE_diff] d component requires completed pre_fe z-1 "
                f"equilibration output before adding the charge-balancing bulk ligand. "
                f"Expected {sys_root / 'simulations' / ligand / 'pre_fe' / 'z' / 'z-1' / 'full.pdb'} "
                f"and {sys_root / 'simulations' / ligand / 'pre_fe' / 'z' / 'z-1' / 'eq_output.pdb'}."
            )
        _copy_abfe_diff_pre_fe_reference_parts(
            sys_root=sys_root,
            ligand=ligand,
            dest_dir=dest_dir,
        )

    if comp == "d" and sim.dec_method == "sdr":
        extra_ligand_shift = []
        extra_ligand_offsets = None
        extra_ligand_source_pdbs = None
        extra_ligand_target_indices = None
    elif sim.dec_method == "dd" and comp == "e":
        # The linear charge leg is a dual-topology transformation.  The two
        # ligand copies begin with identical coordinates and are selected by
        # timask1/timask2 in the DD charge input.
        extra_ligand_shift = [False]
        extra_ligand_offsets = [(0.0, 0.0, 0.0)]
        extra_ligand_source_pdbs = None
        extra_ligand_target_indices = None
    elif sim.dec_method == "dd":
        extra_ligand_shift = []
        extra_ligand_offsets = None
        extra_ligand_source_pdbs = None
        extra_ligand_target_indices = None
    else:
        extra_ligand_shift = [True]
        extra_ligand_offsets = None
        extra_ligand_source_pdbs = None
        extra_ligand_target_indices = None

    # write build files for z
    write_build_from_aligned(
        lig=mol,
        window_dir=dest_dir,
        build_dir=build_dir,
        aligned_pdb=dest_dir / "build-ini.pdb",
        other_mol=ctx.sim.other_mol,
        lipid_mol=ctx.sim.lipid_mol,
        ion_mol=ION_NAMES,
        extra_ligand_shift=extra_ligand_shift,  # SDR copy/copies
        sdr_dist=sdr_dist,
        start_off_set=1,  # equil offset
        use_ter_markers=True,
        ter_residues=set(ter_residues),
        extra_ligand_source_pdb=None,
        extra_ligand_source_pdbs=extra_ligand_source_pdbs,
        extra_ligand_offsets=extra_ligand_offsets,
        extra_ligand_target_indices=extra_ligand_target_indices,
    )

    logger.debug(f"[simprep:z] simulation directory created → {dest_dir}")


@register_create_simulation("l")
def create_simulation_dir_l(ctx: BuildContext) -> None:
    """
    Create the initial simulation directory for the ligand conformational
    restraint component. This is a normal complex with one bound ligand copy.
    """
    ligand = ctx.ligand
    mol = ctx.residue_name

    sys_root = ctx.system_root
    build_dir = ctx.build_dir
    amber_dir = ctx.amber_dir
    dest_dir = ctx.equil_dir
    ff_dir = sys_root / "simulations" / ligand / "params"

    dest_dir.mkdir(parents=True, exist_ok=True)
    _rel_symlink(amber_dir, dest_dir / "amber_files")

    for p in build_dir.glob("vac_ligand*"):
        _copy_if_exists(p, dest_dir / p.name)

    for s, d in [
        (build_dir / f"{mol}.pdb", dest_dir / f"{mol}.pdb"),
        (build_dir / f"fe-{mol}.pdb", dest_dir / "build-ini.pdb"),
        (build_dir / f"fe-{mol}.pdb", dest_dir / f"fe-{mol}.pdb"),
        (build_dir / f"anchors-{ligand}.txt", dest_dir / f"anchors-{ligand}.txt"),
        (build_dir / "sdr_info.txt", dest_dir / "sdr_info.txt"),
        (build_dir / "equil-reference.pdb", dest_dir / "equil-reference.pdb"),
        (build_dir / "dum.inpcrd", dest_dir / "dum.inpcrd"),
        (build_dir / "dum.prmtop", dest_dir / "dum.prmtop"),
        (build_dir / "rec_file.pdb", dest_dir / "rec_file.pdb"),
    ]:
        _copy_if_exists(s, d)

    for p in ff_dir.glob(f"{mol}.*"):
        _copy_if_exists(p, dest_dir / p.name)
    for p in build_dir.glob("dum.*"):
        _copy_if_exists(p, dest_dir / p.name)

    rec_clean = dest_dir / "rec_file-clean.pdb"
    rec_amber = dest_dir / "rec_amber.pdb"
    with (dest_dir / "rec_file.pdb").open() as fin, rec_clean.open("w") as fout:
        for ln in fin:
            if len(ln) >= 22 and ln[17:20] != "WAT":
                fout.write(ln)

    _run_pdb4amber(rec_clean, rec_amber)
    ter_residues: List[Tuple[str, int]] = []
    with rec_amber.open() as f:
        for ln in f:
            if ln.startswith("TER"):
                try:
                    chain = _field(ln, 21, 22)
                    resid = int(_field(ln, 22, 26))
                    ter_residues.append((chain, resid))
                except Exception:
                    pass

    sdr_dist, _abs_z, _buffer_z_left = map(
        float, open(dest_dir / "sdr_info.txt").read().split()
    )

    write_build_from_aligned(
        lig=mol,
        window_dir=dest_dir,
        build_dir=build_dir,
        aligned_pdb=dest_dir / "build-ini.pdb",
        other_mol=ctx.sim.other_mol,
        lipid_mol=ctx.sim.lipid_mol,
        ion_mol=ION_NAMES,
        extra_ligand_shift=[],
        sdr_dist=sdr_dist,
        start_off_set=1,
        use_ter_markers=True,
        ter_residues=set(ter_residues),
    )

    logger.debug(f"[simprep:l] simulation directory created → {dest_dir}")


@register_create_simulation("x")
def create_simulation_dir_x(ctx: BuildContext) -> None:
    """
    RBFE (x-component) simulation-dir builder.
    """
    from gufe import SmallMoleculeComponent
    from kartograf.atom_aligner import align_mol_shape
    from lomap import LomapAtomMapper

    pmd = import_parmed()
    extra = ctx.extra or {}
    lig_ref = extra.get("ligand_ref")
    lig_alt = extra.get("ligand_alt")
    res_ref = extra.get("residue_ref") or ctx.residue_name
    res_alt = extra.get("residue_alt")
    logger.debug(f"[simprep:x] {lig_ref} → {lig_alt} ({res_ref} → {res_alt})")

    if not lig_ref or not lig_alt or not res_ref or not res_alt:
        raise ValueError(
            "RBFE component 'x' requires pair metadata "
            "(ligand_ref/ligand_alt/residue_ref/residue_alt)."
        )

    sys_root = ctx.system_root
    build_dir = ctx.build_dir
    amber_dir = ctx.amber_dir
    dest_dir = ctx.equil_dir
    sim = ctx.sim
    septop = str(getattr(sim, "fe_type", "") or "").lower() == "relative_septop"
    buffer_z = sim.buffer_z
    ion_def = sim.ion_def

    membrane_builder = sim.membrane_simulation
    mol = ctx.residue_name
    # ligand is ligand pair
    ligand = ctx.ligand
    protein_align = sim.protein_align
    ref_equil_dir = sys_root / "simulations" / str(lig_ref) / "equil"
    alt_equil_dir = sys_root / "simulations" / str(lig_alt) / "equil"
    ref_pre_fe = sys_root / "simulations" / str(lig_ref) / "pre_fe" / "z" / "z-1"
    alt_pre_fe = sys_root / "simulations" / str(lig_alt) / "pre_fe" / "z" / "z-1"

    dest_dir.mkdir(parents=True, exist_ok=True)

    # link amber files
    _rel_symlink(amber_dir, dest_dir / "amber_files")

    # bring build outputs from reference ligand build (fe-<ref>.pdb, anchors, etc.)
    for s, d in [
        (build_dir / f"{res_ref}.pdb", dest_dir / f"{res_ref}.pdb"),
        (build_dir / f"fe-{res_ref}.pdb", dest_dir / f"fe-{res_ref}.pdb"),
        (build_dir / f"anchors-{lig_ref}.txt", dest_dir / f"anchors-{lig_ref}.txt"),
        (build_dir / "equil-reference.pdb", dest_dir / "equil-reference.pdb"),
        (build_dir / "rec_file.pdb", dest_dir / "rec_file.pdb"),
        (build_dir / "dum.inpcrd", dest_dir / "dum.inpcrd"),
        (build_dir / "dum.prmtop", dest_dir / "dum.prmtop"),
        (build_dir / "dum.frcmod", dest_dir / "dum.frcmod"),
        (build_dir / "dum.mol2", dest_dir / "dum.mol2"),
        (ref_pre_fe / "full.prmtop", dest_dir / "ref_full.prmtop"),
        (ref_pre_fe / "full.pdb", dest_dir / "ref_full.pdb"),
        (ref_pre_fe / "other_parts.prmtop", dest_dir / "other_parts.prmtop"),
        (ref_pre_fe / "other_parts.pdb", dest_dir / "other_parts.pdb"),
        (ref_pre_fe / "vac.prmtop", dest_dir / "ref_vac.prmtop"),
        (ref_pre_fe / "vac.pdb", dest_dir / "ref_vac.pdb"),
        (ref_pre_fe / "eq_output.pdb", dest_dir / "ref_eq_output.pdb"),
        (ref_pre_fe / "build_amber_renum.txt", dest_dir / "build_amber_renum.txt"),
        (alt_equil_dir / "representative.pdb", dest_dir / "alter_representative.pdb"),
    ]:
        _copy_if_exists(s, d)

    # copy reference ligand FF files
    ff_ref = sys_root / "simulations" / str(lig_ref) / "params"
    for p in ff_ref.glob(f"{res_ref}.*"):
        _copy_if_exists(p, dest_dir / p.name)

    # copy alternate ligand FF files
    ff_alt = sys_root / "simulations" / str(lig_alt) / "params"
    for p in ff_alt.glob(f"{res_alt}.*"):
        _copy_if_exists(p, dest_dir / p.name)

    # Prefer pre_fe_equil eqnpt04 coordinates for the reference complex
    build_ini = dest_dir / "build-ini.pdb"
    # only full.pdb have the correct resid information
    ref_pdb = dest_dir / "ref_full.pdb"
    ref_pdb_coord = dest_dir / "ref_eq_output.pdb"
    if ref_pdb.exists() and ref_pdb_coord.exists():
        try:
            u_ref = mda.Universe(ref_pdb.as_posix(), ref_pdb_coord.as_posix())
            ion_names = " ".join(sorted(ION_NAMES))
            try:
                sel = u_ref.select_atoms(f"not resname WAT {ion_names} DUM")
            except Exception:
                sel = u_ref.select_atoms("not resname WAT DUM")
            if sel.n_atoms == 0:
                sel = u_ref.atoms
            sel.write(build_ini.as_posix())
        except Exception as exc:
            raise RuntimeError(f"Failed to build eqnpt04 reference PDB: {exc}")
    else:
        raise FileNotFoundError(
            f"[simprep:x] Missing reference pdb or coordinate: {ref_pdb}, {ref_pdb_coord}"
        )
    
    # get alt and ref mapping and create new coordinates for alt
    sdf_ref = dest_dir / f"{res_ref}.sdf"
    sdf_alt = dest_dir / f"{res_alt}.sdf"

    rdmol_ref = Chem.SDMolSupplier(sdf_ref.as_posix(), removeHs=False)[0]
    rdmol_alt = Chem.SDMolSupplier(sdf_alt.as_posix(), removeHs=False)[0]
    atom_mapper_name = str(extra.get("atom_mapper", "kartograf") or "kartograf").lower()
    if atom_mapper_name not in {"kartograf", "lomap"}:
        raise ValueError(
            f"Unsupported RBFE atom_mapper '{atom_mapper_name}'. Choose 'kartograf' or 'lomap'."
        )
    atom_mapper_options = _mapper_options_dict(extra.get("atom_mapper_options"))
    kartograf_options = _mapper_options_dict(
        extra.get("kartograf_options") or extra.get("kartograf")
    )
    lomap_options = _mapper_options_dict(extra.get("lomap_options") or extra.get("lomap"))

    atom_mapping_obj = None
    pair_id = str(extra.get("pair_id") or f"{lig_ref}~{lig_alt}")
    prepared_mapping_dir = extra.get("prepared_mapping_dir") or (
        sys_root / "artifacts" / "config" / "rbfe_mappings" / pair_id
    )
    map_b_to_a, atom_mapping_obj, used_prepared_mapping = _load_prepared_rbfe_mapping(
        prepared_mapping_dir,
        dest_dir,
    )

    if not used_prepared_mapping:
        mol_ref_component = SmallMoleculeComponent.from_rdkit(rdmol_ref)
        mol_alt_component = SmallMoleculeComponent.from_rdkit(rdmol_alt)

        if atom_mapper_name == "lomap":
            mapper = LomapAtomMapper(
                **_lomap_mapper_kwargs(atom_mapper_options or lomap_options)
            )
            atom_mapping_obj = next(
                mapper.suggest_mappings(mol_ref_component, mol_alt_component), None
            )
            map_b_to_a = getattr(atom_mapping_obj, "componentB_to_componentA", {}) or {}
        else:
            mol_alt_aligned = align_mol_shape(
                mol_alt_component,
                ref_mol=mol_ref_component,
            )

            mapper = _build_current_kartograf_atom_mapper_for_simprep_x(
                atom_mapper_options or kartograf_options
            )
            atom_mapping_obj = next(
                mapper.suggest_mappings(mol_ref_component, mol_alt_aligned), None
            )
            map_b_to_a = getattr(atom_mapping_obj, "componentB_to_componentA", {}) or {}
        map_b_to_a = {int(key): int(value) for key, value in map_b_to_a.items()}
    else:
        logger.debug(
            f"[simprep:x] using prepared RBFE mapping from {prepared_mapping_dir}"
        )
    # Keep RBFE common-core masks and coordinate restraints on heavy atoms only.
    # Hydrogen-inclusive prepared maps can overconstrain RDKit minimization when
    # every atom in the alternate ligand is mapped.
    n_mapped_raw = len(map_b_to_a)
    map_b_to_a = filter_exclude_hydrogen_atoms(rdmol_alt, rdmol_ref, map_b_to_a)
    if len(map_b_to_a) != n_mapped_raw:
        logger.debug(
            "[simprep:x] removed "
            f"{n_mapped_raw - len(map_b_to_a)} hydrogen atom mapping(s)"
        )
    with open(dest_dir / "mapping.json", "w") as f:
        json.dump(map_b_to_a, f, indent=2, sort_keys=True)

    logger.debug(f"[simprep:x] mapper={atom_mapper_name} n_mapped={len(map_b_to_a)}")
    atomMap = [(probe, ref) for ref, probe in sorted(map_b_to_a.items())]
    if not atomMap and not septop:
        raise ValueError(f"No atom mapping found between {res_ref} and {res_alt}.")
    if not atomMap:
        logger.debug(
            "[simprep:x] no atom mapping found for septop; using receptor-aligned "
            "ligand poses directly"
        )

    # align representative_complex.pdb to u_ref
    u_alter = mda.Universe(dest_dir / "alter_representative.pdb")
    align.alignto(
        mobile=u_alter.atoms,
        reference=u_ref.atoms,
        select=f"({protein_align}) and name CA and not resname ACE NMA NME NHE",
    )
    u_alter_lig = u_alter.select_atoms(f"resname {res_alt}")
    u_alter_lig.write(dest_dir / f"alter_representative_ligand.pdb")
    u_alter_lig_pocket = mda.Universe(dest_dir / f"alter_representative_ligand.pdb")
    u_lig = u_ref.select_atoms(f"resname {res_ref}")
    u_alter_lig.positions = (
        u_alter_lig.positions
        - u_alter_lig.center_of_mass()
        + u_lig.residues[1].atoms.center_of_mass()
    )
    u_alter_lig_merged = mda.Merge(u_alter_lig_pocket.atoms, u_alter_lig)
    u_alter_lig_merged.atoms.write(dest_dir / "alter_ligand.pdb")

    # write alter_ligand.prmtop as a combined res_alt.prmtop + res_alt.prmtop
    res_alt_prmtop = pmd.load_file((dest_dir / f"{res_alt}.prmtop").as_posix())
    alt_ligand = res_alt_prmtop + res_alt_prmtop
    alt_ligand.save((dest_dir / "alter_ligand.prmtop").as_posix(), overwrite=True)
    u_lig_alter = mda.Universe(dest_dir / "alter_ligand.prmtop", dest_dir / "alter_ligand.pdb")
    # only one present in the system
    q = u_lig_alter.atoms.charges.sum() / 2.0
    u_lig_charge = int(np.rint(q))
    if u_lig_charge != 0:
        # add ion to the system
        ion = mda.Universe.empty(
            n_atoms=np.abs(u_lig_charge),
            n_residues=np.abs(u_lig_charge),
            atom_resindex=list(range(np.abs(u_lig_charge))),
            trajectory=True,
        )

        # topology attrs (minimal but useful)
        ion_name = ion_def[0] if u_lig_charge < 0 else ion_def[1]
        ion.add_TopologyAttr("name", [ion_name] * np.abs(u_lig_charge))
        ion.add_TopologyAttr("type", [ion_name] * np.abs(u_lig_charge))
        ion.add_TopologyAttr("resname", [ion_name] * np.abs(u_lig_charge))
        ion.add_TopologyAttr("resids", list(range(1, np.abs(u_lig_charge) + 1)))

        # coordinates by adding random number to a random water
        water = u_ref.select_atoms(f"water and not around 10 (protein or resname {res_ref})")

        pos = np.asarray(
            [
                random.choice(water).position + np.random.rand(3)
                for i in range(np.abs(u_lig_charge))
            ]
        ).reshape(np.abs(u_lig_charge), 3)
        ion.atoms.positions = pos
        ion.atoms.write(dest_dir / "ions.pdb")

    # update ref_vac positions
    ref_vac = mda.Universe(dest_dir / "ref_vac.pdb")
    ref_vac.atoms.positions = u_ref.atoms.positions[: ref_vac.atoms.n_atoms]
    ref_vac.dimensions = u_ref.dimensions

    # update DUM protein position
    dum_p = ref_vac.select_atoms('resname DUM')[0]
    protein_com_atoms = select_protein_com_atoms(
        ref_vac,
        system_root=ctx.system_root,
    )
    if protein_com_atoms.n_atoms:
        dum_p.position = protein_com_atoms.center_of_mass()
    else:
        logger.warning(
            "[protein-com] Leaving the protein DUM coordinate unchanged because "
            "the system contains no selectable protein atoms."
        )
    dum_l = ref_vac.select_atoms('resname DUM')[1]
    ref_res_atoms = ref_vac.select_atoms(f"resname {res_ref}").residues[1].atoms
    dum_l.position = _first_atom_position(ref_res_atoms)

    ref_vac.atoms.write(dest_dir / "ref_vac.pdb")

    # update other_parts positions
    ref_other_parts = mda.Universe(dest_dir / "other_parts.pdb")
    ref_other_parts.atoms.positions = u_ref.atoms.positions[ref_vac.atoms.n_atoms :]
    ref_other_parts.atoms.write(dest_dir / "other_parts.pdb")

    alter_site_pdb = dest_dir / "alter_ligand_aligned_site.pdb"
    alter_solvent_pdb = dest_dir / "alter_ligand_aligned_solvent.pdb"
    alter_merged_pdb = dest_dir / "alter_ligand_aligned.pdb"

    if septop:
        u_alter_lig_pocket.atoms.write(alter_site_pdb.as_posix())
        u_alter_lig.atoms.write(alter_solvent_pdb.as_posix())
    else:
        # use reference ligand, steer alt ligand to the atom mapped position.
        rdmol_ref_work = Chem.Mol(rdmol_ref)
        ref_pos = u_lig.residues[0].atoms.positions
        rdmol_ref_work = set_mol_positions(rdmol_ref_work, ref_pos)

        _mol_ref_site = SmallMoleculeComponent.from_rdkit(rdmol_ref_work)
        _mol_alt_site = SmallMoleculeComponent.from_rdkit(Chem.Mol(rdmol_alt))
        rdmol_alt_site = align_mol_shape(_mol_alt_site, ref_mol=_mol_ref_site)._rdkit

        rdmol_alt_site = force_mapped_coords_and_minimize(
            rdmol_ref_work, rdmol_alt_site, atom_map_1to2=atomMap
        )
        # save mol_alt_aligned as PDB
        pdb_block_m = Chem.MolToPDBBlock(rdmol_alt_site)
        with alter_site_pdb.open("w") as f:
            f.write(pdb_block_m)

        ref_pos = u_lig.residues[1].atoms.positions
        rdmol_ref_work = set_mol_positions(rdmol_ref_work, ref_pos)

        _mol_ref_solvent = SmallMoleculeComponent.from_rdkit(rdmol_ref_work)
        _mol_alt_solvent = SmallMoleculeComponent.from_rdkit(Chem.Mol(rdmol_alt))
        rdmol_alt_solvent = align_mol_shape(
            _mol_alt_solvent, ref_mol=_mol_ref_solvent
        )._rdkit

        rdmol_alt_solvent = force_mapped_coords_and_minimize(
            rdmol_ref_work, rdmol_alt_solvent, atom_map_1to2=atomMap
        )

        # save mol_alt_aligned as PDB
        pdb_block_m = Chem.MolToPDBBlock(rdmol_alt_solvent)
        with alter_solvent_pdb.open("w") as f:
            f.write(pdb_block_m)

    u_alt_site = mda.Universe(alter_site_pdb.as_posix())
    u_alt_solvent = mda.Universe(alter_solvent_pdb.as_posix())
    u_alt = mda.Merge(u_alt_site.atoms, u_alt_solvent.atoms)
    u_alt.atoms.write(alter_merged_pdb.as_posix())

    if not used_prepared_mapping:
        try:
            with open(dest_dir / "mapping.pkl", "wb") as f:
                pickle.dump(atom_mapping_obj, f)
        except Exception:
            pass

        try:
            atom_mapping_obj.draw_to_file(fname=dest_dir / "mapping.png")
        except Exception:
            pass
    logger.debug(f"[simprep:x] simulation directory created → {dest_dir}")


@register_create_simulation("y")
@register_create_simulation("m")
@register_create_simulation("f")
@register_create_simulation("w")
def create_simulation_dir_lig(ctx: BuildContext) -> None:
    mol = ctx.residue_name
    ligand = ctx.ligand

    # paths
    sys_root = ctx.system_root
    build_dir = ctx.build_dir
    amber_dir = ctx.amber_dir
    dest_dir = ctx.equil_dir
    ff_dir = sys_root / "simulations" / ligand / "params"

    dest_dir.mkdir(parents=True, exist_ok=True)

    # link amber files
    _rel_symlink(amber_dir, dest_dir / "amber_files")

    # bring build outputs
    for p in build_dir.glob("vac_ligand*"):
        _copy_if_exists(p, dest_dir / p.name)

    for s, d in [
        (build_dir / f"{mol}.pdb", dest_dir / f"{mol}.pdb"),
        (build_dir / "dum.inpcrd", dest_dir / "dum.inpcrd"),
        (build_dir / "dum.prmtop", dest_dir / "dum.prmtop"),
    ]:
        _copy_if_exists(s, d)

    # Keep the pose-derived, residue-renamed PDB copied above.  The
    # parameterizer's PDB may still call the residue ``lig`` even though the
    # matching MOL2 unit has been renamed to ``mol``.
    for p in ff_dir.glob(f"{mol}.*"):
        if p.suffix.lower() == ".pdb":
            continue
        _copy_if_exists(p, dest_dir / p.name)
    for p in build_dir.glob("dum.*"):
        _copy_if_exists(p, dest_dir / p.name)

    # write build.pdb with dum atom + ligand
    # the position of the DUM atom is the first ligand atom
    u_lig = mda.Universe(dest_dir / f"{mol}.pdb")
    dum_position = _first_atom_position(u_lig.atoms)
    u_dum = mda.Universe.empty(
        1, n_residues=1, atom_resindex=[0], residue_segindex=[0], trajectory=True
    )
    u_dum.add_TopologyAttr("name", ["Pb"])
    u_dum.add_TopologyAttr("resname", ["DUM"])
    u_dum.atoms.positions = np.array([dum_position])
    with mda.Writer(dest_dir / "build.pdb", n_atoms=u_lig.atoms.n_atoms + 1) as W:
        W.write(u_dum)
        W.write(u_lig)

    if ctx.comp == "f":
        # Match the bound charge leg: charge annihilation uses two identical,
        # overlapping ligand topologies.  The solvent LJ leg needs one copy.
        _append_ligand_to_build(
            dest_dir / "build.pdb", dest_dir / f"{mol}.pdb", resname=mol
        )


# ---------------------- window copier ----------------------
def copy_simulation_dir(source: Path, dest: Path, sim: SimulationConfig) -> None:
    """Stage the files needed by one alchemical window.

    Large topology, coordinate, and structure inputs are immutable after the
    source window is built.  Hard-linking those files avoids copying several
    gigabytes per ligand while still producing self-contained paths that do
    not depend on relative symlinks.  Per-window restraint and ion metadata
    remain independent copies because later setup may rewrite them.

    Filesystems that do not support hard links (for example, when ``source``
    and ``dest`` are on different devices) transparently fall back to copies.
    """
    immutable = [
        "full.prmtop",
        "full.inpcrd",
        "full_merged.prmtop",
        "full.pdb",
        "vac.pdb",
        "vac_ligand.pdb",
        "vac.prmtop",
        "vac_ligand.prmtop",
        "fe-lig.pdb",
        "lig.mol2",
    ]
    copied = [
        "disang.rest",
        "cv.in",
        "co_alchemical_ion.json",
    ]
    if not hasattr(sim, "hmr"):
        raise AttributeError("SimulationConfig missing 'hmr'.")
    if sim.hmr == "yes":
        immutable.append("full.hmr.prmtop")

    dest.mkdir(parents=True, exist_ok=True)

    for name in [*immutable, *copied]:
        src = source / name
        if not src.exists():
            continue

        dst = dest / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()

        if name in copied:
            shutil.copy2(src, dst)
            continue

        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
