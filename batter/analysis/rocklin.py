"""Rocklin finite-size corrections for charging a ligand in aqueous solution."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import MDAnalysis as mda
import numpy as np
from loguru import logger

from batter.utils.amber_controls import amber_positional_controls


_WATERS = {"WAT", "HOH", "SOL", "TIP3", "TIP3P", "TIP4P", "OPC", "SPC", "SPCE"}


def _integer_charge(value, label):
    if not np.isfinite(value) or abs(value - round(value)) > 0.005:
        raise ValueError(f"Rocklin {label} charge is not integral: {value} e")
    return int(round(value))


def _box_lengths(box, angles):
    lengths = np.asarray(box, dtype=float)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or min(lengths) <= 0:
        raise ValueError(f"Rocklin requires positive periodic box lengths, got {box}")
    if not np.allclose(angles, [90, 90, 90], atol=1e-3, rtol=0):
        raise ValueError(f"Rocklin requires an orthorhombic cell, got angles {angles}")
    return lengths


def _write_pqr(path, atoms, positions, charges, radii):
    with path.open("w") as stream:
        for number, (atom, pos, charge, radius) in enumerate(
            zip(atoms, positions, charges, radii), 1
        ):
            x, y, z = pos
            stream.write(
                f"ATOM {number} {atom.name} {atom.resname} {atom.resindex + 1} "
                f"{x:.5f} {y:.5f} {z:.5f} {charge:.8f} {radius:.6f}\n"
            )


def run_rocklin_correction(
    universe, mol_name, box, lig_netq, other_netq, temp, water_model
):
    """Return the correction to aqueous ligand charging in kcal/mol."""
    if _is_membrane(
        r.resname for r in universe.residues if r.resname.upper() != mol_name.upper()
    ):
        raise ValueError("Rocklin correction is unsupported for membrane simulations.")
    topology_path = Path(str(universe.filename or ""))
    radii = (
        _amber_radii(topology_path)
        if topology_path.suffix.lower() in {".prmtop", ".parm7"}
        else None
    )
    return _charging_data(
        universe, mol_name, box, lig_netq, other_netq, temp, water_model, radii=radii
    )["charging_kcal_mol"]


def _amber_radii(path):
    import parmed

    topology = parmed.load_file(str(path))
    return np.asarray([a.sigma / 2 if a.epsilon > 0 else 0.0 for a in topology.atoms])


def _charging_data(
    universe,
    mol_name,
    box,
    lig_netq,
    other_netq,
    temp,
    water_model,
    *,
    radii=None,
    ligand_resindex=None,
    omit_resindices=(),
    mobile_ions=("Na+", "Cl-"),
):
    """Return the charging correction in kcal/mol for one physical endpoint.

    Atom radii are in Å. The BATTER caller supplies Amber Lennard-Jones sigma/2.
    The topology retains mobile counterions in the physical box charge and
    omits them from the continuum Poisson–Boltzmann solute (Rocklin et al.,
    JCP 139, 184103, 2013, sections II D and III B).
    """
    import quantities as pq
    import rocklinc

    water_types = {"TIP3P": rocklinc.waters.TIP3P, "TIP4P": rocklinc.waters.TIP4P}
    if water_model.upper() not in water_types:
        raise ValueError(
            f"rocklinc has no dielectric and quadrupole parameters for {water_model!r}; "
            "supported models are TIP3P and original TIP4P."
        )
    apbs = shutil.which(os.environ.get("APBS") or "apbs")
    if not apbs:
        raise RuntimeError(
            "APBS executable unavailable. Install apbs or set APBS to its executable path."
        )
    atoms = universe.atoms
    lengths = _box_lengths(box, universe.dimensions[3:])
    resnames = np.char.upper(atoms.resnames.astype(str))
    ligand = (
        (resnames == mol_name.upper())
        if ligand_resindex is None
        else (atoms.resindices == ligand_resindex)
    )
    if not ligand.any() or len(set(atoms.resindices[ligand])) != 1:
        raise ValueError(
            f"Rocklin requires one explicitly identified physical ligand {mol_name!r}."
        )
    water = np.isin(resnames, list(_WATERS)) & ~ligand
    ns = len(set(atoms.resindices[water]))
    charges = atoms.charges
    if ns:
        expected = (
            [-0.834, 0.417, 0.417]
            if water_model.upper() == "TIP3P"
            else [-1.04, 0.0, 0.52, 0.52]
        )
        water_indices = atoms.resindices[water]
        # Verify the charges of every model site. Amber water residues have uniform
        # size and contiguous atoms, including four-site waters' massless sites.
        if len(water_indices) != ns * len(expected) or not np.all(
            np.bincount(water_indices)[np.unique(water_indices)] == len(expected)
        ):
            raise ValueError(
                f"Topology water site count differs from requested {water_model}."
            )
        site_charges = np.sort(charges[water].reshape(ns, len(expected)), axis=1)
        if not np.allclose(site_charges, expected, atol=1e-4, rtol=0):
            raise ValueError(
                f"Topology water charges differ from requested {water_model}."
            )
    # DUM atoms are BATTER's positional reference sites, outside the physical solute.
    counts = np.bincount(atoms.resindices)
    mobile_names = {str(name).strip().upper().strip("+-") for name in mobile_ions}
    # Keep standalone structural cofactors (for example Fe) in the PB cavity.
    salt = np.isin(np.char.strip(resnames, "+-"), list(mobile_names))
    ions = salt & (counts[atoms.resindices] == 1) & (np.abs(charges) > 1e-6) & ~ligand
    solute = ~(
        water
        | ions
        | np.isin(atoms.resindices, omit_resindices)
        | ((resnames == "DUM") & ~ligand)
    )
    selected = atoms[solute]
    atom_radii = np.asarray(atoms.radii if radii is None else radii)[solute]
    if (
        not np.isfinite(atom_radii).all()
        or (atom_radii < 0).any()
        or not (atom_radii[ligand[solute]] > 0).any()
    ):
        raise ValueError("Invalid Lennard-Jones cavity radii for the Rocklin endpoint.")
    # First bring the ligand together even when it straddles the primary box.
    anchor = atoms.positions[ligand][0]
    displacement = atoms.positions[ligand] - anchor
    centre = anchor + np.mean(
        displacement - lengths * np.rint(displacement / lengths), axis=0
    )
    xyz = selected.positions - centre
    xyz -= lengths * np.rint(xyz / lengths)
    lig = ligand[solute]
    q = charges[solute]
    rc = rocklinc.RocklinCorrection(
        lengths, lig_netq, other_netq, temp, water_types[water_model.upper()]
    )
    with tempfile.TemporaryDirectory(prefix="batter-rocklin-") as folder:
        folder = Path(folder)
        _write_pqr(
            folder / "prot_only.pqr", selected, xyz, np.where(lig, 0, q), atom_radii
        )
        _write_pqr(
            folder / "lig_in_prot.pqr", selected, xyz, np.where(lig, q, 0), atom_radii
        )
        _write_pqr(
            folder / "lig_only.pqr", selected[lig], xyz[lig], q[lig], atom_radii[lig]
        )
        rc.set_APBS_input(ns, qP=q[~lig].sum(), apbs_in=folder / "apbs.in")
        proc = subprocess.run(
            [apbs, "apbs.in"],
            cwd=folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        if proc.returncode:
            raise RuntimeError(f"APBS exited {proc.returncode}: {proc.stdout[-2000:]}")

        def grid(name):
            for suffix in (".dx", "-PE0.dx"):
                path = folder / (name + suffix)
                if path.is_file() and path.stat().st_size:
                    return str(path)
            raise RuntimeError(
                f"APBS did not write the {name} grid: {proc.stdout[-2000:]}"
            )

        rc.read_APBS(
            ligand_RIP_het=grid("ligand_RIP_het"),
            ligand_RIP_hom=grid("ligand_RIP_hom"),
            protein_RIP_het=grid("protein_RIP_het"),
            IP=None if np.any(np.abs(q[~lig]) > 1e-9) else 0,
        )
        value = float(rc.compute().rescale(pq.cal / pq.mol).item()) / 1000
        if not np.isfinite(value):
            raise ValueError(
                "Rocklin produced a nonfinite charging correction; inspect the endpoint and PB grid."
            )
        return {
            "charging_kcal_mol": value,
            "water_molecules": ns,
            "pb_other_charge_e": float(q[~lig].sum()),
            "mobile_ion_resnames": sorted(set(resnames[ions])),
            "requested_grid_points": [257, 257, 257],
            "rocklinc_terms": list(rc.output),
        }


def _is_membrane(resnames):
    from batter._internal.ops.helpers import _known_amber_lipid_fragment_patterns

    # CHARMM whole lipids and the corresponding consecutive Amber head/tail fragments.
    names = tuple(str(name).upper() for name in resnames)
    residues = set(names)
    if residues.intersection({"CHL1", "CHL", "CHOL"}):
        return True
    for source, fragments in _known_amber_lipid_fragment_patterns():
        if source in residues:
            return True
        if set(fragments).issubset(residues) and any(
            names[i : i + len(fragments)] == fragments
            for i in range(len(names) - len(fragments) + 1)
        ):
            return True
    return False


def _validate_charge_masks(component_dir, physical_resid, second_resid):
    expected = (
        f":{physical_resid}",
        f":{second_resid}" if second_resid is not None else "",
    )
    for path in component_dir.glob("*/co_alchemical_ion.json"):
        manifest = json.loads(path.read_text())
        if manifest.get("required") or manifest.get("selected_atom_indices"):
            raise ValueError(
                f"Cannot apply a ligand charging correction to co-alchemical ions in {path}."
            )
    found = False
    for window in sorted(component_dir.iterdir()):
        if not window.is_dir() or not re.fullmatch(
            rf"{component_dir.name}\d+", window.name
        ):
            continue
        paths = sorted(
            set(window.glob("md-[0-9]*.out")) | set(window.glob("mdin-[0-9]*.out"))
        )
        if not paths:
            paths = [
                p
                for p in [window / "mdin-template", *window.glob("mdin-[0-9]*")]
                if p.is_file()
                and (
                    p.name == "mdin-template"
                    or re.fullmatch(r"mdin-\d+(?:\.in)?", p.name)
                )
            ]
        for path in paths:
            fields = amber_positional_controls(path)
            masks = (fields.get("timask1"), fields.get("timask2", ""))
            if masks[0] is None:
                raise ValueError(
                    f"Missing executed TI mask in {path}; cannot establish a ligand-only transformation."
                )
            if masks != expected:
                raise ValueError(
                    f"Rocklin expected ligand-only TI masks {expected}, found {masks} in {path}; "
                    "co-alchemical ions and other transformations require a different treatment."
                )
            if second_resid is not None and fields.get("crgmask") != expected[1]:
                raise ValueError(
                    f"Expected charge-masked second ligand copy {expected[1]} in {path}."
                )
            found = True
    if not found:
        raise ValueError(
            f"No production TI masks establish the charge-changing transformation in {component_dir}."
        )


def component_charging_correction(
    fe_root, comp, mol, temperature, water_model, *, mobile_ions=("Na+", "Cl-")
):
    """Reconstruct the fully charged physical endpoint of a BATTER DD charge leg."""
    component_dir = Path(fe_root) / comp
    seed = component_dir / f"{comp}-1"
    universe = mda.Universe(str(seed / "full.prmtop"))
    if _is_membrane(
        [r.resname for r in universe.residues if r.resname.upper() != mol.upper()]
    ):
        raise ValueError(
            f"Rocklin correction is unsupported for membrane simulations: lipid residues in {seed}."
        )
    copies = [r for r in universe.residues if r.resname.upper() == mol.upper()]
    expected = 2 if comp in {"e", "f"} else 1
    if len(copies) != expected:
        raise ValueError(
            f"Rocklin component {comp} requires {expected} ligand residue(s) {mol!r}, "
            f"found {len(copies)}. Charge-conserving transfer protocols do not use this correction."
        )
    physical = copies[0]
    ligand_charge = _integer_charge(physical.atoms.charges.sum(), "ligand")
    if expected == 2 and (
        not np.array_equal(physical.atoms.names, copies[1].atoms.names)
        or not np.allclose(physical.atoms.charges, copies[1].atoms.charges, atol=1e-5)
    ):
        raise ValueError(
            f"Traditional DD component {comp} lacks equivalent underlying ligand copies."
        )
    if not ligand_charge:
        return {"ligand_charge_e": 0, "charging_kcal_mol": 0.0}
    omit = [r.ix for r in copies[1:]]
    _validate_charge_masks(
        component_dir, physical.ix + 1, copies[1].ix + 1 if omit else None
    )
    universe.load_new(str(seed / "eq_output.pdb"))
    if universe.dimensions is None:
        raise ValueError(f"No periodic box in {seed / 'eq_output.pdb'}")
    lengths = _box_lengths(universe.dimensions[:3], universe.dimensions[3:])
    cubic = np.allclose(lengths, lengths[0], rtol=0, atol=0.002)
    if not cubic:
        logger.warning(
            "Rocklin {} rectangular box {} Å uses cubic lattice constants at equivalent volume.",
            comp,
            lengths,
        )
    other = ~np.isin(universe.atoms.resindices, [r.ix for r in copies])
    other_charge = _integer_charge(
        universe.atoms.charges[other].sum(), "remaining system"
    )
    if not set(str(name).upper() for name in universe.residues.resnames).intersection(
        _WATERS
    ):
        raise ValueError(
            f"No recognized explicit water in aqueous Rocklin component {comp}."
        )
    data = _charging_data(
        universe,
        mol,
        lengths,
        ligand_charge,
        other_charge,
        temperature,
        water_model,
        radii=_amber_radii(seed / "full.prmtop"),
        ligand_resindex=physical.ix,
        omit_resindices=omit,
        mobile_ions=mobile_ions,
    )
    return {
        **data,
        "ligand_charge_e": ligand_charge,
        "other_charge_e": other_charge,
        "box_angstrom": lengths.tolist(),
        "cubic_lattice_approximation": not bool(cubic),
        "water_model": water_model.upper(),
        "snapshot": str(Path(comp) / seed.name / "eq_output.pdb"),
    }
