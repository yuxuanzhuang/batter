"""Generate native Amber inputs for the staged system equilibration profile."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys

import numpy as np
from importlib.resources import files as package_files
from pathlib import Path

from batter._internal.parmed_compat import import_parmed
from batter.utils.slurm_templates import atomic_write_text

PLAN = "equilibration-profile.json"
RUN_ID = "equilibration-profile.started"
# az_mdrun uses 10 kJ/mol/nm for the RMS force component.
MIN_RMS = 10 / 41.84
WATER = {"WAT", "HOH", "SOL", "TIP3", "TIP3P", "TIP4P", "OPC", "SPC", "SPCE"}


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _existing_samples(work):
    return (work / "FINISHED").exists() or any(
        next(work.glob(pattern), None) is not None
        for pattern in ("mini*.rst7", "eqn*.rst7", "profile-*.rst7", "md-[0-9]*.out")
    )


def _lipid_names(declared):
    """Map whole CHARMM lipids to the separate head/tail residues used by LEaP."""
    names = {v.upper() for v in declared}
    native = set(names)
    with package_files("batter.data").joinpath("charmmlipid2amber.csv").open() as table:
        next(table)
        for row in csv.DictReader(table):
            if row["residue"] in names:
                native.add(row["replace"].split()[-1])
    return native


def _atom_groups(parm, ligand, lipid_names, salts):
    groups = {key: [] for key in ("solute_heavy", "ca", "ligand_heavy", "heads", "torsions")}
    for residue in parm.residues:
        name = residue.name.upper()
        atoms = {a.name: a for a in residue.atoms}
        if name in lipid_names:
            # LEaP's split Lipid21 PC residue swaps C1 and C3 relative to
            # the intact CHARMM lipid naming convention.
            intact = "P" in atoms
            chiral = ("C1", "C3", "C2", "O21") if intact else ("C3", "C1", "C2", "O21")
            head = next((a for a in residue.atoms if a.atomic_number == 15), None)
            if name in {"CHL", "CHL1"}:
                head = atoms.get("O1" if name == "CHL" else "O3")
            if head is not None:
                groups["heads"].append(head.idx + 1)
            glycerol = all(a in atoms for a in chiral)
            if glycerol:
                groups["torsions"].append(([atoms[a].idx + 1 for a in chiral], -120.0))
            # Whole glycerophospholipids contain their own acyl chains. In
            # Lipid21 those chains are separate residues. The sphingosine SA
            # fragment also contains CH=CH, but its native double bond is trans.
            if glycerol or name in {"OL", "LEO", "AR", "DHA"}:
                alkene = {
                    atom
                    for atom in residue.atoms
                    if atom.atomic_number == 6
                    and sorted(n.atomic_number for n in atom.bond_partners) == [1, 6, 6]
                }
                for b in sorted(alkene, key=lambda v: v.idx):
                    for c in b.bond_partners:
                        if c in alkene and b.idx < c.idx:
                            a = next(
                                n for n in b.bond_partners if n is not c and n.atomic_number == 6
                            )
                            d = next(
                                n for n in c.bond_partners if n is not b and n.atomic_number == 6
                            )
                            groups["torsions"].append(([v.idx + 1 for v in (a, b, c, d)], 0.0))
            continue
        if (
            name in WATER
            or name == "DUM"
            or (name in salts and len(atoms) == 1 and name != ligand.upper())
        ):
            continue
        heavy = [a.idx + 1 for a in residue.atoms if a.atomic_number > 1]
        groups["solute_heavy"].extend(heavy)
        if name == ligand.upper():
            groups["ligand_heavy"].extend(heavy)
        elif {"N", "CA", "C"} <= atoms.keys() and atoms["CA"].atomic_number == 6:
            groups["ca"].append(atoms["CA"].idx + 1)
    return groups


def _torsion_text(torsions, k):
    # Amber's quadratic coefficient has no 1/2 and is in kcal/mol/radian².
    force = k / (2 * 4.184)
    lines = [
        f"&rst iat={','.join(map(str, atoms))}, r1={angle-180}, r2={angle}, "
        f"r3={angle}, r4={angle+180}, rk2={force:.12g}, rk3={force:.12g}, /\n"
        for atoms, angle in torsions
    ]
    return "".join(lines)


def write_profile(ctx):
    """Write the stage decks and report whether residue 1 is the BATTER dummy frame."""
    from batter._internal.ops.sim_files import _legacy_positional_group_lines

    work = Path(ctx.working_dir)
    sim = ctx.sim
    profile = sim.equilibration_profile
    if (profile == "az_mdrun_amber_membrane") != bool(sim.membrane_simulation):
        raise ValueError(
            "Use az_mdrun for soluble systems and az_mdrun_amber_membrane for the "
            "membrane schedule with lipid-head restraints limited to NVT."
        )
    if not (work / RUN_ID).exists() and _existing_samples(work):
        raise ValueError(
            "Existing unversioned equilibration cannot be replaced by the az_mdrun profile."
        )
    # Exact deck identity allows an already started, version-1 preparation to resume.
    legacy = (work / RUN_ID).exists() and json.loads((work / PLAN).read_text())["version"] == 1
    topology = work / "full_merged.prmtop"
    coordinates = work / "full.inpcrd"
    parm = import_parmed().load_file(str(topology))
    lipids = _lipid_names(sim.lipid_mol)
    salts = {str(v).upper() for v in (sim.cation, sim.anion)}
    groups = _atom_groups(parm, ctx.residue_name, lipids, salts)
    membrane = bool(sim.membrane_simulation)
    if membrane and not groups["heads"]:
        raise ValueError(
            "No lipid phosphorus or sterol head oxygen was found for membrane equilibration."
        )
    # Keep native masses and use a conservative preparation time step even if
    # production requests HMR and 4 fs. Every stage has an exact duration.
    maximum_dt = min(float(sim.dt), 0.002)
    if not 0 < maximum_dt <= 0.002:
        raise ValueError("An az_mdrun equilibration time step must be positive.")
    dt = 100.0 / math.ceil(100.0 / maximum_dt)
    durations = [0, 100, 200, 1000 if membrane else 500, 1000 if membrane else 500]
    tiers = [
        groups["solute_heavy"],
        groups["solute_heavy"],
        groups["ca"] + groups["ligand_heavy"],
        groups["ca"] + groups["ligand_heavy"],
        groups["ca"],
    ]
    stages = []
    files = {}
    for i, duration in enumerate(durations):
        tag = "mini" if i == 0 else str(i)
        steps = round(duration / dt)
        # V = 1/2 k r² in az_mdrun and V = restraint_wt r² in Amber.
        weight = [5.0, 5.0, 2.5, 1.0, 0.25][i]
        torsion_k = [1000.0, 1000.0, 400.0, 200.0, 0.0][i] if membrane else 0
        # Amber volume trials evaluate native forces. Release the external
        # head bias before pressure coupling, retaining native &rst torsions.
        head_k = 1000.0 if membrane and i == 1 else 0.0
        # Newly packed hydrogens must be free to move along their bonds in
        # minimization. Dynamics uses SHAKE and omits the corresponding forces.
        bond_control = 1 if i == 0 else 2
        controls = [
            f"  ntf={bond_control},", f"  ntc={bond_control},",
            f"  cut={sim.cut},", "  iwrap=0,", "  ntxo=2,",
        ]
        if i == 0:
            minimizer = "maxcyc=2000" if legacy else f"maxcyc=5000, drms={MIN_RMS:.9f}"
            controls.append(f"  imin=1, {minimizer}, ncyc=500, ntpr=50, ntb=1,")
        else:
            controls += [
                f"  ntx={1 if i == 1 else 5}, irest={0 if i == 1 else 1},",
                f"  nstlim={steps}, dt={dt}, temp0={sim.temperature}, tempi={sim.temperature},",
                f"  ntt=3, gamma_ln={sim.gamma_ln}, ig=-1,",
                f"  ntpr={min(steps,1000)}, ntwx={min(steps,1000)}, ntwr={steps}, ioutfm=1,",
                (
                    "  ntb=1, ntp=0,"
                    if i == 1
                    else f"  ntb=2, ntp={3 if membrane else 1}, barostat=2, pres0=1.0,"
                ),
            ]
        if membrane and i > 1:
            controls.append("  csurften=3, gamma_ten=0.0,")
        restfile = None
        if groups["torsions"] and torsion_k:
            restfile = f"profile-{tag}.rest"
            files[restfile] = _torsion_text(groups["torsions"], torsion_k)
            controls.append("  nmropt=1,")
        else:
            controls.append("  nmropt=0,")
        if head_k:
            controls.append(f"  plumed=1, plumedfile='profile-{i}.plumed',")
        controls.append(f"  ntr={int(bool(tiers[i]))},")
        lines = [f"Staged equilibration {tag}", "&cntrl", *controls, "/"]
        if restfile:
            lines += ["&wt type='END' /", f"DISANG={restfile}", "LISTOUT=POUT"]
        if tiers[i]:
            lines += _legacy_positional_group_lines(
                "Staged solute positional restraints", weight, tiers[i]
            ) + ["END"]
        name = "mini.in" if i == 0 else f"profile-{i}.in"
        files[name] = "\n".join(lines) + "\n"
        stages.append(
            dict(
                stage=tag,
                duration_ps=duration,
                steps=steps,
                amber_weight=weight,
                head_k_kj_mol_nm2=head_k,
                torsion_k_kj_mol_rad2=torsion_k,
            )
        )
    plan = dict(
        profile=profile,
        version=1 if legacy else 2,
        atom_count=len(parm.atoms),
        membrane=membrane,
        stages=stages,
        timestep_ps=dt,
        atoms=groups,
        decks={k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()},
        topology_sha256=_digest(topology),
        coordinates_sha256=_digest(coordinates),
    )
    if not legacy:
        plan["minimization_rms_kcal_mol_angstrom"] = MIN_RMS
    text = json.dumps(plan, sort_keys=True, indent=2) + "\n"
    previous = work / RUN_ID
    if (
        previous.exists()
        and previous.read_text().strip() != hashlib.sha256(text.encode()).hexdigest()
    ):
        raise ValueError(
            "Equilibration profile changed after sampling began. Use a fresh execution."
        )
    for name, deck in files.items():
        atomic_write_text(work / name, deck)
    atomic_write_text(work / PLAN, text)
    return str(parm.residues[0].name).upper() == "DUM"


def write_head_restraints(work, stage):
    plan = json.loads((work / PLAN).read_text())
    k = plan["stages"][stage]["head_k_kj_mol_nm2"]
    if not k:
        return
    # The shared reference for all MD stages is the post-minimization cell
    # and coordinates. Recreate inputs from this immutable restart on resume.
    restart = import_parmed().amber.Rst7.open(str(work / "mini2.rst7"))
    coords = restart.coordinates.reshape(-1, 3)
    lines = ["UNITS LENGTH=nm ENERGY=kj/mol"]
    for atom in plan["atoms"]["heads"]:
        x, y, z = coords[atom - 1] / 10
        lines += [
            f"p{atom}: FIXEDATOM AT={x:.10f},{y:.10f},{z:.10f}",
            f"d{atom}: DISTANCE ATOMS=p{atom},{atom} COMPONENTS",
            f"b{atom}: RESTRAINT ARG=d{atom}.z AT=0 KAPPA={k}",
        ]
    first = plan["atoms"]["heads"][0]
    lines.append(f"PRINT ARG=b{first}.bias STRIDE=1000 FILE=profile-{stage}-head-bias.dat")
    atomic_write_text(work / f"profile-{stage}.plumed", "\n".join(lines) + "\n")


def _installed_plumed_kernel():
    extension = "dylib" if sys.platform == "darwin" else "so"
    candidate = Path(sys.prefix) / "lib" / f"libplumedKernel.{extension}"
    return candidate if candidate.is_file() else None


def check_identity(work, profile):
    marker = work / RUN_ID
    if profile == "batter":
        if marker.exists() or (work / PLAN).exists():
            raise ValueError(
                "This system was prepared with az_mdrun equilibration. Use a fresh execution."
            )
        return
    plan = json.loads((work / PLAN).read_text())
    if plan["profile"] != profile:
        raise ValueError("Equilibration launcher and prepared profile disagree.")
    inputs = {
        **plan["decks"],
        "full.inpcrd": plan["coordinates_sha256"],
        "full_merged.prmtop": plan["topology_sha256"],
    }
    for name, expected in inputs.items():
        if _digest(work / name) != expected:
            raise ValueError(f"Equilibration input {name} differs from the sealed profile.")
    digest = _digest(work / PLAN)
    if marker.exists():
        if marker.read_text().strip() != digest:
            raise ValueError(
                "Staged equilibration differs from the sampled protocol. Use a fresh execution."
            )
    elif _existing_samples(work):
        raise ValueError(
            "Existing unversioned equilibration restarts cannot be resumed with az_mdrun."
        )
    else:
        atomic_write_text(marker, digest + "\n")


def final_minimum(mdout):
    """Read the last Amber minimization summary, excluding intermediate printouts."""
    _, marker, final = mdout.rpartition("FINAL RESULTS")
    if not marker:
        raise ValueError("Missing final Amber minimization summary.")
    match = re.search(
        r"^\s*NSTEP\s+ENERGY\s+RMS\s+GMAX\s+NAME\s+NUMBER\s*\n"
        r"\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s*$",
        final, re.MULTILINE,
    )
    if match is None:
        raise ValueError("Missing final Amber minimization summary.")
    steps, potential, rms, gmax, name, index = match.groups()
    energy, rms, gmax = (float(v.replace("D", "E")) for v in (potential, rms, gmax))
    if not all(math.isfinite(v) for v in (energy, rms, gmax)) or min(rms, gmax) < 0:
        raise ValueError("Invalid final energy or gradient in Amber minimization.")
    return dict(steps=int(steps), energy_kcal_mol=energy, rms_kcal_mol_angstrom=rms,
                gmax_kcal_mol_angstrom=gmax, gmax_atom=name, gmax_atom_number=int(index))


def minimum_result(work, stem, *, verify):
    plan = json.loads((work / PLAN).read_text())
    if plan["version"] == 1:
        return
    path = work / f"{stem}.rst7"
    mdout = work / f"{stem}.out"
    result = final_minimum(mdout.read_text())
    limit = plan["minimization_rms_kcal_mol_angstrom"]
    # Amber prints the RMS in E format with four digits after the decimal point.
    if result["rms_kcal_mol_angstrom"] > limit + 0.5 * 10 ** (math.floor(math.log10(limit)) - 4):
        raise ValueError(f"Final RMS gradient {result['rms_kcal_mol_angstrom']:g} exceeds "
                         f"{limit:g} kcal/mol/angstrom.")
    rst = import_parmed().amber.Rst7.open(str(path))
    if (rst.natom != plan["atom_count"] or rst.box is None or
            not np.isfinite(rst.coordinates).all() or not np.isfinite(rst.box).all()):
        raise ValueError("Invalid minimized periodic restart.")
    result.update(topology_sha256=plan["topology_sha256"], restart_sha256=_digest(path),
                  mdout_sha256=_digest(mdout), rms_limit_kcal_mol_angstrom=limit)
    marker = work / f"{stem}.complete.json"
    if verify:
        if json.loads(marker.read_text()) != result:
            raise ValueError("Minimization restart or Amber output changed since acceptance.")
    else:
        atomic_write_text(marker, json.dumps(result, sort_keys=True, indent=2) + "\n")


def stage_result(work, index, *, verify):
    """Seal a complete Amber stage to the preceding restart; retries validate the chain."""
    plan = json.loads((work / PLAN).read_text())
    previous = work / ("mini2.rst7" if index == 1 else f"profile-{index - 1}.rst7")
    path = work / f"profile-{index}.rst7"
    marker = work / f"profile-{index}.complete.json"
    if verify and not marker.exists():
        raise ValueError(f"Staged equilibration {index} has no completed restart record.")
    expected = sum(s["duration_ps"] for s in plan["stages"][: index + 1])
    restart = import_parmed().amber.Rst7.open(str(path))
    if (
        restart.natom != plan["atom_count"]
        or not restart.hasvels
        or restart.box is None
        or not all(np.isfinite(v).all() for v in (restart.coordinates, restart.vels, restart.box))
        or not math.isclose(float(restart.time), expected, abs_tol=plan["timestep_ps"] * 0.5)
    ):
        raise ValueError(
            f"Stage {index} requires velocities, a periodic cell and an endpoint at {expected:g} ps."
        )
    if plan["stages"][index]["head_k_kj_mol_nm2"]:
        bias = work / f"profile-{index}-head-bias.dat"
        with bias.open() as stream:
            samples = [row.split() for row in stream if row.strip() and not row.startswith("#")]
            if not samples or not all(
                len(row) == 2 and all(math.isfinite(float(v)) for v in row) for row in samples
            ):
                raise ValueError(f"Missing executed lipid head bias for stage {index}.")
    evidence = {
        "input_sha256": _digest(previous),
        "restart_sha256": _digest(path),
        "time_ps": restart.time,
    }
    if verify:
        if json.loads(marker.read_text()) != evidence:
            raise ValueError(f"Staged equilibration {index} restart chain changed.")
    else:
        atomic_write_text(marker, json.dumps(evidence, sort_keys=True) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "identity":
        check_identity(Path.cwd(), sys.argv[2])
    elif sys.argv[1] in {"seal-min", "verify-min"}:
        minimum_result(Path.cwd(), sys.argv[2], verify=sys.argv[1] == "verify-min")
    elif sys.argv[1] == "heads":
        write_head_restraints(Path.cwd(), int(sys.argv[2]))
        kernel = _installed_plumed_kernel()
        if kernel is not None:
            print(kernel)
    elif sys.argv[1] in {"verify", "complete"}:
        stage_result(Path.cwd(), int(sys.argv[2]), verify=sys.argv[1] == "verify")
    else:
        raise SystemExit("Expected identity, heads, verify or complete.")
