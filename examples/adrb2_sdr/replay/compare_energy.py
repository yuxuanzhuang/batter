"""Compare an unrestrained physical Amber system in sander and OpenMM on identical coordinates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
from openmm.app.internal.unitcell import computePeriodicBoxVectors
import parmed
import sander


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", required=True, type=float, help="Amber Ewald coefficient in inverse angstroms")
    parser.add_argument("--mesh", required=True, type=int, nargs=3)
    opt = parser.parse_args()
    restart = parmed.amber.Rst7.open(str(opt.coordinates))
    coords = restart.coordinates.reshape(-1, 3)
    box = restart.box.tolist()
    options = sander.pme_input()
    options.cut = 9.0
    options.ntc = options.ntf = 1
    with sander.setup(str(opt.topology), coords, box, options):
        terms, amber_force = sander.energy_forces(as_numpy=True)
    amber_force = amber_force.reshape(-1, 3)
    amber_terms = {k: float(getattr(terms, k)) for k in dir(terms)
                   if not k.startswith("_") and isinstance(getattr(terms, k), (int, float))}
    topology = app.AmberPrmtopFile(str(opt.topology))
    system = topology.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
                                   constraints=None, rigidWater=False, removeCMMotion=False,
                                   flexibleConstraints=True)
    coulomb14 = 0.0
    for i, force in enumerate(system.getForces()):
        force.setForceGroup(i)
        if isinstance(force, mm.NonbondedForce):
            force.setPMEParameters(opt.alpha * 10, *opt.mesh)
            # Measure the Coulomb convention using isolated 1-4 electrostatics
            # (excluded from the PME sum). Use the actual OpenMM exceptions.
            for n in range(force.getNumExceptions()):
                a, b, qprod, _, _ = force.getExceptionParameters(n)
                q = qprod.value_in_unit(unit.elementary_charge**2)
                if q:
                    r_angstrom = np.linalg.norm(coords[a] - coords[b])
                    coulomb14 += (138.93545764438198 * 10 / 4.184) * q / r_angstrom
    vectors = computePeriodicBoxVectors(*(v * unit.angstrom for v in box[:3]),
                                        *(v * unit.degree for v in box[3:]))
    platform = mm.Platform.getPlatformByName("CPU")
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform, {"Threads": "3"})
    context.setPeriodicBoxVectors(*vectors)
    context.setPositions(coords * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    kcal = unit.kilocalorie_per_mole
    omm_e = state.getPotentialEnergy().value_in_unit(kcal)
    omm_f = state.getForces(asNumpy=True).value_in_unit(kcal / unit.angstrom)
    diff = omm_f - amber_force
    norms = np.linalg.norm(diff, axis=1)
    largest = int(norms.argmax())
    omm_groups = {f.getName(): context.getState(getEnergy=True, groups={i}).getPotentialEnergy().value_in_unit(kcal)
                  for i, f in enumerate(system.getForces())}
    coulomb_ratio = coulomb14 / terms.elec_14
    expected_coulomb_offset = (coulomb_ratio - 1.0) * (terms.elec + terms.elec_14)
    report = dict(openmm_14_electrostatic_kcal_mol=coulomb14,
                  measured_14_electrostatic_ratio=coulomb_ratio,
                  predicted_coulomb_convention_offset_kcal_mol=expected_coulomb_offset,
                  residual_after_coulomb_convention_kcal_mol=omm_e - terms.tot - expected_coulomb_offset,
                  topology_sha256=digest(opt.topology), coordinates_sha256=digest(opt.coordinates),
                  coordinates=opt.coordinates.name, atoms=len(coords), openmm_version=mm.__version__,
                  pme_alpha_per_angstrom=opt.alpha, mesh=opt.mesh, cutoff_angstrom=9.0,
                  amber_energy_kcal_mol=terms.tot, openmm_energy_kcal_mol=omm_e,
                  energy_delta_kcal_mol=omm_e - terms.tot, amber_terms_kcal_mol=amber_terms,
                  openmm_terms_kcal_mol=omm_groups,
                  amber_force_component_rms_kcal_mol_A=float(np.sqrt(np.mean(amber_force**2))),
                  force_difference_component_rms_kcal_mol_A=float(np.sqrt(np.mean(diff**2))),
                  force_difference_max_norm_kcal_mol_A=float(norms[largest]),
                  force_difference_max_atom_one_based=largest + 1)
    opt.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
