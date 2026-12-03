import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from batter._internal.ops import equil_profile as profile
from batter._internal.parmed_compat import import_parmed
from batter.config import load_run_config


@pytest.mark.parametrize("platform,extension", [("linux", "so"), ("darwin", "dylib")])
def test_profile_kernel_from_active_python_environment(tmp_path, monkeypatch, platform, extension):
    monkeypatch.setattr(profile.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(profile.sys, "platform", platform)
    assert profile._installed_plumed_kernel() is None
    library = tmp_path / "lib" / f"libplumedKernel.{extension}"
    library.parent.mkdir()
    library.touch()
    assert profile._installed_plumed_kernel() == library


@pytest.mark.parametrize(
    "mode,lipids,valid",
    [
        ("az_mdrun", "", True),
        ("az_mdrun", "lipid_mol: [POPC]", False),
        ("az_mdrun_amber_membrane", "", False),
        ("az_mdrun_amber_membrane", "lipid_mol: [POPC]", True),
    ],
)
def test_profile_binding_environment(tmp_path, mode, lipids, valid):
    (tmp_path / "lig.sdf").write_text("ligand")
    yaml = tmp_path / "config.yaml"
    yaml.write_text(
        f"protocol: md\nrun: {{output_folder: work}}\ncreate:\n"
        f"  system_name: sys\n  ligand_paths: {{LIG: lig.sdf}}\n  {lipids}\n"
        f"fe_sim: {{equilibration_profile: {mode}}}\n"
    )
    cfg = load_run_config(yaml)
    if valid:
        assert cfg.resolved_sim_config().equilibration_profile == mode
    else:
        with pytest.raises(ValueError, match="membrane"):
            cfg.resolved_sim_config()


def test_profile_uses_native_amber_torsions_and_releases_head_bias_before_pressure(tmp_path):
    # Construct a small Lipid21 head and cis chain using the native residue/atom names.
    pmd = import_parmed()
    structure = pmd.Structure()
    for i, (res, name, element) in enumerate(
        [
            ("PC", "P31", 15),
            ("PC", "C1", 6),
            ("PC", "C2", 6),
            ("PC", "C3", 6),
            ("PC", "O21", 8),
            ("OL", "C18", 6),
            ("OL", "C19", 6),
            ("OL", "C110", 6),
            ("OL", "C111", 6),
            ("OL", "H9", 1),
            ("OL", "H10", 1),
            ("CHL", "O1", 8),
            ("LIG", "C1", 6),
        ]
    ):
        atom = pmd.Atom(name=name, type=name, atomic_number=element, mass=element * 2.0)
        atom.atom_type = pmd.AtomType(name, i + 1, atom.mass, element)
        atom.atom_type.set_lj_params(0.1, 1.5)
        structure.add_atom(atom, res, ["PC", "OL", "CHL", "LIG"].index(res) + 1)
    for a, b in ((0, 1), (1, 2), (2, 3), (2, 4), (5, 6), (6, 7), (7, 8), (6, 9), (7, 10)):
        bond_type = pmd.BondType(100.0, 1.5)
        structure.bond_types.append(bond_type)
        structure.bonds.append(pmd.Bond(structure.atoms[a], structure.atoms[b], type=bond_type))
    structure.coordinates = np.arange(len(structure.atoms) * 3).reshape(-1, 3) / 3.0
    structure.box = [80.0, 80.0, 100.0, 90.0, 90.0, 90.0]
    structure.save(str(tmp_path / "full_merged.prmtop"))
    structure.save(str(tmp_path / "full.inpcrd"))
    sim = SimpleNamespace(
        lipid_mol=["POPC", "CHL1"],
        cation="Na+",
        anion="Cl-",
        dt=0.004,
        membrane_simulation=True,
        equilibration_profile="az_mdrun_amber_membrane",
        cut=9.0,
        temperature=300.0,
        gamma_ln=1.0,
        barostat=1,
    )
    profile.write_profile(SimpleNamespace(working_dir=tmp_path, sim=sim, residue_name="LIG"))
    plan = json.loads((tmp_path / profile.PLAN).read_text())
    assert plan["atoms"]["heads"] == [1, 12]
    assert plan["atoms"]["solute_heavy"] == [13]
    assert plan["atoms"]["torsions"] == [[[4, 2, 3, 5], -120.0], [[6, 7, 8, 9], 0.0]]
    assert [s["duration_ps"] for s in plan["stages"]] == [0, 100, 200, 1000, 1000]
    assert [s["head_k_kj_mol_nm2"] for s in plan["stages"]] == [0, 1000, 0, 0, 0]
    assert [s["torsion_k_kj_mol_rad2"] for s in plan["stages"]] == [1000, 1000, 400, 200, 0]
    minimization = (tmp_path / "mini.in").read_text()
    assert "ntc=1," in minimization and "ntf=1," in minimization
    for i in range(1, 5):
        dynamics = (tmp_path / f"profile-{i}.in").read_text()
        assert "ntc=2," in dynamics and "ntf=2," in dynamics
    for i in (2, 3, 4):
        deck = (tmp_path / f"profile-{i}.in").read_text()
        assert "plumed" not in deck
        assert "ntp=3, barostat=2" in deck and "csurften=3, gamma_ten=0." in deck
        if i < 4:
            dihedrals = (tmp_path / f"profile-{i}.rest").read_text()
            assert "r2=-120.0, r3=-120.0" in dihedrals and "r2=0.0, r3=0.0" in dihedrals
        else:
            assert "nmropt=0" in deck and "ntr=0" in deck
    (tmp_path / "mini2.rst7").write_bytes((tmp_path / "full.inpcrd").read_bytes())
    profile.write_head_restraints(tmp_path, 1)
    bias = (tmp_path / "profile-1.plumed").read_text()
    assert "ARG=d1.z AT=0 KAPPA=1000" in bias and "ARG=d12.z AT=0 KAPPA=1000" in bias


def test_sphingomyelin_trans_sphingosine_keeps_its_force_field_geometry():
    pmd = import_parmed()
    structure = pmd.Structure()
    for resname, name, element in (
        ("SPM", "P31", 15), ("SPM", "C1", 6),
        ("SA", "C12", 6), ("SA", "C13", 6), ("SA", "C14", 6),
        ("SA", "H2R", 1), ("SA", "H3R", 1),
    ):
        structure.add_atom(pmd.Atom(name=name, atomic_number=element), resname, 1 if resname == "SPM" else 2)
    for a, b in ((1, 2), (2, 3), (3, 4), (2, 5), (3, 6)):
        structure.bonds.append(pmd.Bond(structure.atoms[a], structure.atoms[b]))
    groups = profile._atom_groups(structure, "LIG", profile._lipid_names(["PSM"]), set())
    assert groups["heads"] == [1]
    assert groups["torsions"] == []


def test_final_minimum_requires_complete_finite_summary():
    from batter.utils.amber_controls import final_amber_minima

    header = "NSTEP ENERGY RMS GMAX NAME NUMBER\n"
    data = header + "500 -1.8E5 1.23E0 2.0E1 H2 9\n"
    with pytest.raises(ValueError, match="Missing final"):
        final_amber_minima(data)
    with pytest.raises(ValueError, match="Missing final"):
        final_amber_minima("FINAL RESULTS\n" + data + "FINAL RESULTS\n")
    with pytest.raises(ValueError, match="Invalid final"):
        final_amber_minima("FINAL RESULTS\n" + data.replace("1.23E0", "NaN"))
    assert final_amber_minima("FINAL RESULTS\n" + data)[0]["gmax_atom_number"] == 9


def test_named_minimum_rejects_high_gradient_despite_negative_energy(tmp_path):
    from batter._internal.ops.equil_profile import MIN_RMS, PLAN, minimum_result

    (tmp_path / PLAN).write_text(json.dumps({"version": 2, "minimization_rms_kcal_mol_angstrom": MIN_RMS}))
    (tmp_path / "mini2.out").write_text(
        "FINAL RESULTS\n NSTEP ENERGY RMS GMAX NAME NUMBER\n"
        "100 -2.6767E+05 3.2508E+00 4.9265E+02 H2 96929\n"
    )
    with pytest.raises(ValueError, match="Final RMS gradient"):
        minimum_result(tmp_path, "mini2", verify=False)
    assert not (tmp_path / "mini2.complete.json").exists()


def test_receptor_com_preparation_production_and_legacy():
    from io import StringIO
    from batter._internal.ops.restraints import _binding_receptor_com_force, _write_group_colvar_block

    ctx = SimpleNamespace(sim=SimpleNamespace(production_rec_com_force=0), extra={})
    output = StringIO()
    k = _binding_receptor_com_force(ctx, 10)
    assert not _write_group_colvar_block(output, anchor_atom="1", group_atoms=["20"],
                                         anchors=[0, 0, 3, 999], strengths=[k, k])
    assert output.getvalue() == ""
    ctx.extra["phase_name"] = "pre_prepare_fe"
    assert _binding_receptor_com_force(ctx, 10) == 10
    ctx.extra.clear()
    ctx.sim.production_rec_com_force = None
    assert _binding_receptor_com_force(ctx, 10) == 10
