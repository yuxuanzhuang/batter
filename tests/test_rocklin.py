import json
from pathlib import Path
import shutil

import MDAnalysis as mda
import numpy as np
import pytest

from batter.analysis import analysis, rocklin


def _universe():
    # The physical ligand and its coincident dummy copy, a counterion,
    # a BATTER reference site, a protein and two Amber water molecules.
    names = ["CL", "CL", "NA", "DUM", "GLY", "WAT", "WAT"]
    u = mda.Universe.empty(
        12,
        n_residues=7,
        atom_resindex=[0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6],
        trajectory=True,
    )
    u.add_TopologyAttr("resnames", names)
    u.add_TopologyAttr(
        "names", ["CL", "CL", "NA", "D", "C", "N", "O", "H1", "H2", "O", "H1", "H2"]
    )
    u.add_TopologyAttr(
        "charges", [-1, -1, 1, 0, 0.5, 0.5, -0.834, 0.417, 0.417, -0.834, 0.417, 0.417]
    )
    u.add_TopologyAttr("radii", np.full(12, 2.2))
    u.atoms.positions = np.tile([10, 10, 10], (12, 1))
    u.dimensions = [20, 20, 20, 90, 90, 90]
    return u


def test_pinned_rocklinc_chloride_oracle(monkeypatch):
    pytest.importorskip("rocklinc")
    fixture = (
        Path(__file__).resolve().parents[1] / "extern/rocklinc/rocklinc/tests/test_CL"
    )
    if not fixture.is_dir():
        pytest.skip("rocklinc reference grids are not installed")
    u = _universe()
    # Retain a single chloride so this matches the independently stored 65³ grids.
    u = mda.Merge(u.atoms[:1])
    u.dimensions = [20, 20, 20, 90, 90, 90]
    initial = Path.cwd()
    monkeypatch.setattr(shutil, "which", lambda _: "/example/apbs")

    def stored_grids(command, cwd, **kwargs):
        assert command == ["/example/apbs", "apbs.in"]
        assert Path.cwd() == initial and cwd != initial
        assert (cwd / "lig_only.pqr").read_text().split()[-2:] == [
            "-1.00000000",
            "2.200000",
        ]
        for grid in fixture.glob("*.dx"):
            shutil.copyfile(grid, cwd / (grid.stem + "-PE0.dx"))
        return rocklin.subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(rocklin.subprocess, "run", stored_grids)
    result = rocklin.run_rocklin_correction(
        u, "cl", u.dimensions[:3], -1, 0, 310.0, "TIP3P"
    )
    assert result == pytest.approx(0.626979, abs=1e-6)


def test_actual_pb_inputs_preserve_charge_and_solvation(monkeypatch):
    rc = pytest.importorskip("rocklinc")
    u = _universe()
    orig = u.atoms.charges.copy()
    seen = {}
    setup = rc.RocklinCorrection.set_APBS_input

    def capture(self, ns, **kwargs):
        seen.update(
            ns=ns, pb_charge=kwargs["qP"], other_charge=float(self.protein_netq)
        )
        setup(self, ns, **kwargs)

    monkeypatch.setattr(rc.RocklinCorrection, "set_APBS_input", capture)
    monkeypatch.setenv("APBS", "/custom/apbs")
    monkeypatch.setattr(
        shutil, "which", lambda name: name if name == "/custom/apbs" else None
    )

    def check_inputs(command, cwd, **kwargs):
        assert command[0] == "/custom/apbs"
        protein = [
            line.split() for line in (cwd / "prot_only.pqr").read_text().splitlines()
        ]
        assert [row[3] for row in protein] == ["CL", "GLY", "GLY"]
        assert [float(row[-2]) for row in protein] == [0, 0.5, 0.5]
        assert len((cwd / "lig_only.pqr").read_text().splitlines()) == 1
        return rocklin.subprocess.CompletedProcess(
            command, 3, "could not solve PB equation"
        )

    monkeypatch.setattr(rocklin.subprocess, "run", check_inputs)
    with pytest.raises(RuntimeError, match="APBS exited 3: could not solve"):
        rocklin._charging_data(
            u,
            "CL",
            u.dimensions[:3],
            -1,
            2,
            310.0,
            "TIP3P",
            ligand_resindex=0,
            omit_resindices=[1],
        )
    assert seen == {"ns": 2, "pb_charge": 1.0, "other_charge": 2.0}
    np.testing.assert_array_equal(u.atoms.charges, orig)


@pytest.mark.parametrize(
    "legs,expected", [(["z", "y"], 2.5), (["e", "f"], 2.5), (["y", "m"], -1.5)]
)
def test_signed_cycle_and_timeseries(tmp_path, monkeypatch, legs, expected):
    if "z" in legs:
        disang = tmp_path / "z/z-1/disang.rest"
        disang.parent.mkdir(parents=True)
        fixture = Path(__file__).parent / "data/fe_finished/executions/rep1/simulations/G1I/fe/z/z00/disang.rest"
        disang.write_text(fixture.read_text())
        monkeypatch.setattr(analysis.BoreschAnalysis, "fe_int", staticmethod(lambda *args: 0.0))

    class MBAR:
        def __init__(self, **kwargs):
            self.results = {
                "fe": 0.0,
                "fe_error": 0.1,
                "fe_timeseries": np.zeros((10, 2)),
                "dd_solvent_restraint_evidence": {"mode": "none"},
            }

        def run_analysis(self):
            pass

        def get_mbar_data(self):
            pass

        def plot_convergence(self, **kwargs):
            pass

    monkeypatch.setattr(analysis, "MBARAnalysis", MBAR)
    monkeypatch.setattr(
        rocklin,
        "component_charging_correction",
        lambda root, c, *args, **kwargs: {
            "ligand_charge_e": 1,
            "charging_kcal_mol": 4.0 if c in {"z", "e"} else 1.5,
        },
    )
    analysis.analyze_lig_task(
        str(tmp_path),
        "LIG",
        legs,
        (0,) * 5,
        310.0,
        "TIP3P",
        {c: [0, 1] for c in legs},
        rocklin_correction=True,
    )
    result = json.loads((tmp_path / "Results/fe_timeseries.json").read_text())
    assert result["fe_value"] == result["backward_fe_value"] == [expected] * 10
    assert (
        sum(leg["contribution_kcal_mol"] for leg in result["rocklin"].values())
        == expected
    )
    assert (
        f"Rocklin\t{expected:.2f}\t0.00"
        in (tmp_path / "Results/Results.dat").read_text()
    )


def test_ti_masks_and_coion_evidence(tmp_path):
    comp = tmp_path / "f"
    win = comp / "f00"
    win.mkdir(parents=True)
    mdout = win / "md-00.out"
    mdout.write_text("timask1=':2',timask2=':3',crgmask=':3',\n")
    rocklin._validate_charge_masks(comp, 2, 3)
    mdout.write_text("timask1=':2',timask2=':3',crgmask=':2',\n")
    with pytest.raises(ValueError, match="second ligand copy"):
        rocklin._validate_charge_masks(comp, 2, 3)
    mdout.write_text("timask1=':2 | @34',timask2='',\n")
    with pytest.raises(ValueError, match="co-alchemical"):
        rocklin._validate_charge_masks(comp, 2, None)
    (win / "co_alchemical_ion.json").write_text('{"required": true}')
    with pytest.raises(ValueError, match="co-alchemical ions in"):
        rocklin._validate_charge_masks(comp, 2, None)


def test_membrane_geometry_and_water_model():
    assert rocklin._is_membrane(["DUM", "ALA", "PA", "PC", "OL", "WAT"])
    assert rocklin._is_membrane(["ALA", "POPC", "WAT"])
    assert not rocklin._is_membrane(["ALA", "GLY", "LIG", "WAT"])
    rocklin._box_lengths([40, 41, 42], [90, 90, 90])
    with pytest.raises(ValueError, match="orthorhombic"):
        rocklin._box_lengths([40, 41, 42], [90, 109, 90])
    pytest.importorskip("rocklinc")
    u = _universe()
    with pytest.raises(ValueError, match="TIP4PEW"):
        rocklin.run_rocklin_correction(u, "CL", u.dimensions[:3], -1, 2, 310, "TIP4PEW")


def test_topology_only_neutral_and_membrane(tmp_path, monkeypatch):
    u = _universe()
    u.atoms[:2].charges = 0
    monkeypatch.setattr(rocklin.mda, "Universe", lambda *_: u)
    assert rocklin.component_charging_correction(tmp_path, "f", "cl", 310, "OPC") == {
        "ligand_charge_e": 0,
        "charging_kcal_mol": 0.0,
    }
    u.residues[4].resname = "POPC"
    with pytest.raises(ValueError, match="unsupported for membrane"):
        rocklin.run_rocklin_correction(u, "CL", u.dimensions[:3], -1, 2, 310, "TIP3P")
    with pytest.raises(ValueError, match="unsupported for membrane"):
        rocklin.component_charging_correction(tmp_path, "f", "cl", 310, "TIP3P")


def test_configured_membrane_is_rejected_without_geometry(tmp_path):
    with pytest.raises(ValueError, match="unsupported for membrane"):
        analysis.analyze_lig_task(
            str(tmp_path),
            "LIG",
            ["z", "y"],
            (0.0,) * 5,
            310,
            "TIP3P",
            {},
            rocklin_correction=True,
            membrane=True,
        )
    assert not (tmp_path / "Results/Results.dat").exists()
