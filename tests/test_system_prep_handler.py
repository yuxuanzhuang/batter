from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mda = pytest.importorskip("MDAnalysis", exc_type=ImportError)

from batter.config.utils import apo_ligand_source_path
from batter.exec.handlers import system_prep as system_prep_mod
from batter.exec.handlers.system_prep import (
    _SystemPrepRunner,
    _find_min_xy_box_rotation,
    _select_anchor_reference_ligand,
)
from batter.systemprep.artifacts import docked_system_pdb_path, ligand_pdb_path
from batter.systems.core import SimSystem


def _atom_line(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resid: int,
    x: float,
    y: float,
    z: float,
    element: str,
) -> str:
    return (
        f"ATOM  {serial:5d} {name:<4}{resname:>4} {chain}{resid:4d}"
        f"    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}\n"
    )


def _write_pdb(path: Path, lines: list[str]) -> None:
    path.write_text("".join([*lines, "TER\n", "END\n"]))


def _make_protein_pdb(path: Path) -> None:
    _write_pdb(
        path,
        [
            _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, "N"),
            _atom_line(2, "CA", "ALA", "A", 1, 1.0, 0.0, 0.0, "C"),
            _atom_line(3, "C", "ALA", "A", 1, 1.5, 1.0, 0.0, "C"),
            _atom_line(4, "O", "ALA", "A", 1, 1.5, 2.0, 0.0, "O"),
            _atom_line(5, "N", "ALA", "A", 2, 2.5, 0.5, 0.0, "N"),
            _atom_line(6, "CA", "ALA", "A", 2, 3.5, 1.0, 0.0, "C"),
            _atom_line(7, "C", "ALA", "A", 2, 4.5, 0.0, 0.0, "C"),
            _atom_line(8, "O", "ALA", "A", 2, 5.5, 0.5, 0.0, "O"),
        ],
    )


def _make_protein_pdb_with_incomplete_residue(path: Path) -> None:
    _write_pdb(
        path,
        [
            _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, "N"),
            _atom_line(2, "CA", "ALA", "A", 1, 1.0, 0.0, 0.0, "C"),
            _atom_line(3, "C", "ALA", "A", 1, 1.5, 1.0, 0.0, "C"),
            _atom_line(4, "O", "ALA", "A", 1, 1.5, 2.0, 0.0, "O"),
            _atom_line(5, "N", "ASP", "A", 2, 2.5, 0.5, 0.0, "N"),
            _atom_line(6, "H", "ASP", "A", 2, 2.2, 0.4, 0.0, "H"),
            _atom_line(7, "N", "GLY", "A", 3, 3.5, 0.5, 0.0, "N"),
            _atom_line(8, "CA", "GLY", "A", 3, 4.5, 1.0, 0.0, "C"),
            _atom_line(9, "C", "GLY", "A", 3, 5.5, 0.0, 0.0, "C"),
            _atom_line(10, "O", "GLY", "A", 3, 6.5, 0.5, 0.0, "O"),
            "TER\n",
            _atom_line(11, "N", "SER", "B", 1, 8.0, 0.0, 0.0, "N"),
            _atom_line(12, "CA", "SER", "B", 1, 9.0, 0.0, 0.0, "C"),
            _atom_line(13, "C", "SER", "B", 1, 9.5, 1.0, 0.0, "C"),
            _atom_line(14, "O", "SER", "B", 1, 9.5, 2.0, 0.0, "O"),
        ],
    )


def _make_fragmented_protein_pdb(
    path: Path,
    *,
    second_resid: int,
    second_ca_x: float,
) -> None:
    _write_pdb(
        path,
        [
            _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, "N"),
            _atom_line(2, "CA", "ALA", "A", 1, 1.0, 0.0, 0.0, "C"),
            _atom_line(3, "C", "ALA", "A", 1, 1.5, 1.0, 0.0, "C"),
            _atom_line(4, "O", "ALA", "A", 1, 1.5, 2.0, 0.0, "O"),
            _atom_line(5, "N", "ALA", "A", second_resid, second_ca_x - 1.0, 0.0, 0.0, "N"),
            _atom_line(6, "CA", "ALA", "A", second_resid, second_ca_x, 0.0, 0.0, "C"),
            _atom_line(7, "C", "ALA", "A", second_resid, second_ca_x + 1.0, 0.0, 0.0, "C"),
            _atom_line(8, "O", "ALA", "A", second_resid, second_ca_x + 2.0, 0.0, 0.0, "O"),
        ],
    )


def _make_capped_multichain_protein_pdb(path: Path) -> None:
    lines = [
        _atom_line(1, "N", "SER", "A", 1, 0.0, 0.0, 0.0, "N"),
        _atom_line(2, "CA", "SER", "A", 1, 1.0, 0.0, 0.0, "C"),
        _atom_line(3, "C", "SER", "A", 1, 1.5, 1.0, 0.0, "C"),
        _atom_line(4, "O", "SER", "A", 1, 1.5, 2.0, 0.0, "O"),
        "TER\n",
        _atom_line(5, "CH3", "ACE", "B", 1, 3.0, 0.0, 0.0, "C"),
        _atom_line(6, "C", "ACE", "B", 1, 4.0, 0.0, 0.0, "C"),
        _atom_line(7, "O", "ACE", "B", 1, 4.5, 0.8, 0.0, "O"),
        _atom_line(8, "N", "ALA", "B", 2, 5.0, 0.0, 0.0, "N"),
        _atom_line(9, "CA", "ALA", "B", 2, 6.0, 0.0, 0.0, "C"),
        _atom_line(10, "C", "ALA", "B", 2, 6.5, 1.0, 0.0, "C"),
        _atom_line(11, "O", "ALA", "B", 2, 6.5, 2.0, 0.0, "O"),
        _atom_line(12, "N", "ARG", "B", 3, 7.5, 1.0, 0.0, "N"),
        _atom_line(13, "CA", "ARG", "B", 3, 8.5, 1.0, 0.0, "C"),
        _atom_line(14, "C", "ARG", "B", 3, 9.0, 2.0, 0.0, "C"),
        _atom_line(15, "O", "ARG", "B", 3, 9.0, 3.0, 0.0, "O"),
        _atom_line(16, "N", "NMA", "B", 3, 10.0, 2.0, 0.0, "N"),
        _atom_line(17, "CA", "NMA", "B", 3, 11.0, 2.0, 0.0, "C"),
        _atom_line(18, "H", "NMA", "B", 3, 10.0, 1.2, 0.0, "H"),
        _atom_line(19, "1HA", "NMA", "B", 3, 11.5, 1.5, 0.0, "H"),
        _atom_line(20, "2HA", "NMA", "B", 3, 11.5, 2.5, 0.0, "H"),
        _atom_line(21, "3HA", "NMA", "B", 3, 11.0, 2.0, 1.0, "H"),
    ]
    _write_pdb(path, lines)


def _make_ligand_pdb(path: Path) -> None:
    _write_pdb(
        path,
        [
            _atom_line(1, "C1", "LIG", "L", 1, 0.0, 0.0, 0.0, "C"),
            _atom_line(2, "C2", "LIG", "L", 1, 1.0, 0.0, 0.0, "C"),
        ],
    )


def _make_ligand_pdb_at(path: Path, x: float) -> None:
    _write_pdb(
        path,
        [
            _atom_line(1, "C1", "LIG", "L", 1, x, 0.0, 0.0, "C"),
            _atom_line(2, "C2", "LIG", "L", 1, x + 1.0, 0.0, 0.0, "C"),
        ],
    )


def _make_diagonal_protein_pdb(path: Path, spacing: float = 4.0) -> None:
    lines: list[str] = []
    serial = 1
    for resid, center in enumerate((0.0, spacing, 2 * spacing), start=1):
        x = center
        y = center
        z = 0.0
        lines.extend(
            [
                _atom_line(serial, "N", "ALA", "A", resid, x - 1.0, y - 0.5, z, "N"),
                _atom_line(serial + 1, "CA", "ALA", "A", resid, x, y, z, "C"),
                _atom_line(serial + 2, "C", "ALA", "A", resid, x + 1.0, y + 0.5, z, "C"),
                _atom_line(serial + 3, "O", "ALA", "A", resid, x + 1.6, y + 1.2, z, "O"),
            ]
        )
        serial += 4
    _write_pdb(path, lines)


def _make_offset_ligand_pdb(path: Path) -> None:
    _write_pdb(
        path,
        [
            _atom_line(1, "C1", "LIG", "L", 1, 2.5, 1.0, 0.0, "C"),
            _atom_line(2, "C2", "LIG", "L", 1, 3.5, 1.2, 0.0, "C"),
        ],
    )


def _atom_line_with_segid(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resid: int,
    x: float,
    y: float,
    z: float,
    element: str,
    *,
    segid: str = "",
    icode: str = "",
) -> str:
    line = _atom_line(serial, name, resname, chain, resid, x, y, z, element).rstrip("\n")
    if icode:
        line = f"{line[:26]}{icode}{line[27:]}"
    if len(line) < 76:
        line = line.ljust(76)
    return f"{line[:72]}{segid:<4}{line[76:]}\n"


def _make_blank_segid_c_terminal_cap_pdb(path: Path) -> None:
    _write_pdb(
        path,
        [
            _atom_line_with_segid(
                1, "N", "ARG", "R", 239, 0.0, 0.0, 0.0, "N", segid="P0"
            ),
            _atom_line_with_segid(
                2, "CA", "ARG", "R", 239, 1.2, 0.0, 0.0, "C", segid="P0"
            ),
            _atom_line_with_segid(
                3, "C", "ARG", "R", 239, 2.2, 1.0, 0.0, "C", segid="P0"
            ),
            _atom_line_with_segid(
                4, "O", "ARG", "R", 239, 2.0, 2.2, 0.0, "O", segid="P0"
            ),
            _atom_line_with_segid(
                5, "N", "NMA", "R", 239, 3.5, 0.7, 0.0, "N", icode="A"
            ),
            _atom_line_with_segid(
                6, "CA", "NMA", "R", 239, 4.4, 1.7, 0.0, "C", icode="A"
            ),
            _atom_line_with_segid(
                7, "H", "NMA", "R", 239, 3.8, -0.2, 0.0, "H", icode="A"
            ),
        ],
    )


def _make_mixed_segid_protein_pdb(path: Path) -> None:
    _write_pdb(
        path,
        [
            _atom_line_with_segid(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, "N", segid="P69"),
            _atom_line_with_segid(2, "CA", "ALA", "A", 1, 1.0, 0.0, 0.0, "C", segid="P69"),
            _atom_line_with_segid(3, "C", "ALA", "A", 1, 1.5, 1.0, 0.0, "C", segid="P69"),
            _atom_line_with_segid(4, "O", "ALA", "A", 1, 1.5, 2.0, 0.0, "O", segid="P69"),
            _atom_line_with_segid(5, "H", "ALA", "A", 1, -0.6, 0.2, 0.0, "H", segid=""),
            _atom_line_with_segid(6, "HA", "ALA", "A", 1, 1.0, -0.8, 0.0, "H", segid=""),
            _atom_line_with_segid(7, "N", "ALA", "A", 2, 2.5, 0.5, 0.0, "N", segid="P69"),
            _atom_line_with_segid(8, "CA", "ALA", "A", 2, 3.5, 1.0, 0.0, "C", segid="P69"),
            _atom_line_with_segid(9, "C", "ALA", "A", 2, 4.5, 0.0, 0.0, "C", segid="P69"),
            _atom_line_with_segid(10, "O", "ALA", "A", 2, 5.5, 0.5, 0.0, "O", segid="P69"),
            _atom_line_with_segid(11, "H", "ALA", "A", 2, 2.0, 0.8, 0.0, "H", segid=""),
            _atom_line_with_segid(12, "HA", "ALA", "A", 2, 3.5, 1.8, 0.0, "H", segid=""),
        ],
    )


def _make_covalent_segid_transition_pdb(
    path: Path,
    *,
    peptide_bond_distance: float = 1.33,
) -> None:
    first_c_x = 2.2
    second_n_x = first_c_x + peptide_bond_distance
    _write_pdb(
        path,
        [
            _atom_line_with_segid(
                1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, "N", segid=""
            ),
            _atom_line_with_segid(
                2, "CA", "ALA", "A", 1, 1.2, 0.0, 0.0, "C", segid=""
            ),
            _atom_line_with_segid(
                3, "C", "ALA", "A", 1, first_c_x, 0.8, 0.0, "C", segid=""
            ),
            _atom_line_with_segid(
                4, "O", "ALA", "A", 1, 2.1, 2.0, 0.0, "O", segid=""
            ),
            _atom_line_with_segid(
                5, "N", "GLY", "A", 2, second_n_x, 0.8, 0.0, "N", segid="P"
            ),
            _atom_line_with_segid(
                6, "CA", "GLY", "A", 2, second_n_x + 1.0, 1.4, 0.0, "C", segid="P"
            ),
            _atom_line_with_segid(
                7, "C", "GLY", "A", 2, second_n_x + 2.0, 0.6, 0.0, "C", segid="P"
            ),
            _atom_line_with_segid(
                8, "O", "GLY", "A", 2, second_n_x + 2.1, -0.6, 0.0, "O", segid="P"
            ),
        ],
    )


def _xy_area(atomgroup) -> float:
    spans = np.ptp(atomgroup.positions, axis=0)
    return float(spans[0] * spans[1])


def test_run_input_protein_dssp_persists_results(monkeypatch, tmp_path: Path) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    protein = tmp_path / "protein.pdb"
    _make_protein_pdb(protein)
    runner._protein_input = str(protein)
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    expected = np.array([["H", "E"]], dtype="<U1")

    class DummyDSSP:
        def __init__(self, _u):
            self.results = {}

        def run(self):
            self.results["dssp"] = expected
            return self

    monkeypatch.setattr(system_prep_mod, "DSSP", DummyDSSP)

    result = runner._run_input_protein_dssp()

    assert result["shape"] == [1, 2]
    assert result["results"] == [["H", "E"]]

    dssp_npy = Path(result["npy"])
    dssp_json = Path(result["json"])
    assert dssp_npy.exists()
    assert dssp_json.exists()

    np.testing.assert_array_equal(np.load(dssp_npy, allow_pickle=False), expected)
    assert json.loads(dssp_json.read_text()) == [["H", "E"]]


def test_run_input_protein_dssp_normalizes_mixed_protein_segids(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    protein = tmp_path / "protein_mixed_segid.pdb"
    _make_mixed_segid_protein_pdb(protein)
    runner._protein_input = str(protein)
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    unnormalized = mda.Universe(str(protein)).select_atoms("protein")
    assert unnormalized.n_residues == 4

    calls: list[tuple[int, ...]] = []

    class DummyDSSP:
        def __init__(self, atoms):
            self.residues = list(atoms.residues)
            self.results = {}
            calls.append(tuple(int(residue.resid) for residue in self.residues))

        def run(self):
            self.results["dssp"] = np.array([["H", "E"]], dtype="<U1")
            return self

    monkeypatch.setattr(system_prep_mod, "DSSP", DummyDSSP)

    result = runner._run_input_protein_dssp()

    assert calls == [(1, 2)]
    assert result["shape"] == [1, 2]
    assert result["results"] == [["H", "E"]]


def test_run_input_protein_dssp_splits_chains_and_skips_incomplete_residues(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    protein = tmp_path / "protein.pdb"
    _make_protein_pdb_with_incomplete_residue(protein)
    cap = _atom_line(15, "CA", "NME", "B", 2, 10.5, 0.0, 1.0, "C")
    protein.write_text(protein.read_text().replace("END\n", cap + "TER\nEND\n"))
    runner._protein_input = str(protein)
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    calls = []

    class DummyDSSP:
        def __init__(self, atoms):
            self.residues = list(atoms.residues)
            self.results = {}
            calls.append(
                (
                    self.residues[0].atoms.chainIDs[0],
                    tuple(int(residue.resid) for residue in self.residues),
                )
            )

        def run(self):
            code_by_residue = {
                ("A", 1): "H",
                ("A", 3): "E",
                ("B", 1): "H",
            }
            self.results["dssp"] = np.array(
                [
                    [
                        code_by_residue[
                            (residue.atoms.chainIDs[0], int(residue.resid))
                        ]
                        for residue in self.residues
                    ]
                ],
                dtype="<U1",
            )
            return self

    monkeypatch.setattr(system_prep_mod, "DSSP", DummyDSSP)

    result = runner._run_input_protein_dssp()

    assert calls == [("A", (1,)), ("A", (3,)), ("B", (1,))]
    assert result["shape"] == [1, 4]
    assert result["results"] == [["H", "-", "E", "H"]]


def test_find_min_xy_box_rotation_reduces_diagonal_xy_area() -> None:
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [4.0, 4.0, 0.0],
            [6.0, 6.0, 0.0],
            [8.0, 8.0, 0.0],
        ],
        dtype=float,
    )

    rotation, before_score, after_score = _find_min_xy_box_rotation(coords)

    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
    assert after_score[0] < before_score[0] * 0.2


def test_run_includes_dssp_in_manifest(monkeypatch, tmp_path: Path) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)

    protein = tmp_path / "protein.pdb"
    ligand = tmp_path / "ligand.pdb"
    _make_protein_pdb(protein)
    _make_ligand_pdb(ligand)

    fake_dssp = {
        "npy": str(system.root / "all-ligands" / "protein_input_dssp.npy"),
        "json": str(system.root / "all-ligands" / "protein_input_dssp.json"),
        "shape": [1, 2],
        "results": [["H", "E"]],
    }

    monkeypatch.setattr(
        _SystemPrepRunner, "_run_input_protein_dssp", lambda self: fake_dssp
    )
    monkeypatch.setattr(_SystemPrepRunner, "_get_alignment", lambda self: None)

    def _fake_process_system(self) -> None:
        self.ligands_folder.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(self.ligands_folder / "reference.pdb")
        path = docked_system_pdb_path(self.output_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(path)

    def _fake_prepare_all_ligands(self) -> None:
        out = ligand_pdb_path(self.output_dir, "LIG1")
        out.parent.mkdir(parents=True, exist_ok=True)
        _make_ligand_pdb(out)
        self.ligand_dict = {"LIG1": str(out)}

    monkeypatch.setattr(_SystemPrepRunner, "_process_system", _fake_process_system)
    monkeypatch.setattr(
        _SystemPrepRunner, "_prepare_all_ligands", _fake_prepare_all_ligands
    )
    monkeypatch.setattr(
        system_prep_mod,
        "find_anchor_atoms",
        lambda *args, **kwargs: (1.0, 2.0, 3.0, ":1@CA", ":2@CA", ":3@CA", 4.0),
    )

    manifest = runner.run(
        system_name="SYS",
        protein_input=str(protein),
        ligand_paths={"LIG1": str(ligand)},
        anchor_atoms=["resid 1 and name CA", "resid 2 and name CA", "resid 1 and name C"],
    )

    assert manifest["dssp"] == fake_dssp
    manifest_path = system.root / "all-ligands" / "manifest.json"
    assert manifest_path.exists()
    saved_manifest = json.loads(manifest_path.read_text())
    assert saved_manifest["dssp"] == fake_dssp


def test_run_auto_selects_anchor_atoms_when_omitted(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)

    protein = tmp_path / "protein.pdb"
    ligand = tmp_path / "ligand.pdb"
    _make_protein_pdb(protein)
    _make_ligand_pdb(ligand)

    fake_dssp = {
        "npy": str(system.root / "all-ligands" / "protein_input_dssp.npy"),
        "json": str(system.root / "all-ligands" / "protein_input_dssp.json"),
        "shape": [1, 2],
        "results": [["H", "E"]],
    }
    selected = [
        "resid 1 and name CA",
        "resid 2 and name CA",
        "resid 1 and name C",
    ]
    seen = {}

    monkeypatch.setattr(
        _SystemPrepRunner, "_run_input_protein_dssp", lambda self: fake_dssp
    )
    monkeypatch.setattr(_SystemPrepRunner, "_get_alignment", lambda self: None)

    def _fake_process_system(self) -> None:
        self.ligands_folder.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(self.ligands_folder / "reference.pdb")
        path = docked_system_pdb_path(self.output_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(path)

    def _fake_prepare_all_ligands(self) -> None:
        out = ligand_pdb_path(self.output_dir, "LIG1")
        out.parent.mkdir(parents=True, exist_ok=True)
        _make_ligand_pdb(out)
        self.ligand_dict = {"LIG1": str(out)}

    def _fake_resolve_receptor_anchor_atoms(
        _u_prot, _u_lig, _lig_sdf, anchor_atoms, **kwargs
    ):
        seen["protein_dssp"] = kwargs.get("protein_dssp")
        seen["resolver_input"] = list(anchor_atoms)
        return selected

    def _fake_find_anchor_atoms(*args, **kwargs):
        seen["anchor_atoms"] = args[3]
        return (1.0, 2.0, 3.0, ":1@CA", ":2@CA", ":1@C", 4.0)

    monkeypatch.setattr(_SystemPrepRunner, "_process_system", _fake_process_system)
    monkeypatch.setattr(
        _SystemPrepRunner, "_prepare_all_ligands", _fake_prepare_all_ligands
    )
    monkeypatch.setattr(
        system_prep_mod,
        "resolve_receptor_anchor_atoms",
        _fake_resolve_receptor_anchor_atoms,
    )
    monkeypatch.setattr(system_prep_mod, "find_anchor_atoms", _fake_find_anchor_atoms)

    manifest = runner.run(
        system_name="SYS",
        protein_input=str(protein),
        ligand_paths={"LIG1": str(ligand)},
        anchor_atoms=[],
    )

    assert seen["protein_dssp"] == fake_dssp["results"]
    assert seen["resolver_input"] == []
    assert seen["anchor_atoms"] == selected
    assert manifest["anchor_atom_selections"] == selected


def test_run_auto_completes_anchor_atoms_when_only_p1_provided(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)

    protein = tmp_path / "protein.pdb"
    ligand = tmp_path / "ligand.pdb"
    _make_protein_pdb(protein)
    _make_ligand_pdb(ligand)

    fake_dssp = {
        "npy": str(system.root / "all-ligands" / "protein_input_dssp.npy"),
        "json": str(system.root / "all-ligands" / "protein_input_dssp.json"),
        "shape": [1, 2],
        "results": [["H", "E"]],
    }
    pinned_p1 = "resid 1 and name CA"
    selected = [
        pinned_p1,
        "resid 2 and name CA",
        "resid 3 and name CA",
    ]
    seen = {}

    monkeypatch.setattr(
        _SystemPrepRunner, "_run_input_protein_dssp", lambda self: fake_dssp
    )
    monkeypatch.setattr(_SystemPrepRunner, "_get_alignment", lambda self: None)

    def _fake_process_system(self) -> None:
        self.ligands_folder.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(self.ligands_folder / "reference.pdb")
        path = docked_system_pdb_path(self.output_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(path)

    def _fake_prepare_all_ligands(self) -> None:
        out = ligand_pdb_path(self.output_dir, "LIG1")
        out.parent.mkdir(parents=True, exist_ok=True)
        _make_ligand_pdb(out)
        self.ligand_dict = {"LIG1": str(out)}

    def _fake_resolve_receptor_anchor_atoms(
        _u_prot, _u_lig, _lig_sdf, anchor_atoms, **kwargs
    ):
        seen["resolver_input"] = list(anchor_atoms)
        seen["protein_dssp"] = kwargs.get("protein_dssp")
        return selected

    def _fake_find_anchor_atoms(*args, **kwargs):
        seen["anchor_atoms"] = args[3]
        return (1.0, 2.0, 3.0, ":1@CA", ":2@CA", ":3@CA", 4.0)

    monkeypatch.setattr(_SystemPrepRunner, "_process_system", _fake_process_system)
    monkeypatch.setattr(
        _SystemPrepRunner, "_prepare_all_ligands", _fake_prepare_all_ligands
    )
    monkeypatch.setattr(
        system_prep_mod,
        "resolve_receptor_anchor_atoms",
        _fake_resolve_receptor_anchor_atoms,
    )
    monkeypatch.setattr(system_prep_mod, "find_anchor_atoms", _fake_find_anchor_atoms)

    manifest = runner.run(
        system_name="SYS",
        protein_input=str(protein),
        ligand_paths={"LIG1": str(ligand)},
        anchor_atoms=[pinned_p1],
    )

    assert seen["resolver_input"] == [pinned_p1]
    assert seen["protein_dssp"] == fake_dssp["results"]
    assert seen["anchor_atoms"] == selected
    assert manifest["anchor_atom_selections"] == selected


def test_select_anchor_reference_ligand_prefers_real_ligand_when_apo_first(
    tmp_path: Path,
) -> None:
    ligand = tmp_path / "ligand.sdf"
    ligand.write_text("dummy\n")

    name, is_apo = _select_anchor_reference_ligand(
        ["APO", "PF06882961"],
        {
            "APO": apo_ligand_source_path(),
            "PF06882961": ligand,
        },
    )

    assert name == "PF06882961"
    assert is_apo is False


def test_run_uses_real_ligand_as_anchor_reference_when_apo_is_present(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)

    protein = tmp_path / "protein.pdb"
    real_ligand = tmp_path / "pf06882961.sdf"
    _make_protein_pdb(protein)
    real_ligand.write_text("dummy\n")

    fake_dssp = {
        "npy": str(system.root / "all-ligands" / "protein_input_dssp.npy"),
        "json": str(system.root / "all-ligands" / "protein_input_dssp.json"),
        "shape": [1, 2],
        "results": [["H", "E"]],
    }
    selected = [
        "resid 1 and name CA",
        "resid 2 and name CA",
        "resid 1 and name C",
    ]
    seen = {}

    monkeypatch.setattr(
        _SystemPrepRunner, "_run_input_protein_dssp", lambda self: fake_dssp
    )
    monkeypatch.setattr(_SystemPrepRunner, "_get_alignment", lambda self: None)

    def _fake_process_system(self) -> None:
        self.ligands_folder.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(self.ligands_folder / "reference.pdb")
        path = docked_system_pdb_path(self.output_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        _make_protein_pdb(path)

    def _fake_prepare_all_ligands(self) -> None:
        apo_out = ligand_pdb_path(self.output_dir, "APO")
        real_out = ligand_pdb_path(self.output_dir, "PF06882961")
        apo_out.parent.mkdir(parents=True, exist_ok=True)
        _make_ligand_pdb_at(apo_out, -10.0)
        _make_ligand_pdb_at(real_out, 10.0)
        self.ligand_dict = {
            "APO": str(apo_out),
            "PF06882961": str(real_out),
        }

    def _fake_resolve_receptor_anchor_atoms(
        _u_prot, u_lig, lig_sdf, anchor_atoms, **kwargs
    ):
        seen["lig_sdf"] = lig_sdf
        seen["ligand_first_x"] = float(u_lig.atoms.positions[0][0])
        seen["protein_dssp"] = kwargs.get("protein_dssp")
        seen["resolver_input"] = list(anchor_atoms)
        seen["apo_ligand"] = kwargs.get("apo_ligand")
        return selected

    def _fake_find_anchor_atoms(_u_prot, u_lig, lig_sdf, anchor_atoms, *_args, **_kwargs):
        seen["find_lig_sdf"] = lig_sdf
        seen["find_ligand_first_x"] = float(u_lig.atoms.positions[0][0])
        seen["anchor_atoms"] = anchor_atoms
        return (1.0, 2.0, 3.0, ":1@CA", ":2@CA", ":1@C", 4.0)

    monkeypatch.setattr(_SystemPrepRunner, "_process_system", _fake_process_system)
    monkeypatch.setattr(
        _SystemPrepRunner, "_prepare_all_ligands", _fake_prepare_all_ligands
    )
    monkeypatch.setattr(
        system_prep_mod,
        "resolve_receptor_anchor_atoms",
        _fake_resolve_receptor_anchor_atoms,
    )
    monkeypatch.setattr(system_prep_mod, "find_anchor_atoms", _fake_find_anchor_atoms)

    manifest = runner.run(
        system_name="SYS",
        protein_input=str(protein),
        ligand_paths={
            "APO": str(apo_ligand_source_path()),
            "PF06882961": str(real_ligand),
        },
        anchor_atoms=[],
    )

    assert seen["lig_sdf"] == str(real_ligand)
    assert seen["find_lig_sdf"] == str(real_ligand)
    assert seen["ligand_first_x"] == pytest.approx(10.0)
    assert seen["find_ligand_first_x"] == pytest.approx(10.0)
    assert seen["protein_dssp"] == fake_dssp["results"]
    assert seen["resolver_input"] == []
    assert seen["apo_ligand"] is False
    assert seen["anchor_atoms"] == selected
    assert manifest["anchor_atom_selections"] == selected


def test_get_alignment_reduces_xy_area_and_rotates_ligand_without_system_input(
    tmp_path: Path,
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    runner._system_name = "SYS"
    runner.protein_align = "resid 1 to 3"
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    protein = tmp_path / "protein_diagonal.pdb"
    ligand = tmp_path / "ligand_offset.pdb"
    _make_diagonal_protein_pdb(protein)
    _make_offset_ligand_pdb(ligand)

    runner._protein_input = str(protein)
    runner._system_topology = None
    runner._system_input_pdb = str(protein)
    runner.ligand_dict = {"LIG1": str(ligand)}

    runner._get_alignment()
    runner._process_system()
    runner._prepare_all_ligands()

    u_prot_in = mda.Universe(str(protein))
    u_prot_out = mda.Universe(str(runner.ligands_folder / "reference.pdb"))
    u_lig_in = mda.Universe(str(ligand))
    u_lig_out = mda.Universe(str(ligand_pdb_path(runner.output_dir, "LIG1")))

    assert _xy_area(u_prot_out.select_atoms("protein")) < _xy_area(
        u_prot_in.select_atoms("protein")
    ) * 0.2

    ca_in = u_prot_in.select_atoms("resid 1 and name CA").positions[0]
    ca_out = u_prot_out.select_atoms("resid 1 and name CA").positions[0]
    lig_c1_in = u_lig_in.atoms.positions[0]
    lig_c1_out = u_lig_out.atoms.positions[0]
    lig_c2_in = u_lig_in.atoms.positions[1]
    lig_c2_out = u_lig_out.atoms.positions[1]

    # Match an off-axis backbone atom as well, to distinguish rotations
    # about the line through the three C-alpha atoms.
    oxygen_in = u_prot_in.select_atoms("resid 1 and name O")[0].position
    oxygen_out = u_prot_out.select_atoms("resid 1 and name O")[0].position
    assert np.linalg.norm(oxygen_out - lig_c1_out) == pytest.approx(
        np.linalg.norm(oxygen_in - lig_c1_in), abs=0.002
    )

    assert np.linalg.norm(ca_out - lig_c1_out) == pytest.approx(
        np.linalg.norm(ca_in - lig_c1_in), abs=1e-3
    )
    assert np.linalg.norm(ca_out - lig_c2_out) == pytest.approx(
        np.linalg.norm(ca_in - lig_c2_in), abs=1e-3
    )


def test_prepare_same_named_ligand_does_not_overwrite_docked_system(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="7LD4", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    ligand = tmp_path / "adenosine.pdb"
    _make_ligand_pdb(ligand)
    runner._system_name = "7LD4"
    runner.ligand_dict = {"7LD4": str(ligand)}
    docked = docked_system_pdb_path(system.root)
    docked.parent.mkdir(parents=True, exist_ok=True)
    _make_protein_pdb(docked)
    original_system = docked.read_text()
    monkeypatch.setattr(_SystemPrepRunner, "_align_2_system", lambda *_args: None)

    runner._prepare_all_ligands()

    staged_ligand = ligand_pdb_path(system.root, "7LD4")
    assert staged_ligand.is_file()
    assert staged_ligand != docked
    assert docked.read_text() == original_system
    assert runner.ligand_dict == {"7LD4": str(staged_ligand)}


def test_get_alignment_skips_xy_optimization_when_system_input_is_present(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    runner.protein_align = "resid 1 to 3"
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    protein = tmp_path / "protein_diagonal.pdb"
    _make_diagonal_protein_pdb(protein)

    runner._protein_input = str(protein)
    runner._system_topology = str(protein)
    runner._system_input_pdb = str(protein)

    def _fail(*_args, **_kwargs):
        raise AssertionError("XY box optimization should be skipped when system_input is provided.")

    monkeypatch.setattr(system_prep_mod, "_find_min_xy_box_rotation", _fail)

    runner._get_alignment()


def test_get_alignment_normalizes_mixed_protein_segids_before_process_system(
    tmp_path: Path,
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    runner._system_name = "SYS"
    runner.protein_align = "resid 1 to 2"
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    protein = tmp_path / "protein_mixed_segid.pdb"
    _make_mixed_segid_protein_pdb(protein)

    runner._protein_input = str(protein)
    runner._system_topology = None
    runner._system_input_pdb = str(protein)

    runner._get_alignment()

    aligned = mda.Universe(str(runner._protein_aligned_pdb))
    assert len(aligned.select_atoms("protein").residues) == 2

    runner._process_system()

    reference = mda.Universe(str(runner.ligands_folder / "reference.pdb"))
    prot = reference.select_atoms("protein")
    assert len(prot.residues) == 2
    assert len(prot.segments) == 1


def test_write_pdb_inherits_blank_terminal_cap_segid_from_covalent_neighbor(
    tmp_path: Path,
) -> None:
    source = tmp_path / "blank_cap_segid.pdb"
    normalized = tmp_path / "normalized.pdb"
    _make_blank_segid_c_terminal_cap_pdb(source)

    universe = mda.Universe(str(source))
    normalized_count = system_prep_mod._write_pdb_with_normalized_protein_segids(
        universe, normalized
    )

    assert normalized_count == 1
    rewritten = mda.Universe(str(normalized))
    arg = rewritten.select_atoms("resname ARG and resid 239").residues[0]
    nma = rewritten.select_atoms("resname NMA and resid 239A").residues[0]
    assert arg.segid == "P0"
    assert nma.segid == "P0"


def test_write_pdb_normalizes_segid_across_covalent_peptide_transition(
    tmp_path: Path,
) -> None:
    source = tmp_path / "peptide_segid_transition.pdb"
    normalized = tmp_path / "normalized.pdb"
    _make_covalent_segid_transition_pdb(source)

    universe = mda.Universe(str(source))
    normalized_count = system_prep_mod._write_pdb_with_normalized_protein_segids(
        universe, normalized
    )

    assert normalized_count == 1
    rewritten = mda.Universe(str(normalized))
    residues = rewritten.select_atoms("protein").residues
    assert residues.n_residues == 2
    assert [residue.segid for residue in residues] == ["P", "P"]
    assert len(system_prep_mod._group_residues_by_source_identity(residues)) == 1


def test_write_pdb_preserves_segid_transition_without_peptide_bond(
    tmp_path: Path,
) -> None:
    source = tmp_path / "separate_fragments.pdb"
    normalized = tmp_path / "normalized.pdb"
    _make_covalent_segid_transition_pdb(source, peptide_bond_distance=4.0)

    universe = mda.Universe(str(source))
    normalized_count = system_prep_mod._write_pdb_with_normalized_protein_segids(
        universe, normalized
    )

    assert normalized_count == 0
    rewritten = mda.Universe(str(normalized))
    residues = rewritten.select_atoms("protein").residues
    assert residues.n_residues == 2
    assert [residue.segid for residue in residues] == ["", "P"]
    assert len(system_prep_mod._group_residues_by_source_identity(residues)) == 2


def test_process_system_keeps_blank_segid_terminal_cap_with_protein_fragment(
    tmp_path: Path,
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    runner._system_name = "SYS"
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    source = tmp_path / "blank_cap_segid.pdb"
    protein = runner.ligands_folder / "protein_aligned.pdb"
    system_pdb = runner.ligands_folder / "system_aligned.pdb"
    _make_blank_segid_c_terminal_cap_pdb(source)
    system_prep_mod._write_pdb_with_normalized_protein_segids(
        mda.Universe(str(source)), protein
    )
    system_prep_mod._write_pdb_with_normalized_protein_segids(
        mda.Universe(str(source)), system_pdb
    )

    runner._protein_aligned_pdb = str(protein)
    runner._system_aligned_pdb = str(system_pdb)
    runner._process_system()

    reference = mda.Universe(str(runner.ligands_folder / "reference.pdb"))
    arg = reference.select_atoms("resname ARG and resid 239").residues[0]
    nma = reference.select_atoms("resname NMA and resid 239A").residues[0]
    assert arg.segid == nma.segid
    assert arg.atoms.chainIDs[0] == nma.atoms.chainIDs[0]


def _run_process_system_with_fragmented_protein(
    tmp_path: Path,
    monkeypatch,
    *,
    second_resid: int,
    second_ca_x: float,
) -> tuple[_SystemPrepRunner, list[str]]:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    runner._system_name = "SYS"
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    protein = runner.ligands_folder / "protein_aligned.pdb"
    system_pdb = runner.ligands_folder / "system_aligned.pdb"
    _make_fragmented_protein_pdb(
        protein,
        second_resid=second_resid,
        second_ca_x=second_ca_x,
    )
    _make_fragmented_protein_pdb(
        system_pdb,
        second_resid=second_resid,
        second_ca_x=second_ca_x,
    )

    runner._protein_aligned_pdb = str(protein)
    runner._system_aligned_pdb = str(system_pdb)

    warnings: list[str] = []
    monkeypatch.setattr(system_prep_mod.logger, "warning", lambda message: warnings.append(str(message)))

    runner._process_system()
    return runner, warnings


def test_process_system_keeps_geometrically_connected_author_numbering_gap(monkeypatch, tmp_path: Path) -> None:
    runner, warnings = _run_process_system_with_fragmented_protein(
        tmp_path,
        monkeypatch,
        second_resid=3,
        second_ca_x=3.5,
    )

    reference = mda.Universe(str(runner.ligands_folder / "reference.pdb"))
    residues = reference.select_atoms("protein").residues

    assert [int(residue.resid) for residue in residues] == [1, 3]
    assert [residue.atoms.chainIDs[0] for residue in residues] == ["A", "A"]
    assert not any("resid discontinuity (1 -> 3)" in warning for warning in warnings)


def test_process_system_splits_protein_on_long_ca_distance(
    monkeypatch, tmp_path: Path
) -> None:
    runner, warnings = _run_process_system_with_fragmented_protein(
        tmp_path,
        monkeypatch,
        second_resid=2,
        second_ca_x=15.5,
    )

    reference = mda.Universe(str(runner.ligands_folder / "reference.pdb"))
    residues = reference.select_atoms("protein").residues

    assert [int(residue.resid) for residue in residues] == [1, 2]
    assert [residue.atoms.chainIDs[0] for residue in residues] == ["A", "B"]
    assert any("C-alpha distance 14.5 A > 10.0 A" in warning for warning in warnings)


def test_process_system_preserves_terminal_caps_outside_protein_selection(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    runner._system_name = "SYS"
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    protein = runner.ligands_folder / "protein_aligned.pdb"
    system_pdb = runner.ligands_folder / "system_aligned.pdb"
    _make_capped_multichain_protein_pdb(protein)
    _make_capped_multichain_protein_pdb(system_pdb)

    runner._protein_aligned_pdb = str(protein)
    runner._system_aligned_pdb = str(system_pdb)

    warnings: list[str] = []
    monkeypatch.setattr(
        system_prep_mod.logger,
        "warning",
        lambda message: warnings.append(str(message)),
    )

    runner._process_system()

    reference_text = (runner.ligands_folder / "reference.pdb").read_text()
    merged_text = docked_system_pdb_path(runner.output_dir).read_text()
    assert " ACE " in reference_text
    assert " NMA " in reference_text
    assert " ACE " in merged_text
    assert " NMA " in merged_text
    assert not any("resid discontinuity (3 -> 3)" in warning for warning in warnings)


def test_process_system_splits_6hty_into_three_segments(
    monkeypatch, tmp_path: Path
) -> None:
    system = SimSystem(name="SYS", root=tmp_path / "run")
    runner = _SystemPrepRunner(system, tmp_path)
    runner._system_name = "SYS"
    runner.ligands_folder.mkdir(parents=True, exist_ok=True)

    sixhty = Path(__file__).resolve().parent / "data" / "6hty.pdb"
    protein = runner.ligands_folder / "protein_aligned.pdb"
    system_pdb = runner.ligands_folder / "system_aligned.pdb"
    protein.write_text(sixhty.read_text())
    system_pdb.write_text(sixhty.read_text())

    runner._protein_aligned_pdb = str(protein)
    runner._system_aligned_pdb = str(system_pdb)

    warnings: list[str] = []
    monkeypatch.setattr(system_prep_mod.logger, "warning", lambda message: warnings.append(str(message)))

    runner._process_system()

    reference = mda.Universe(str(runner.ligands_folder / "reference.pdb"))
    prot = reference.select_atoms("protein")

    assert len(prot.segments) == 3
    assert sorted(set(prot.chainIDs)) == ["A", "B", "C"]
    assert any("resid discontinuity (177 -> 190)" in warning for warning in warnings)
    assert any("resid discontinuity (432 -> 441)" in warning for warning in warnings)


def test_alignment_keeps_solvent_in_fitted_receptor_frame(tmp_path: Path) -> None:
    protein = tmp_path / "receptor.pdb"
    _make_diagonal_protein_pdb(protein)
    system_pdb = tmp_path / "solvated.pdb"
    # An extra protein chain shifts the system backbone center far from the
    # three selected C-alphas. The water remains adjacent to the first one.
    _write_pdb(system_pdb, [
        protein.read_text().split("TER\n", 1)[0],
        _atom_line(13, "CA", "ALA", "B", 4, 80, 0, 0, "C"),
        _atom_line(14, "O", "HOH", "W", 5, 0, 0, 3, "O"),
    ])
    runner = _SystemPrepRunner(SimSystem(name="SYS", root=tmp_path / "run"), tmp_path)
    runner._protein_input = str(protein)
    runner._system_input_pdb = runner._system_topology = str(system_pdb)
    runner.protein_align = "chainID A"
    runner.ligands_folder.mkdir(parents=True)
    runner._get_alignment()
    receptor = mda.Universe(runner._protein_aligned_pdb)
    solvent = mda.Universe(runner._system_aligned_pdb)
    ca = receptor.select_atoms("resid 1 and name CA")[0]
    water = solvent.select_atoms("resname HOH")[0]
    np.testing.assert_allclose(water.position - ca.position, [0, 0, 3], atol=0.002)


@pytest.mark.parametrize("has_velocities", [False, True])
@pytest.mark.parametrize("box", [None, [31, 32, 33, 85, 90, 100]])
def test_restart_coordinates_use_only_the_cell_record(tmp_path, has_velocities, box):
    pdb = tmp_path / "protein.pdb"
    _make_protein_pdb(pdb)
    universe = mda.Universe(str(pdb))
    coords = universe.atoms.positions.copy() + 7
    lines = ["restart\n", f"{len(coords)}\n"]
    blocks = [coords]
    if has_velocities:
        blocks.append(np.full_like(coords, 12))
    for block in blocks:
        for pair in block.reshape(-1, 6):
            lines.append("".join(f"{v:12.7f}" for v in pair) + "\n")
    if box:
        lines.append("".join(f"{v:12.7f}" for v in box) + "\n")
    rst = tmp_path / "system.rst7"
    rst.write_text("".join(lines))
    system_prep_mod._load_restart_coordinates(universe, str(rst))
    np.testing.assert_allclose(universe.atoms.positions, coords)
    if box:
        np.testing.assert_allclose(universe.dimensions, box)
    else:
        assert universe.dimensions is None


def test_preparation_keeps_an_inserted_residue_in_its_peptide(tmp_path):
    pdb = tmp_path / "insertion.pdb"
    _make_diagonal_protein_pdb(pdb, spacing=2.3)  # 1.33 Å C–N bonds
    lines = []
    for line in pdb.read_text().splitlines(keepends=True):
        if line.startswith("ATOM"):
            number, code = {1: (10, " "), 2: (10, "A"), 3: (11, " ")}[int(line[22:26])]
            line = f"{line[:22]}{number:4d}{code}{line[27:]}"
        lines.append(line)
    pdb.write_text("".join(lines))
    runner = _SystemPrepRunner(SimSystem(name="SYS", root=tmp_path / "run"), tmp_path)
    runner._protein_input = runner._system_input_pdb = runner._system_topology = str(pdb)
    runner.ligands_folder.mkdir(parents=True)
    runner.protein_align = "resid 10A"
    runner._get_alignment()
    runner._process_system()
    reference = mda.Universe(str(runner.ligands_folder / "reference.pdb"))
    assert list(reference.residues.icodes) == ["", "A", ""]
    assert set(reference.atoms.chainIDs) == {"A"}


def test_alignment_numbering_resets_after_solvent(tmp_path):
    pdb = tmp_path / "membrane.pdb"
    _write_pdb(pdb, [
        _atom_line(1, "O", "HOH", "W", 9001, 3, 2, 1, "O"),
        _atom_line_with_segid(2, "CA", "ALA", "A", 10, 0, 0, 0, "C", icode="B"),
    ])
    atoms = system_prep_mod._load_structure(str(pdb)).select_atoms("resid 10B and name CA")
    assert list(atoms.indices) == [1]


def test_detects_lipid_overlap_across_box_faces(tmp_path):
    pdb = tmp_path / "cell.pdb"
    _write_pdb(pdb, [
        _atom_line(1, "C1", "PC", "L", 1, 0.1, 5, 5, "C"),
        _atom_line(2, "C2", "PC", "L", 1, 0.5, 5, 5, "C"),
        _atom_line(3, "C3", "PC", "L", 2, 19.9, 5, 5, "C"),
        _atom_line(4, "H1", "PC", "L", 2, 0.1, 5, 5, "H"),
    ])
    u = mda.Universe(str(pdb))
    u.dimensions = [20, 20, 20, 90, 90, 90]
    report = system_prep_mod._membrane_lipid_contacts(u.atoms)
    assert report["pair_count"] == 2
    assert report["closest_distance_angstrom"] == pytest.approx(0.2, abs=1e-5)
    assert {a["index_1based"] for a in report["closest_pair"]} == {1, 3}
    assert system_prep_mod._membrane_lipid_contacts(u.atoms[:2])["pair_count"] == 0

def test_aligned_receptor_preserves_explicit_ter_across_nearby_peptide_atoms(tmp_path):
    source = tmp_path / "source.pdb"
    _make_fragmented_protein_pdb(source, second_resid=2, second_ca_x=3.5)
    lines = source.read_text().splitlines(keepends=True)
    lines.insert(4, "TER\n")
    source.write_text("".join(lines))
    aligned = tmp_path / "aligned.pdb"
    system_prep_mod._write_pdb_with_normalized_protein_segids(mda.Universe(str(source)), aligned)
    u = mda.Universe(str(aligned))
    pieces, warnings = system_prep_mod._split_residues_on_breaks(u.residues, segid="A", chain_id="A")
    assert len(pieces) == 2 and "explicit chain terminus" in warnings[0]


def test_broken_peptide_link_even_when_alpha_carbons_are_close(tmp_path):
    source = tmp_path / "source.pdb"
    _make_fragmented_protein_pdb(source, second_resid=2, second_ca_x=6.0)
    u = mda.Universe(str(source))
    pieces, warnings = system_prep_mod._split_residues_on_breaks(u.residues, segid="A", chain_id="A")
    assert len(pieces) == 2 and "peptide C–N distance" in warnings[0]


def test_native_preparation_keeps_structural_waters_and_rejects_unparameterized_cofactor(tmp_path):
    runner = _SystemPrepRunner(SimSystem(name="SYS", root=tmp_path / "run"), tmp_path)
    runner._system_name = "SYS"
    runner.native_receptor_preparation = True
    runner.ligands_folder.mkdir(parents=True)
    receptor = runner.ligands_folder / "protein_aligned.pdb"
    system_pdb = runner.ligands_folder / "system_aligned.pdb"
    _make_protein_pdb(receptor)
    protein_text = receptor.read_text().split("TER\n")[0]
    # One crystallographic water exceeds the former 15 Å shell; another also
    # occurs in the input system and should survive exactly once.
    source = protein_text + "TER\n" + _atom_line(9,"O","HOH","W",7,35.,0.,0.,"O") + _atom_line(10,"O","HOH","W",8,0.,4.,0.,"O")
    receptor.write_text(source+"TER\nEND\n")
    system_pdb.write_text(source+"TER\nEND\n")
    runner._protein_aligned_pdb, runner._system_aligned_pdb = str(receptor),str(system_pdb)
    runner._process_system()
    docked=mda.Universe(str(docked_system_pdb_path(runner.output_dir)))
    positions=docked.select_atoms("water and name O").positions
    np.testing.assert_allclose(positions,[[35.,0.,0.],[0.,4.,0.]])
    receptor.write_text(source+_atom_line(11,"ZN","ZN","X",9,0.,9.,0.,"Zn")+"END\n")
    with pytest.raises(ValueError,match="ZN X:9"):
        runner._process_system()


def test_native_alignment_uses_transform_that_reserved_the_bound_pose(tmp_path):
    protein = tmp_path / "original.pdb"
    system = tmp_path / "packed.pdb"
    _make_protein_pdb(protein)
    rotated = mda.Universe(str(protein))
    positions = rotated.atoms.positions.copy()
    row_rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    shift = np.array([5., 6., 7.])
    rotated.atoms.positions = positions @ row_rotation + shift
    rotated.atoms.write(str(system))
    runner = _SystemPrepRunner(SimSystem(name="SYS", root=tmp_path / "run"), tmp_path)
    runner._protein_input = str(protein)
    runner._system_topology = runner._system_input_pdb = str(system)
    runner.protein_align = "resid 1 and name CA"
    runner.packing_transform = (row_rotation.T, shift)
    runner.ligands_folder.mkdir(parents=True)
    runner._get_alignment()
    aligned = mda.Universe(runner._system_aligned_pdb).atoms.positions
    mobile = mda.Universe(str(protein))
    runner._align_2_system(mobile.atoms)
    np.testing.assert_allclose(mobile.atoms.positions, aligned, atol=0.001)
