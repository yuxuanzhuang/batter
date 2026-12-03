from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest

from batter.config.receptor import ReceptorPrepConfig
from batter.systemprep.receptor import prepare_receptor


def row(
    serial,
    atom,
    res,
    number,
    xyz,
    *,
    chain="A",
    code="",
    alt="",
    occ=1.0,
    record="ATOM",
):
    element = atom.lstrip("0123456789")[0]
    return f"{record:<6}{serial:5d} {atom:>4}{alt:1}{res:>3} {chain:1}{number:4d}{code:1}   {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}{0.:6.2f}          {element:>2}  \n"


def peptide():
    # Complete Ala-Asp-Gly tripeptide backbone; ASP sidechain intentionally absent.
    return [
        row(1, "N", "ALA", 10, (0, 0, 0)),
        row(2, "CA", "ALA", 10, (1.46, 0, 0)),
        row(3, "C", "ALA", 10, (2.05, 1.38, 0)),
        row(4, "O", "ALA", 10, (1.44, 2.43, 0)),
        row(5, "CB", "ALA", 10, (1.93, -0.73, 1.23)),
        row(6, "N", "ASP", 10, (3.36, 1.41, 0), code="A"),
        row(7, "CA", "ASP", 10, (4.05, 2.66, 0), code="A"),
        row(8, "C", "ASP", 10, (5.55, 2.45, 0), code="A"),
        row(9, "O", "ASP", 10, (6.03, 1.32, 0), code="A"),
        row(10, "N", "GLY", 30, (6.29, 3.54, 0)),
        row(11, "CA", "GLY", 30, (7.74, 3.45, 0)),
        row(12, "C", "GLY", 30, (8.39, 4.81, 0)),
        row(13, "O", "GLY", 30, (7.77, 5.87, 0)),
    ]


def test_prepare_selects_coherent_altloc_preserves_source_frame_and_heterogens(
    tmp_path,
):
    source = tmp_path / "in.pdb"
    records = peptide()
    records[4:5] = [
        row(5, "CB", "ALA", 10, (1.93, -0.73, 1.23), alt="A", occ=0.4),
        row(14, "CB", "ALA", 10, (1.94, -0.73, 1.23), alt="B", occ=0.6),
    ]
    records += [
        "TER\n",
        row(20, "O", "HOH", 2, (10, 20, 30), record="HETATM"),
        row(21, "ZN", "ZN", 3, (2, 3, 4), record="HETATM"),
    ]
    source.write_text("".join(records) + "END\n")
    with pytest.raises(ValueError, match="Alternate conformers"):
        prepare_receptor(source, tmp_path / "out", ReceptorPrepConfig())
    policy = ReceptorPrepConfig(altloc="highest_occupancy")
    out = prepare_receptor(source, tmp_path / "out", policy)
    report = json.loads((out.parent / "preparation.json").read_text())
    mapping = json.loads((out.parent / "atom_map.json").read_text())
    assert report["altloc_decisions"][0]["selected"] == "B"
    assert "A:2:HOH" in report["retained_nonprotein_residues"]
    assert "A:3:ZN" in report["retained_nonprotein_residues"]
    assert mapping["removed_source_serials"] == [5]
    assert " 1.940" in out.read_text()
    assert all(
        l[16] == " " for l in out.read_text().splitlines() if l.startswith("ATOM")
    )
    assert out == prepare_receptor(source, out.parent, policy)
    out.write_text(out.read_text() + "REMARK altered\n")
    with pytest.raises(FileExistsError):
        prepare_receptor(source, out.parent, policy)


def test_keep_disulfide_and_reject_cut_or_external_covalent_link(tmp_path):
    src = tmp_path / "p.pdb"
    records = [
        row(1, "SG", "CYS", 1, (0, 0, 0)),
        "TER\n",
        row(2, "SG", "CYS", 2, (2.03, 0, 0), chain="B"),
        "TER\n",
        "CONECT    1    2\n",
        "END\n",
    ]
    src.write_text("".join(records))
    out = prepare_receptor(src, tmp_path / "out", ReceptorPrepConfig())
    assert "CYX" in out.read_text() and "CONECT    1    2" in out.read_text()
    with pytest.raises(ValueError, match="cuts declared connectivity"):
        prepare_receptor(src, tmp_path / "selected", ReceptorPrepConfig(chains=["A"]))
    records[2] = row(2, "C", "LIG", 2, (1.81, 0, 0), chain="B", record="HETATM")
    src.write_text("".join(records))
    with pytest.raises(ValueError, match="bonded Amber template"):
        prepare_receptor(src, tmp_path / "unsupported", ReceptorPrepConfig())


def test_real_amber_repair_and_override(tmp_path):
    if not (shutil.which("tleap") or (Path(sys.executable).parent / "tleap").is_file()):
        pytest.skip("AmberTools unavailable")
    src = tmp_path / "in.pdb"
    src.write_text("".join(peptide()) + "TER\nEND\n")
    cfg = ReceptorPrepConfig(
        repair="amber",
        overrides=[{"chain": "A", "resid": 10, "icode": "A", "state": "ASH"}],
    )
    out = prepare_receptor(src, tmp_path / "result", cfg)
    report = json.loads((out.parent / "preparation.json").read_text())
    mapping = json.loads((out.parent / "atom_map.json").read_text())
    assert report["residue_states"]["A:10A:ASP"] == "ASH"
    added = {
        a["atom"]
        for a in mapping["atoms"]
        if a["site"] == "A:10A:ASP" and a["source_serial"] is None
    }
    assert {"CB", "CG", "OD1", "OD2", "HD2"} <= added
    assert "  10A" in out.read_text()


def test_real_propka_with_repair(tmp_path):
    pytest.importorskip("propka")
    if not (shutil.which("tleap") or (Path(sys.executable).parent / "tleap").is_file()):
        pytest.skip("AmberTools unavailable")
    source = tmp_path / "p.pdb"
    source.write_text("".join(peptide()) + "TER\nEND\n")
    out = prepare_receptor(
        source,
        tmp_path / "out",
        ReceptorPrepConfig(repair="amber", protonation="propka", ph=7.4),
    )
    report = json.loads((out.parent / "preparation.json").read_text())
    assert report["residue_states"]["A:10A:ASP"] == "ASP"
    assert report["sidechain_pka_predictions"][0]["site"] == "A:10A:ASP"


def test_amber_acceptance_matches_actual_state_bond_and_water_positions(tmp_path):
    import parmed as pmd
    from batter.systemprep.receptor import validate_amber_receptor

    src = tmp_path / "p.pdb"
    records = [
        row(1, "N", "CYX", 1, (0, 0, 0)),
        row(2, "CA", "CYX", 1, (1.45, 0, 0)),
        row(3, "C", "CYX", 1, (1.9, 1.4, 0)),
        row(4, "SG", "CYX", 1, (1, 1, 2)),
        "TER\n",
        row(5, "N", "CYX", 2, (3, 4, 2), chain="B"),
        row(6, "CA", "CYX", 2, (4.2, 4.1, 2), chain="B"),
        row(7, "C", "CYX", 2, (5.4, 3.9, 2), chain="B"),
        row(8, "SG", "CYX", 2, (1.0, 1.0, 4.03), chain="B"),
        "TER\n",
        row(9, "O", "WAT", 3, (1.2, 5.0, 3.8), chain="W", record="HETATM"),
        "END\n",
    ]
    src.write_text("".join(records))
    struct = pmd.load_file(str(src), skip_bonds=True)
    graph = pmd.Bond(struct.atoms[3], struct.atoms[7])
    struct.bonds.append(graph)
    report = {"disulfide_residue_ids": [[["A", 1, ""], ["B", 2, ""]]]}
    import numpy as np

    struct.coordinates = (
        struct.coordinates @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) + 10.0
    )
    validate_amber_receptor(struct, src, report, require_structural_water=True)
    struct.atoms[-1].xx += 0.5
    with pytest.raises(ValueError, match="lost retained water"):
        validate_amber_receptor(struct, src, report, require_structural_water=True)
    struct.bonds.remove(graph)
    with pytest.raises(ValueError, match="lost native receptor disulfides"):
        validate_amber_receptor(struct, src, report, require_structural_water=False)


def test_inspect_supplied_membrane_receptor_is_separate_from_ligand_poses(tmp_path):
    from batter.systemprep.receptor import inspect_membrane_receptor

    src = tmp_path / "receptor.pdb"
    src.write_text(
        "".join(peptide())
        + "TER\n"
        + row(45, "O", "WAT", 3, (5, 3, 1), chain="W", record="HETATM")
        + "END\n"
    )
    result = inspect_membrane_receptor(src)
    assert result["expected_states"]["A:10A:ASP"] == "ASP"
    src.write_text(
        src.read_text().replace(
            "END\n",
            row(46, "ZN", "ZN", 9, (2, 5, 0), chain="M", record="HETATM") + "END\n",
        )
    )
    with pytest.raises(ValueError, match="M:9:ZN"):
        inspect_membrane_receptor(src)


def test_raw_membrane_receptor_records_unannotated_break_and_portable_source(tmp_path):
    from batter.systemprep.receptor import inspect_membrane_receptor, preparation_artifacts

    stage = tmp_path / "all-ligands"
    stage.mkdir()
    source = stage / "receptor-input.pdb"
    records = peptide()
    records[9] = row(10, "N", "GLY", 30, (14, 4, 1))
    source.write_text("".join(records) + "END\n")
    report = inspect_membrane_receptor(source)
    assert ("A", 10, "A", "ASP") in report["fragment_ends"]
    report["source"] = source.name
    (stage / "manifest.json").write_text(json.dumps({"native_membrane_receptor": report}))
    assert preparation_artifacts(tmp_path)[0] == source
    source.write_text(source.read_text() + "REMARK changed\n")
    with pytest.raises(ValueError, match="changed after packing"):
        preparation_artifacts(tmp_path)


def test_provider_pdb_uses_correct_pdb_element_columns_for_propka(tmp_path):
    from batter.systemprep.receptor import _model_records, _select, _temporary_pdb

    source = "".join(peptide()) + "TER\nEND\n"
    atoms, ends, _, _ = _model_records(source, 1)
    groups, _, _ = _select(atoms, ReceptorPrepConfig())
    _temporary_pdb(tmp_path / "provider.pdb", groups, ends, {})
    result = (tmp_path / "provider.pdb").read_text().splitlines()
    assert all(
        row[12:14].strip() == row[76:78].strip()
        for row in result
        if row.startswith("ATOM")
    )
