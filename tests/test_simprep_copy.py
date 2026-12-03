import math
from types import SimpleNamespace

import numpy as np
import pytest

from batter._internal.ops import simprep


def test_pdb4amber_is_required_for_simprep(tmp_path, monkeypatch):
    input_pdb = tmp_path / "protein_vmd.pdb"
    output_pdb = tmp_path / "protein.pdb"
    input_pdb.write_text("ATOM\n")
    monkeypatch.setattr(simprep, "_executable_path", lambda cmd: None)

    with pytest.raises(FileNotFoundError, match="pdb4amber is required"):
        simprep._run_pdb4amber(input_pdb, output_pdb)

    assert not output_pdb.exists()


def test_pdb4amber_for_simprep_resolves_from_active_python_environment(
    tmp_path, monkeypatch
):
    env_bin = tmp_path / "env" / "bin"
    env_bin.mkdir(parents=True)
    python = env_bin / "python"
    python.write_text("#!/bin/sh\n")
    pdb4amber = env_bin / "pdb4amber"
    pdb4amber.write_text("#!/bin/sh\n")
    pdb4amber.chmod(0o755)
    input_pdb = tmp_path / "protein_vmd.pdb"
    output_pdb = tmp_path / "protein.pdb"
    input_pdb.write_text("ATOM\n")
    commands: list[str] = []

    monkeypatch.setattr(simprep.shutil, "which", lambda cmd: None)
    monkeypatch.setattr(simprep.sys, "executable", str(python))
    monkeypatch.setattr(simprep, "run_with_log", lambda cmd: commands.append(cmd))

    simprep._run_pdb4amber(input_pdb, output_pdb)

    assert commands == [
        f"{pdb4amber} -i {input_pdb} -o {output_pdb} -y",
    ]


def test_copy_simulation_dir_links_immutable_files_and_copies_mutable_files(tmp_path):
    src = tmp_path / "src"
    dest = tmp_path / "dest" / "win"
    src.mkdir(parents=True)
    (src / "disang.rest").write_text("restraints")
    immutable_contents = {
        "full.prmtop": "prmtop",
        "full.hmr.prmtop": "hmr prmtop",
        "full.inpcrd": "coordinates",
        "full.pdb": "structure",
        "lig.mol2": "ligand",
    }
    for name, contents in immutable_contents.items():
        (src / name).write_text(contents)
    (src / "cv.in").write_text("cv")
    (src / "co_alchemical_ion.json").write_text('{"selected_atom_mask":"@42"}\n')

    sim = SimpleNamespace(hmr="yes")

    simprep.copy_simulation_dir(src, dest, sim)

    disang = dest / "disang.rest"
    assert disang.exists()
    assert not disang.is_symlink()
    assert not disang.samefile(src / "disang.rest")
    assert disang.read_text() == "restraints"

    for name, contents in immutable_contents.items():
        linked = dest / name
        assert linked.exists()
        assert not linked.is_symlink()
        assert linked.samefile(src / name)
        assert linked.read_text() == contents

    cv = dest / "cv.in"
    assert cv.exists()
    assert not cv.samefile(src / "cv.in")

    manifest = dest / "co_alchemical_ion.json"
    assert manifest.exists()
    assert not manifest.is_symlink()
    assert not manifest.samefile(src / "co_alchemical_ion.json")
    assert manifest.read_text() == '{"selected_atom_mask":"@42"}\n'


def test_copy_simulation_dir_replaces_existing_immutable_file(tmp_path):
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    src.mkdir()
    dest.mkdir()
    (src / "full.prmtop").write_text("new topology")
    (dest / "full.prmtop").write_text("old topology")

    simprep.copy_simulation_dir(src, dest, SimpleNamespace(hmr="no"))

    assert (dest / "full.prmtop").samefile(src / "full.prmtop")
    assert (dest / "full.prmtop").read_text() == "new topology"


def test_copy_simulation_dir_falls_back_to_copy_when_hardlink_fails(
    tmp_path, monkeypatch
):
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    src.mkdir()
    (src / "full.prmtop").write_text("topology")

    def fail_link(_src, _dst):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(simprep.os, "link", fail_link)

    simprep.copy_simulation_dir(src, dest, SimpleNamespace(hmr="no"))

    copied = dest / "full.prmtop"
    assert copied.read_text() == "topology"
    assert not copied.samefile(src / "full.prmtop")


def test_read_ligand_anchor_names_allows_single_apo_anchor(tmp_path):
    anchors = tmp_path / "anchors-APO.txt"
    anchors.write_text("DU1\n")

    assert simprep._read_ligand_anchor_names(anchors) == ("DU1", None, None)


def test_create_simulation_dir_lig_places_dum_near_first_ligand_atom(tmp_path):
    system_root = tmp_path / "system"
    build_dir = tmp_path / "build"
    amber_dir = tmp_path / "amber"
    equil_dir = tmp_path / "equil"
    params_dir = system_root / "simulations" / "lig" / "params"
    build_dir.mkdir()
    amber_dir.mkdir()
    params_dir.mkdir(parents=True)
    (build_dir / "LIG.pdb").write_text(
        "ATOM      1  C1  LIG A   1       1.000   2.000   3.000  0.00  0.00\n"
        "ATOM      2  C2  LIG A   1       7.000   8.000   9.000  0.00  0.00\n"
        "END\n"
    )
    (build_dir / "dum.prmtop").write_text("dum prmtop\n")
    (build_dir / "dum.inpcrd").write_text("dum rst\n")
    ctx = SimpleNamespace(
        residue_name="LIG",
        ligand="lig",
        comp="y",
        system_root=system_root,
        build_dir=build_dir,
        amber_dir=amber_dir,
        equil_dir=equil_dir,
    )

    simprep.create_simulation_dir_lig(ctx)

    dum_line = next(
        line for line in (equil_dir / "build.pdb").read_text().splitlines()
        if simprep._is_atom_line(line) and simprep._field(line, 17, 20) == "DUM"
    )
    np.testing.assert_allclose(
        [
            float(simprep._field(dum_line, 30, 38)),
            float(simprep._field(dum_line, 38, 46)),
            float(simprep._field(dum_line, 46, 54)),
        ],
        [1.05, 2.0, 3.0],
    )


def test_write_build_from_aligned_uses_first_atom_in_dum_pdb(tmp_path):
    window_dir = tmp_path / "window"
    build_dir = tmp_path / "q_build_files"
    window_dir.mkdir()
    build_dir.mkdir()
    (build_dir / "dum1.pdb").write_text(
        "ATOM      1  Pb  DUM D   1       1.000   2.000   3.000  0.00  0.00\n"
        "END\n"
    )
    aligned_pdb = tmp_path / "aligned.pdb"
    aligned_pdb.write_text(
        "ATOM      1  CA  ALA A   1       4.000   5.000   6.000  0.00  0.00\n"
        "END\n"
    )

    simprep.write_build_from_aligned(
        lig="LIG",
        window_dir=window_dir,
        build_dir=build_dir,
        aligned_pdb=aligned_pdb,
        other_mol=[],
        lipid_mol=[],
        ion_mol=[],
    )

    first_atom = next(
        line for line in (window_dir / "build.pdb").read_text().splitlines()
        if simprep._is_atom_line(line)
    )
    assert simprep._field(first_atom, 12, 16) == "Pb"
    assert simprep._field(first_atom, 17, 20) == "DUM"


def test_write_build_from_aligned_ter_marker_applies_once_per_residue(tmp_path):
    window_dir = tmp_path / "window"
    build_dir = tmp_path / "q_build_files"
    window_dir.mkdir()
    build_dir.mkdir()
    (build_dir / "dum1.pdb").write_text(
        "ATOM      1  Pb  DUM D   1       0.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )
    aligned_pdb = tmp_path / "aligned.pdb"
    aligned_pdb.write_text(
        "ATOM      1  N   ALA A   1       1.000   0.000   0.000  0.00  0.00\n"
        "ATOM      2  CA  ALA A   1       2.000   0.000   0.000  0.00  0.00\n"
        "ATOM      3  N   GLU A 214       3.000   0.000   0.000  0.00  0.00\n"
        "ATOM      4  CA  GLU A 214       4.000   0.000   0.000  0.00  0.00\n"
        "ATOM      5  C   GLU A 214       5.000   0.000   0.000  0.00  0.00\n"
        "ATOM      6  O   GLU A 214       6.000   0.000   0.000  0.00  0.00\n"
        "ATOM      7  N   SER A 215       7.000   0.000   0.000  0.00  0.00\n"
        "ATOM      8  CA  SER A 215       8.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )

    simprep.write_build_from_aligned(
        lig="LIG",
        window_dir=window_dir,
        build_dir=build_dir,
        aligned_pdb=aligned_pdb,
        other_mol=[],
        lipid_mol=[],
        ion_mol=[],
        use_ter_markers=True,
        ter_residues={("A", 214)},
    )

    lines = (window_dir / "build.pdb").read_text().splitlines()
    glu_indices = [
        idx
        for idx, line in enumerate(lines)
        if simprep._is_atom_line(line)
        and simprep._field(line, 17, 20) == "GLU"
        and int(simprep._field(line, 22, 26)) == 215
    ]
    assert len(glu_indices) == 4
    assert all(line != "TER" for line in lines[glu_indices[0] : glu_indices[-1]])
    assert lines[glu_indices[-1] + 1] == "TER"


def test_write_build_from_aligned_can_use_template_for_shifted_ligand(tmp_path):
    window_dir = tmp_path / "window"
    build_dir = tmp_path / "q_build_files"
    window_dir.mkdir()
    build_dir.mkdir()
    (build_dir / "dum1.pdb").write_text(
        "ATOM      1  Pb  DUM D   1       0.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )
    (build_dir / "dum2.pdb").write_text(
        "ATOM      1  Pb  DUM D   2       1.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )
    aligned_pdb = tmp_path / "aligned.pdb"
    aligned_pdb.write_text(
        "ATOM      1  CA  ALA A   1       4.000   5.000   0.000  0.00  0.00\n"
        "ATOM      2  C1  LIG X   2       0.000   0.000   0.000  0.00  0.00\n"
        "ATOM      3  C2  LIG X   2       2.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )
    template_pdb = tmp_path / "initial_ligand.pdb"
    template_pdb.write_text(
        "ATOM      1  C1  lig L   1      10.000  10.000   0.000  0.00  0.00\n"
        "ATOM      2  C2  lig L   1      10.000  13.000   0.000  0.00  0.00\n"
        "END\n"
    )

    simprep.write_build_from_aligned(
        lig="LIG",
        window_dir=window_dir,
        build_dir=build_dir,
        aligned_pdb=aligned_pdb,
        other_mol=[],
        lipid_mol=[],
        ion_mol=[],
        extra_ligand_shift=[True],
        sdr_dist=10.0,
        extra_ligand_source_pdb=template_pdb,
    )

    ligand_coords_by_resid = {}
    for line in (window_dir / "build.pdb").read_text().splitlines():
        if not simprep._is_atom_line(line) or simprep._field(line, 17, 20) != "LIG":
            continue
        resid = int(simprep._field(line, 22, 26))
        ligand_coords_by_resid.setdefault(resid, []).append(
            (
                float(simprep._field(line, 30, 38)),
                float(simprep._field(line, 38, 46)),
                float(simprep._field(line, 46, 54)),
            )
        )

    assert len(ligand_coords_by_resid) == 2
    groups = list(ligand_coords_by_resid.values())
    groups_by_distance = {
        round(math.dist(coords[0], coords[1]), 6): coords for coords in groups
    }
    site_coords = groups_by_distance[2.0]
    shifted_coords = groups_by_distance[3.0]

    shifted_distance = math.dist(shifted_coords[0], shifted_coords[1])
    assert shifted_distance == 3.0

    shifted_center = tuple(
        sum(coord[axis] for coord in shifted_coords) / len(shifted_coords)
        for axis in range(3)
    )
    site_center = tuple(
        sum(coord[axis] for coord in site_coords) / len(site_coords)
        for axis in range(3)
    )
    assert shifted_center == (4.0, 5.0, site_center[2] + 10.0)


def test_write_build_from_aligned_can_duplicate_two_template_solvent_copies(tmp_path):
    window_dir = tmp_path / "window"
    build_dir = tmp_path / "q_build_files"
    window_dir.mkdir()
    build_dir.mkdir()
    (build_dir / "dum1.pdb").write_text(
        "ATOM      1  Pb  DUM D   1       0.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )
    aligned_pdb = tmp_path / "aligned.pdb"
    aligned_pdb.write_text(
        "ATOM      1  CA  ALA A   1       4.000   5.000   0.000  0.00  0.00\n"
        "ATOM      2  C1  LIG X   2       0.000   0.000   0.000  0.00  0.00\n"
        "ATOM      3  C2  LIG X   2       2.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )
    template_pdb = tmp_path / "initial_ligand.pdb"
    template_pdb.write_text(
        "ATOM      1  C1  LIG L   1      10.000  10.000   0.000  0.00  0.00\n"
        "ATOM      2  C2  LIG L   1      10.000  13.000   0.000  0.00  0.00\n"
        "END\n"
    )

    simprep.write_build_from_aligned(
        lig="LIG",
        window_dir=window_dir,
        build_dir=build_dir,
        aligned_pdb=aligned_pdb,
        other_mol=[],
        lipid_mol=[],
        ion_mol=[],
        extra_ligand_shift=[True, True],
        sdr_dist=10.0,
        extra_ligand_source_pdbs=[template_pdb, template_pdb],
        extra_ligand_duplicate_coordinates=True,
    )

    ligand_groups = []
    seen_resids = []
    for line in (window_dir / "build.pdb").read_text().splitlines():
        if not simprep._is_atom_line(line) or simprep._field(line, 17, 20) != "LIG":
            continue
        resid = int(simprep._field(line, 22, 26))
        if not seen_resids or resid != seen_resids[-1]:
            seen_resids.append(resid)
            ligand_groups.append([])
        ligand_groups[-1].append(
            (
                float(simprep._field(line, 30, 38)),
                float(simprep._field(line, 38, 46)),
                float(simprep._field(line, 46, 54)),
            )
        )

    assert len(ligand_groups) == 3
    bound, solvent_charge, solvent_neutral = ligand_groups
    assert math.dist(bound[0], bound[1]) == 2.0
    assert math.dist(solvent_charge[0], solvent_charge[1]) == 3.0
    assert solvent_charge == solvent_neutral


def test_write_build_from_aligned_can_copy_existing_solvent_ligand(tmp_path):
    window_dir = tmp_path / "window"
    build_dir = tmp_path / "q_build_files"
    window_dir.mkdir()
    build_dir.mkdir()
    (build_dir / "dum1.pdb").write_text(
        "ATOM      1  Pb  DUM D   1       0.000   0.000   0.000  0.00  0.00\n"
        "END\n"
    )
    aligned_pdb = tmp_path / "aligned.pdb"
    aligned_pdb.write_text(
        "ATOM      1  CA  ALA A   1       4.000   5.000   0.000  0.00  0.00\n"
        "ATOM      2  C1  LIG X   2       0.000   0.000   0.000  0.00  0.00\n"
        "ATOM      3  C2  LIG X   2       2.000   0.000   0.000  0.00  0.00\n"
        "ATOM      4  C1  LIG X   3      20.000  20.000   5.000  0.00  0.00\n"
        "ATOM      5  C2  LIG X   3      24.000  20.000   5.000  0.00  0.00\n"
        "END\n"
    )

    simprep.write_build_from_aligned(
        lig="LIG",
        window_dir=window_dir,
        build_dir=build_dir,
        aligned_pdb=aligned_pdb,
        other_mol=[],
        lipid_mol=[],
        ion_mol=[],
        extra_ligand_shift=[False],
        extra_ligand_offsets=[(0.0, 0.0, 0.0)],
        extra_ligand_target_indices=[1],
    )

    ligand_groups = []
    seen_resids = []
    for line in (window_dir / "build.pdb").read_text().splitlines():
        if not simprep._is_atom_line(line) or simprep._field(line, 17, 20) != "LIG":
            continue
        resid = int(simprep._field(line, 22, 26))
        if not seen_resids or resid != seen_resids[-1]:
            seen_resids.append(resid)
            ligand_groups.append([])
        ligand_groups[-1].append(
            (
                float(simprep._field(line, 30, 38)),
                float(simprep._field(line, 38, 46)),
                float(simprep._field(line, 46, 54)),
            )
        )

    assert len(ligand_groups) == 3
    bound, solvent_charge, solvent_neutral = ligand_groups
    assert math.dist(bound[0], bound[1]) == 2.0
    assert math.dist(solvent_charge[0], solvent_charge[1]) == 4.0
    assert solvent_charge == solvent_neutral
