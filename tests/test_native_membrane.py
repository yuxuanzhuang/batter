import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from batter.config.membrane import MembraneBuildConfig
from batter.systemprep import membrane


def _ca(i, xyz):
    return (
        f"ATOM  {i:5d}  CA  ALA A{i:4d}    "
        + "".join(f"{v:8.3f}" for v in xyz)
        + "  1.00  0.00           C"
    )


def test_leaflet_composition_mapping():
    default = MembraneBuildConfig()
    assert default.area_per_lipid_scale == 1.0
    with pytest.raises(ValidationError):
        MembraneBuildConfig(area_per_lipid_scale=0)
    assert default.lipid_names == ["POPC"]
    assert membrane._ingredients(default) == ("POPC", "1.0")
    config = MembraneBuildConfig(lower_leaflet={"POPE": 3, "POPS": 1})
    assert config.lipid_names == ["POPE", "POPS", "POPC"]
    assert membrane._ingredients(config) == ("POPE:POPS//POPC", "3.0:1.0//1.0")
    with pytest.raises(ValidationError):
        MembraneBuildConfig(lipids={"POPE": 0})
    with pytest.raises(ValueError, match="No BATTER"):
        membrane._lipid_map(["X"])


def test_orientation_recovers_rigid_transform_for_bound_pose():
    xyz = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0]])
    rotation = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([2.0, 3.0, 4.0])
    records = [_ca(i, p) for i, p in enumerate(xyz, 1)]
    reference = [_ca(i, p) for i, p in enumerate(xyz @ rotation + shift, 1)]
    r, t, rmsd = membrane._orientation(records, reference, "ppm")
    assert rmsd < 1.0e-6
    point = np.array([1.0, 3.0, 1.0])
    np.testing.assert_allclose(point @ r + t, point @ rotation + shift)
    with pytest.raises(ValueError, match="rigid landmark"):
        membrane._orientation(records, reference, "input")
    reference[-1] = _ca(4, [3, 3, 3])
    with pytest.raises(ValueError, match="rigid landmark"):
        membrane._orientation(records, reference, "memembed")


def test_periodic_packing_audit_includes_faces():
    coordinates = np.array([[0.5, 4.0, 5.0], [9.5, 4.0, 5.0], [4.0, 4.0, 4.0]])
    with pytest.raises(ValueError, match="periodic boundaries"):
        membrane._validate_contacts(coordinates, [0, 0, 1], np.array([10.0] * 3))
    membrane._validate_contacts(
        coordinates[:2] - [[0, 0, 0], [10, 0, 0]], [0, 0], np.array([10.0] * 3)
    )
    with pytest.raises(ValueError, match="periodic boundaries"):
        membrane._validate_contacts(coordinates, [0, 1, 1], np.array([10.0] * 3))


def test_lipid_hydrogens_recover_template_geometry():
    original = [
        _ca(i, p) for i, p in enumerate([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], 1)
    ]
    original[-1] = original[-1][:12] + " H1 " + original[-1][16:76] + " H"
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    xyz = membrane._xyz(original) @ rotation + np.array([2.0, 3.0, 4.0])
    placed = [
        membrane._at_xyz(line, point) for line, point in zip(original[:3], xyz[:3])
    ]
    np.testing.assert_allclose(
        membrane._xyz(membrane._restore_lipid(original, placed)), xyz
    )
    placed[-1] = membrane._at_xyz(placed[-1], xyz[-1] + [2, 0, 0])
    with pytest.raises(ValueError, match="rigid AmberTools template"):
        membrane._restore_lipid(original, placed)


@pytest.mark.heavy
def test_native_bilayer_with_receptor_and_two_leaflet_recipes(tmp_path):
    full = Path(__file__).parent / "data/reference/adrb2_A.pdb"
    fragment = tmp_path / "receptor.pdb"
    # A crystallographic 16-residue transmembrane helix from the ADRB2 fixture.
    lines = [
        line
        for line in full.read_text().splitlines()
        if line.startswith("ATOM  ")
        and line[21] == "A"
        and 29 <= int(line[22:26]) <= 44
        and line[76:78].strip() != "H"
    ]
    fragment.write_text("\n".join([*lines, "TER", "END"]) + "\n")
    config = MembraneBuildConfig(
        lower_leaflet={"POPE": 1}, lateral_padding=9, water_padding=10
    )
    product = membrane.build_membrane(fragment, tmp_path / "native", config)
    report = json.loads(product.with_suffix(".json").read_text())
    assert set(report["leaflets"]["lower"]) == {"POPE", "WAT"}
    assert set(report["leaflets"]["upper"]) == {"POPC", "WAT"}
    assert report["periodic_contacts_below_1.8_A"] == 0
    emitted = membrane._atoms(product)[: len(lines)]
    assert [r[:30] for r in emitted] == [r[:30] for r in lines]
    np.testing.assert_allclose(
        membrane._xyz(emitted) - report["translation_angstrom"],
        membrane._xyz(lines),
        atol=0.001,
    )
