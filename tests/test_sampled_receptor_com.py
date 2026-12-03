from pathlib import Path

import pytest

from batter.utils.receptor_com import common_receptor_com, sampled_receptor_com, window_receptor_com


MDIN = """&cntrl
 nmropt=1, infe=0,
 /
DISANG=disang.rest
"""


def _mirror(force=10, group="3,7", anchor=3):
    return (
        "# Mirrored from cv.in\n&rst\n"
        f" iat=-1,-1, r1=0, r2=0, r3={anchor}, r4=999, rk2={force}, rk3={force},\n"
        f" igr1=1,0\n igr2={group},0\n&end\n"
    )


def test_prepared_mirror_and_relocated_group_input(tmp_path):
    window = tmp_path / "z01"
    window.mkdir()
    (window / "mdin-template").write_text(MDIN.replace("DISANG=disang", "DISANG=z01/disang"))
    disang = window / "disang.rest"
    disang.write_text(_mirror(force=10))
    first = window_receptor_com(window)
    assert first == {"force": 10., "anchors": [0., 0., 3., 999.], "atoms": [3, 7], "implementation": "NMR"}
    disang.write_text(_mirror(force=0))
    assert window_receptor_com(window) == {"force": 0.0}
    disang.unlink()
    assert window_receptor_com(window) is None


def test_actual_redirects_detect_changed_window_and_segment(tmp_path):
    w = tmp_path / "x00"
    w.mkdir()
    for i, text in enumerate([_mirror(), _mirror(group="3,8")]):
        file = f"prod{i}.rest"
        (w / file).write_text(text)
        (w / f"md-{i:02d}.out").write_text(
            MDIN + f"Restraints will be read from file: {file}\nNumber of restraints read = 1\n"
        )
    with pytest.raises(ValueError, match="Different receptor COM.*md-00.*md-01"):
        window_receptor_com(w)
    (w / "prod1.rest").write_text(_mirror(anchor=4))
    with pytest.raises(ValueError, match="Different receptor COM"):
        window_receptor_com(w)
    (w / "prod1.rest").write_text("")
    with pytest.raises(ValueError, match="Amber read 1"):
        window_receptor_com(w)


def test_free_receptor_and_inactive_ligand_terms_are_distinct(tmp_path):
    out = tmp_path / "md-00.out"
    out.write_text(MDIN)
    file = tmp_path / "disang.rest"
    file.write_text(_mirror().replace("igr1=1,0", "igr1=2,0"))
    free = sampled_receptor_com(out)
    assert free == {"force": 0.}
    file.write_text(_mirror())
    with pytest.raises(ValueError, match="Different receptor COM"):
        common_receptor_com([("z00", free), ("z01", sampled_receptor_com(out))])


def test_archived_nfe_uses_executed_receptor_group():
    root = Path(__file__).parent / "data/fe_finished/executions/rep1/simulations/G1I/fe/z/z00"
    record = window_receptor_com(root)
    assert record["force"] == 10
    assert record["anchors"] == [0, 0, 0, 999]
    assert len(record["atoms"]) == 1136
    assert record["implementation"] == "NFE"
    assert record["atoms"][0] == 3 and record["atoms"][-1] == 4636


def test_undetermined_output_preserves_uncertainty(tmp_path):
    out = tmp_path / "md-00.out"
    out.write_text("unrelated header")
    assert sampled_receptor_com(out) is None
    assert common_receptor_com([(out, None)]) == {"restraint": None, "verified": 0, "unverified": 1}
