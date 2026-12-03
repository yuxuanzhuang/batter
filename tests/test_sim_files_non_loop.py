from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import types

import numpy as np
import pytest


def _load_internal_module(module_name: str):
    repo_root = Path(__file__).resolve().parents[1]
    package_roots = {
        "batter._internal": repo_root / "batter" / "_internal",
        "batter._internal.builders": repo_root / "batter" / "_internal" / "builders",
        "batter._internal.ops": repo_root / "batter" / "_internal" / "ops",
    }

    for pkg_name, pkg_path in package_roots.items():
        module = types.ModuleType(pkg_name)
        module.__path__ = [str(pkg_path)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = module

    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)


sim_files = _load_internal_module("batter._internal.ops.sim_files")
runfiles = importlib.import_module("batter._internal.ops.runfiles")


def test_default_fe_seed_schedule_uses_ten_states(tmp_path: Path) -> None:
    steps_per_state, n_states, dynlmb, total_steps = (
        sim_files.build_dyna_steps_run_per_lambda()
    )

    assert steps_per_state == 10_000
    assert n_states == 10
    assert dynlmb == pytest.approx(1.0 / 9.0)
    assert total_steps == 100_000

    window_dir = tmp_path / "z-1"
    ctx = SimpleNamespace(
        window_dir=window_dir,
        ligand="lig",
        comp="z",
        win=-1,
        sim=SimpleNamespace(hmr="yes", system_name="sys"),
    )
    runfiles.write_fe_run_file(ctx, [0.0, 0.5, 1.0])

    run_local = (window_dir / "run-local.bash").read_text()
    assert (
        "lambda_eq_list=(0.0000 0.1111 0.2222 0.3333 0.4444 "
        "0.5556 0.6667 0.7778 0.8889 1.0000)"
    ) in run_local


@pytest.mark.parametrize(
    ("component", "expected_default"),
    [("e", "pmemd.cuda"), ("f", "pmemd.cuda"),
     ("v", "pmemd.cuda"), ("w", "pmemd.cuda"),
     ("z", "pmemd.cuda"), ("y", "pmemd.cuda")],
)
def test_dd_run_files_default_to_standard_cuda(
    tmp_path: Path, component: str, expected_default: str
) -> None:
    window_dir = tmp_path / f"{component}-1"
    ctx = SimpleNamespace(
        window_dir=window_dir,
        ligand="lig",
        comp=component,
        win=-1,
        sim=SimpleNamespace(
            hmr="yes", system_name="sys", dec_method="dd",
            fe_type="uno_dd" if component in {"z", "y"} else "dd",
        ),
    )

    runfiles.write_fe_run_file(ctx, [0.0, 1.0])

    text = (window_dir / "run-local.bash").read_text()
    assert f"PMEMD_EXEC=${{PMEMD_EXEC:-{expected_default}}}" in text
    assert f"PMEMD_DPFP_EXEC=${{PMEMD_DPFP_EXEC:-{expected_default}}}" in text
    assert "pmemd.cuda_DPFP" not in text
    assert "-ref $production_reference" in text
    if component == "y":
        assert 'if [[ "y" == "y" ]]' in text
    else:
        assert f'if [[ "{component}" == "y" ]]' in text
    if component in {"f", "w", "y"}:
        assert "PMEMD_GPU_FLAGS=${PMEMD_GPU_FLAGS:--AllowSmallBox}" in text
        assert "$PMEMD_EXEC $PMEMD_GPU_FLAGS -O" in text
        assert "$PMEMD_DPFP_EXEC $PMEMD_GPU_FLAGS -O" in text
    else:
        assert "PMEMD_GPU_FLAGS=${PMEMD_GPU_FLAGS:-}" in text
        assert "PMEMD_GPU_FLAGS=${PMEMD_GPU_FLAGS:--AllowSmallBox}" not in text


def test_fe_window_equilibration_defaults_to_fifty_ps() -> None:
    assert sim_files.fe_window_equil_steps(0.002) == 25_000
    assert sim_files.fe_window_equil_steps(0.001) == 50_000
    assert sim_files.DEFAULT_FE_HANDOFF_RESTRAINT_START == pytest.approx(1.0)
    assert sim_files.DEFAULT_FE_HANDOFF_RESTRAINT_END == pytest.approx(0.0)
    assert sim_files.DEFAULT_FE_HANDOFF_STAGES == 5


def _assert_fe_handoff(
    window_dir: Path,
    *,
    steps: int,
    dum_weight: float,
    dum_atom_range: str = "1 2",
    dum_atom_indices: list[int] | None = None,
) -> None:
    if dum_atom_indices is None:
        dum_atom_indices = [1, 2]
    paths = sorted(window_dir.glob("eq-handoff-[0-9][0-9].in")) + [
        window_dir / "eq.in"
    ]
    assert len(paths) == 5
    expected_weights = [1.0, 0.75, 0.5, 0.25, 0.0]
    observed_steps = 0
    for index, (path, weight) in enumerate(zip(paths, expected_weights)):
        text = path.read_text()
        assert f"FE target-window handoff stage {index + 1}/5" in text
        assert "  ntr = 1," in text
        assert "  nmropt = 1," in text
        assert "  ntwx = 0," in text
        assert "  ntwv = 0," in text
        assert "restraintmask" not in text
        assert "type='REST'" not in text
        assert "FE constant DUM positional restraint" in text
        assert f"\n{dum_weight:g}\nATOM {dum_atom_range}\nEND\n" in text
        if weight > 0:
            assert "FE ligand anchor/common-core handoff positional restraint" in text
        else:
            assert "FE ligand anchor/common-core handoff positional restraint" not in text
        nstlim = re.search(r"\bnstlim\s*=\s*(\d+)", text)
        assert nstlim is not None
        observed_steps += int(nstlim.group(1))
    assert observed_steps == steps

    metadata = json.loads((window_dir / "eq-handoff.json").read_text())
    assert metadata["total_steps"] == steps
    assert metadata["dum_atom_indices"] == dum_atom_indices
    assert [stage["ligand_weight"] for stage in metadata["stages"]] == pytest.approx(
        expected_weights
    )


def test_eqnpt0_uno_template_uses_short_z_seed_equilibration() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    template = repo_root / "batter" / "_internal" / "templates" / "amber_files_orig" / "eqnpt0-uno.in"

    assert "  nstlim = 2000," in template.read_text()


def test_shipped_mdin_templates_wrap_coordinates() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    template_dir = repo_root / "batter" / "_internal" / "templates" / "amber_files_orig"
    md_inputs = [
        path
        for path in template_dir.iterdir()
        if path.is_file() and (path.name.startswith("mdin") or path.name.startswith("eqn"))
    ]

    assert md_inputs
    for path in md_inputs:
        text = path.read_text()
        if "iwrap" in text:
            assert "iwrap = 0," not in text, path.name
            assert "iwrap = 1," in text, path.name


def _write_minimal_equil_templates(amber_dir: Path) -> None:
    amber_dir.mkdir(parents=True, exist_ok=True)
    (amber_dir / "mini.in").write_text("_lig_name_\n")
    (amber_dir / "eqnvt.in").write_text("_temperature_ _lig_name_\n")
    (amber_dir / "eqnpt0-water.in").write_text("_temperature_ _lig_name_\n")
    (amber_dir / "eqnpt-water.in").write_text("_temperature_ _lig_name_\n")
    (amber_dir / "eqnpt-water-eq.in").write_text(
        "restraintmask = '((@CA & _non_loop_) | :_lig_name_) & !@H='\n"
    )
    (amber_dir / "eqnpt-disappear.in").write_text(
        "_temperature_ _lig_name_\ninfe = _enable_infe_\nDISANG=disang_file.rest\n"
    )
    (amber_dir / "eqnpt-appear.in").write_text(
        "_temperature_ _lig_name_\ninfe = _enable_infe_\nDISANG=disang_file.rest\n"
    )
    (amber_dir / "mdin-equil").write_text(
        "&cntrl\n  temp0=_temperature_,\n  nstlim=_num-steps_,\n/\n"
    )


def _ctx(tmp_path: Path, *, with_manifest: bool, dssp_results: list[list[str]] | None):
    run_root = tmp_path / "run"
    work = run_root / "simulations" / "LIG" / "equil"
    build_dir = work / "q_build_files"
    amber_dir = work / "q_amber_files"
    work.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)
    _write_minimal_equil_templates(amber_dir)

    # Used by write_sim_files to parse anchor atom ids.
    (work / "disang.rest").write_text("a b c d e f 1 2 3\n")

    # Fallback renumber map (new_resid column is 5th).
    (build_dir / "protein_renum.txt").write_text(
        "ALA A 10 ALA 1\n"
        "ALA A 11 ALA 2\n"
        "ALA A 12 ALA 3\n"
        "ALA A 13 ALA 4\n"
        "ALA A 14 ALA 5\n"
        "ALA A 15 ALA 6\n"
    )

    if with_manifest:
        all_ligs = run_root / "all-ligands"
        all_ligs.mkdir(parents=True, exist_ok=True)
        (all_ligs / "manifest.json").write_text(
            json.dumps({"dssp": {"results": dssp_results}}, indent=2)
        )

    sim = SimpleNamespace(
        temperature=300.0,
        membrane_simulation=False,
        eq_steps=2500,
    )
    return SimpleNamespace(
        ligand="LIG",
        residue_name="LIG",
        param_dir_dict={},
        working_dir=work,
        system_root=run_root,
        comp="q",
        win=-1,
        sim=sim,
        extra={},
        amber_dir=amber_dir,
        build_dir=build_dir,
    )


def test_non_loop_mask_from_dssp_assignments_filters_short_runs() -> None:
    assignments = ["-", "H", "H", "H", "H", "-", "E", "E", "-", "E", "E", "E", "E", "E", "-"]
    got = sim_files._non_loop_mask_from_dssp_assignments(assignments, min_len=4, shift=0)
    assert got == "1-4,9-13"


def test_solvent_ligand_restraint_mask_abfe_diff_uses_full_residue(tmp_path: Path) -> None:
    pdb = tmp_path / "vac.pdb"
    pdb.write_text(
        "".join(
            [
                "ATOM      1  C1  LIG A   5       0.000   0.000   0.000  1.00  0.00           C\n",
                "ATOM      2  C2  LIG A   5       1.000   0.000   0.000  1.00  0.00           C\n",
                "ATOM      3  C1  LIG A   6       5.000   0.000   0.000  1.00  0.00           C\n",
                "ATOM      4  C2  LIG A   6       6.000   0.000   0.000  1.00  0.00           C\n",
                "END\n",
            ]
        )
    )

    assert sim_files._solvent_ligand_restraint_mask(pdb, resid=6, comp="z") == "@3"
    assert sim_files._solvent_ligand_restraint_mask(pdb, resid=6, comp="d") == ":6"


def test_fe_ntwprt_atom_count_includes_ion_prefix_before_water(tmp_path: Path) -> None:
    (tmp_path / "vac.pdb").write_text(
        "ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C2  LIG A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    (tmp_path / "full.pdb").write_text(
        "ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C2  LIG A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3 Na+  Na+ A   2       2.000   0.000   0.000  1.00  0.00          NA\n"
        "ATOM      4 Cl-  Cl- A   3       3.000   0.000   0.000  1.00  0.00          CL\n"
        "ATOM      5  O   WAT A   4       4.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      6  H1  WAT A   4       4.700   0.000   0.000  1.00  0.00           H\n"
        "END\n"
    )

    assert sim_files._fe_ntwprt_atom_count(tmp_path, "no") == 4
    assert sim_files._fe_ntwprt_atom_count(tmp_path, "yes") == 6


def test_write_sim_files_replaces_non_loop_from_dssp_manifest(tmp_path: Path) -> None:
    dssp = [["-", "H", "H", "H", "H", "-", "E", "E", "E", "E", "-", "-"]]
    ctx = _ctx(tmp_path, with_manifest=True, dssp_results=dssp)
    (ctx.build_dir / "protein_renum.txt").write_text("".join(
        f"ALA A {i} ALA {i}\n" for i in range(1, len(dssp[0]) + 1)
    ))

    sim_files.write_sim_files(ctx, infe=False)

    eqnpt_eq = (ctx.working_dir / "eqnpt_eq.in").read_text()
    assert "_non_loop_" not in eqnpt_eq
    assert "::" not in eqnpt_eq
    assert ":3-6,8-11" in eqnpt_eq


def test_write_sim_files_non_loop_falls_back_to_renum_when_missing_dssp(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, with_manifest=False, dssp_results=None)

    sim_files.write_sim_files(ctx, infe=False)

    eqnpt_eq = (ctx.working_dir / "eqnpt_eq.in").read_text()
    assert "_non_loop_" not in eqnpt_eq
    assert "::" not in eqnpt_eq
    assert ":2-7" in eqnpt_eq


def test_write_sim_files_keeps_infe_disabled(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, with_manifest=False, dssp_results=None)

    sim_files.write_sim_files(ctx, infe=True)

    assert "infe = 0" in (ctx.working_dir / "eqnpt_disappear.in").read_text()
    assert "infe = 0" in (ctx.working_dir / "eqnpt_appear.in").read_text()


def test_restraintmask_long_mask_converts_to_legacy_group(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prmtop = repo_root / "tests" / "data" / "ligand_params" / "b74b7e78c757" / "lig.prmtop"
    assert prmtop.exists()

    long_mask = "(" + " | ".join(["@1"] * 80) + ")"
    mdin = tmp_path / "mdin-test.in"
    mdin.write_text(
        "&cntrl\n"
        "  ntr = 1,\n"
        "  restraint_wt = 5.0,\n"
        f"  restraintmask = '{long_mask}',\n"
        "/\n"
    )

    sim_files._apply_restraintmask_length_limit(mdin, prmtop)

    text = mdin.read_text()
    assert "restraintmask =" not in text
    assert "Converted from restraintmask" in text
    assert "ATOM 1 1" in text


def test_restraintmask_short_mask_converts_to_legacy_group(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prmtop = repo_root / "tests" / "data" / "ligand_params" / "b74b7e78c757" / "lig.prmtop"
    assert prmtop.exists()

    mdin = tmp_path / "mdin-test.in"
    mdin.write_text(
        "&cntrl\n"
        "  ntr = 1,\n"
        "  restraint_wt = 50,\n"
        "  restraintmask = '@1',\n"
        "/\n"
    )

    sim_files._apply_restraintmask_length_limit(mdin, prmtop)

    text = mdin.read_text()
    assert "restraintmask =" not in text
    assert "Converted from restraintmask" in text
    assert "50" in text
    assert "ATOM 1 1" in text


@pytest.mark.parametrize("component", ["z", "y"])
def test_co_alchemical_ion_is_enabled_for_uno_dd_without_rocklin(
    component: str,
) -> None:
    ctx = SimpleNamespace(
        comp=component,
        sim=SimpleNamespace(
            fe_type="uno_dd",
            dec_method="dd",
            rocklin_correction="no",
        ),
    )

    assert sim_files._co_alchemical_ion_is_enabled(ctx)


@pytest.mark.parametrize(
    ("component", "fe_type", "dec_method", "rocklin_correction"),
    [
        ("e", "uno_dd", "dd", "no"),
        ("z", "uno", "dd", "no"),
        ("z", "uno_dd", "sdr", "no"),
        ("z", "uno_dd", "dd", "yes"),
    ],
)
def test_co_alchemical_ion_is_disabled_outside_uno_dd_z_y_without_rocklin(
    component: str,
    fe_type: str,
    dec_method: str,
    rocklin_correction: str,
) -> None:
    ctx = SimpleNamespace(
        comp=component,
        sim=SimpleNamespace(
            fe_type=fe_type,
            dec_method=dec_method,
            rocklin_correction=rocklin_correction,
        ),
    )

    assert not sim_files._co_alchemical_ion_is_enabled(ctx)


def _counterion_candidate(
    residue_index: int,
    charge: int,
    distance: float,
    *,
    position: tuple[float, float, float] | None = None,
    displacement: tuple[float, float, float] | None = None,
) -> dict[str, object]:
    candidate: dict[str, object] = {
        "residue_index": residue_index,
        "residue_name": "Cl-" if charge < 0 else "Na+",
        "atom_indices": [residue_index],
        "integer_charge": charge,
        "distance_to_solute": distance,
    }
    if position is not None:
        candidate["representative_position"] = list(position)
    if displacement is not None:
        candidate["displacement_from_ligand"] = list(displacement)
    return candidate


def test_counterion_selection_uses_farthest_exact_charge_subset() -> None:
    candidates = [
        _counterion_candidate(101, -1, 30.0),
        _counterion_candidate(102, -1, 25.0),
        _counterion_candidate(103, -2, 20.0),
        _counterion_candidate(104, 1, 40.0),
    ]

    selected, threshold = sim_files._select_counterion_subset(
        candidates,
        target_charge=-2,
    )

    assert [record["residue_index"] for record in selected] == [101, 102]
    assert sum(int(record["integer_charge"]) for record in selected) == -2
    assert threshold == sim_files.CO_ALCHEMICAL_ION_PREFERRED_DISTANCE


def test_counterion_selection_resolves_mixed_valence_composition_ties() -> None:
    candidates = [
        _counterion_candidate(101, -1, 30.0),
        _counterion_candidate(102, -1, 29.0),
        _counterion_candidate(103, -3, 28.0),
        _counterion_candidate(104, -3, 27.0),
        _counterion_candidate(105, -4, 26.0),
        _counterion_candidate(106, -4, 25.0),
    ]

    selected, _ = sim_files._select_counterion_subset(
        candidates,
        target_charge=-10,
    )

    # (3, 3, 4) and (1, 1, 4, 4) both have sum(q^2) == 34; prefer the
    # less concentrated four-ion composition.
    assert [abs(int(record["integer_charge"])) for record in selected] == [1, 1, 4, 4]


def test_counterion_selection_relaxes_to_minimum_distance() -> None:
    candidates = [
        _counterion_candidate(101, -1, 12.0),
        _counterion_candidate(102, -1, 9.0),
    ]

    selected, threshold = sim_files._select_counterion_subset(
        candidates,
        target_charge=-1,
    )

    assert [record["residue_index"] for record in selected] == [101]
    assert threshold == sim_files.CO_ALCHEMICAL_ION_MIN_DISTANCE


def test_counterion_selection_rejects_when_no_exact_distant_subset() -> None:
    candidates = [
        _counterion_candidate(101, -1, 9.9),
        _counterion_candidate(102, 1, 30.0),
    ]

    with pytest.raises(ValueError, match="No exact co-alchemical counterion"):
        sim_files._select_counterion_subset(candidates, target_charge=-1)


def test_counterion_selection_uses_pbc_separation_and_is_deterministic() -> None:
    box = np.array([40.0, 40.0, 40.0, 90.0, 90.0, 90.0])
    candidates = [
        _counterion_candidate(
            101, -1, 30.0, position=(1.0, 5.0, 5.0), displacement=(1.0, 0.0, 0.0)
        ),
        _counterion_candidate(
            102, -1, 29.0, position=(39.0, 5.0, 5.0), displacement=(-1.0, 0.0, 0.0)
        ),
        _counterion_candidate(
            103, -1, 20.0, position=(20.0, 5.0, 5.0), displacement=(20.0, 0.0, 0.0)
        ),
    ]

    selected, _ = sim_files._select_counterion_subset(
        candidates,
        target_charge=-2,
        box=box,
    )
    permuted, _ = sim_files._select_counterion_subset(
        list(reversed(candidates)),
        target_charge=-2,
        box=box,
    )

    # Residues 101 and 102 appear 38 A apart in Cartesian coordinates but are
    # only 2 A apart through the periodic boundary.
    assert [record["residue_index"] for record in selected] == [102, 103]
    assert [record["residue_index"] for record in permuted] == [102, 103]


def test_counterion_selection_breaks_pair_distance_tie_by_charge_balance() -> None:
    box = np.array([100.0, 100.0, 100.0, 90.0, 90.0, 90.0])
    candidates = [
        _counterion_candidate(
            101, -1, 20.0, position=(10.0, 50.0, 50.0), displacement=(10.0, 0.0, 0.0)
        ),
        _counterion_candidate(
            102, -1, 20.0, position=(60.0, 50.0, 50.0), displacement=(-40.0, 0.0, 0.0)
        ),
        _counterion_candidate(
            103, -1, 20.0, position=(25.0, 50.0, 50.0), displacement=(25.0, 0.0, 0.0)
        ),
        _counterion_candidate(
            104, -1, 20.0, position=(75.0, 50.0, 50.0), displacement=(-25.0, 0.0, 0.0)
        ),
    ]

    selected, _ = sim_files._select_counterion_subset(
        candidates,
        target_charge=-2,
        box=box,
    )
    metrics = sim_files._counterion_selection_metrics(selected, box=box)

    assert [record["residue_index"] for record in selected] == [103, 104]
    assert metrics["selected_min_pairwise_distance"] == pytest.approx(50.0)
    assert metrics["selected_charge_displacement_norm"] == pytest.approx(0.0)


def test_counterion_single_ion_selection_still_uses_farthest_candidate() -> None:
    box = np.array([80.0, 80.0, 80.0, 90.0, 90.0, 90.0])
    candidates = [
        _counterion_candidate(
            101, -1, 30.0, position=(35.0, 0.0, 0.0), displacement=(35.0, 0.0, 0.0)
        ),
        _counterion_candidate(
            102, -1, 20.0, position=(10.0, 0.0, 0.0), displacement=(10.0, 0.0, 0.0)
        ),
    ]

    selected, _ = sim_files._select_counterion_subset(
        candidates,
        target_charge=-1,
        box=box,
    )

    assert [record["residue_index"] for record in selected] == [101]


def test_periodic_centroid_unwraps_coordinates_across_box_face() -> None:
    box = np.array([100.0, 100.0, 100.0, 90.0, 90.0, 90.0])
    positions = np.array([[99.0, 20.0, 20.0], [1.0, 20.0, 20.0]])

    centroid = sim_files._periodic_centroid(positions, box)

    assert centroid[0] % 100.0 == pytest.approx(0.0)
    assert centroid[1:] == pytest.approx([20.0, 20.0])


def test_co_alchemical_ti_masks_include_counterion_in_ti_and_softcore(
    tmp_path: Path,
) -> None:
    mdin = tmp_path / "mdin-template"
    mdin.write_text(
        "&cntrl\n"
        "  timask1 = ':LIG',\n"
        "  timask2 = ':STALE',\n"
        "  scmask1 = ':LIG',\n"
        "  scmask2 = ':STALE',\n"
        "/\n"
    )

    sim_files._apply_co_alchemical_ti_masks(
        mdin,
        ligand_mask=":LIG",
        selection={"selected_atom_mask": "@42,44-45"},
    )

    text = mdin.read_text()
    assert "timask1 = ':LIG | @42,44-45'," in text
    assert "scmask1 = ':LIG | @42,44-45'," in text
    assert "timask2 = ''," in text
    assert "scmask2 = ''," in text
    assert "crgmask" not in text


def test_co_alchemical_manifest_validation_rejects_changed_topology(
    tmp_path: Path,
) -> None:
    topology = tmp_path / "full.prmtop"
    pdb = tmp_path / "full.pdb"
    topology.write_text("topology\n")
    pdb.write_text("pdb\n")
    manifest_path = tmp_path / sim_files.CO_ALCHEMICAL_ION_MANIFEST
    manifest = {
        "schema_version": 1,
        "strategy": "opposite-counterion-co-annihilation",
        "component": "y",
        "ligand_resname": "LIG",
        "ligand_charge": 1,
        "system_charge_raw": 0.0,
        "topology": topology.name,
        "pdb": pdb.name,
        "topology_size_bytes": topology.stat().st_size,
        "pdb_size_bytes": pdb.stat().st_size,
        "topology_atom_count": 2,
        "pdb_atom_count": 2,
        "required": True,
        "selected_ions": [
            {"atom_indices": [2], "integer_charge": -1},
        ],
        "selected_atom_indices": [2],
        "selected_atom_mask": "@2",
        "selected_charge": -1,
        "ti_region_charge": 0,
    }
    ctx = SimpleNamespace(
        comp="y",
        residue_name="LIG",
        window_dir=tmp_path,
    )

    sim_files._validate_co_alchemical_ion_manifest(ctx, manifest, manifest_path)

    topology.write_text("changed topology\n")
    with pytest.raises(ValueError, match="manifest does not match"):
        sim_files._validate_co_alchemical_ion_manifest(
            ctx,
            manifest,
            manifest_path,
        )


def _write_ion_test_system(directory, residues, *, cell=None, restart=False):
    parm = sim_files.pmd.Structure()
    positions = []
    for index, (name, element, charge, x) in enumerate(residues):
        atom = sim_files.pmd.Atom(name=name, type=name, atomic_number=element,
                                  charge=charge, mass=12.)
        atom_type = sim_files.pmd.AtomType(name, index + 1, 12., element)
        atom_type.set_lj_params(0.1, 2.)
        atom.atom_type = atom_type
        parm.add_atom(atom, name, index + 1)
        positions.append((x, 0., 0.))
    parm.coordinates = np.asarray(positions)
    parm.box = cell
    parm.save(str(directory / "full.prmtop"), overwrite=True)
    parm.save(str(directory / "full.pdb"), overwrite=True)
    if restart:
        parm.save(str(directory / "full.inpcrd"), overwrite=True)


@pytest.mark.parametrize("sign", [1, -1])
def test_charged_selection_uses_amber_restart_periodic_cell_and_neutral_masks(tmp_path, sign):
    counterion, coion = (("Cl-", 17), ("Na+", 11)) if sign == 1 else (("Na+", 11), ("Cl-", 17))
    # In the 40 A cell, atom 2 lies two A from the ligand across the boundary.
    residues = [("LIG", 6, sign, 1.), (*counterion, -sign, 39.),
                (*coion, sign, 24.), (*counterion, -sign, 19.)]
    _write_ion_test_system(tmp_path, residues, cell=[40.] * 3 + [90.] * 3, restart=True)
    pdb = tmp_path / "full.pdb"
    pdb.write_text("\n".join(line for line in pdb.read_text().splitlines() if not line.startswith("CRYST1")) + "\n")
    ctx = SimpleNamespace(window_dir=tmp_path, comp="z", residue_name="LIG", win=-1,
                          sim=SimpleNamespace(fe_type="uno_dd", dec_method="dd", rocklin_correction="no",
                                              cation="Na+", anion="Cl-"))
    selection = sim_files._co_alchemical_ion_selection(ctx)
    assert selection["selection_coordinates"] == "full.inpcrd"
    assert selection["selected_atom_indices"] == [4]
    assert selection["selected_min_solute_distance"] == pytest.approx(18.)
    assert abs(selection["ti_region_charge_raw"]) < 1e-6
    assert abs(selection["decoupled_system_charge_raw"]) < 1e-6
    mdin = tmp_path / "mdin"
    mdin.write_text("&cntrl\n timask1=':1',\n scmask1=':1',\n timask2='',\n scmask2='',\n/\n")
    with pytest.raises(ValueError, match="charge-validated Amber residue"):
        sim_files._apply_co_alchemical_ti_masks(mdin, ligand_mask=":2", selection=selection)
    sim_files._apply_co_alchemical_ti_masks(mdin, ligand_mask=":1", selection=selection)
    parm = sim_files.pmd.load_file(str(tmp_path / "full.prmtop"))
    for field in ("timask1", "scmask1"):
        mask = re.search(rf"{field} = '([^']+)'", mdin.read_text()).group(1)
        selected = sim_files.AmberMask(parm, mask).Selection()
        assert selected == [1, 0, 0, 1]
        for fraction in (0., 0.25, 0.5, 1.):
            assert sum(a.charge * (1. - fraction * selected[a.idx]) for a in parm.atoms) == pytest.approx(0., abs=1e-6)
    (tmp_path / "full.inpcrd").unlink()
    with pytest.raises(ValueError, match="valid periodic cell"):
        sim_files._co_alchemical_ion_selection(ctx)


def test_charged_selection_rejects_residual_net_partial_charge(tmp_path):
    # Each input rounds to an integer within 0.005 e, while the disappearing
    # ligand/ion group leaves a larger net charge in the decoupled system.
    residues = [("LIG", 6, 1.004, 0.), ("Cl-", 17, -0.996, 20.), ("OTH", 6, -0.008, 1.)]
    _write_ion_test_system(tmp_path, residues, cell=[50.] * 3 + [90.] * 3)
    ctx = SimpleNamespace(window_dir=tmp_path, comp="z", residue_name="LIG", win=-1,
                          sim=SimpleNamespace(fe_type="uno_dd", dec_method="dd", rocklin_correction="no",
                                              cation="Na+", anion="Cl-"))
    with pytest.raises(ValueError, match="raw partial charges"):
        sim_files._co_alchemical_ion_selection(ctx)


@pytest.mark.parametrize("historical", [True, False])
def test_co_alchemical_reuse_rechecks_ion_identity_and_allows_translation(tmp_path: Path, historical):
    sim = SimpleNamespace(fe_type="uno_dd", dec_method="dd", rocklin_correction="no",
                          cation="Na+", anion="Cl-")
    ctx = SimpleNamespace(window_dir=tmp_path, comp="y", residue_name="LIG", win=-1, sim=sim)
    residues = [("LIG", 6, 1., 0.), ("Cl-", 17, -1., 30.),
                ("Na+", 11, 1., 40.), ("Cl-", 17, -1., 20.)]

    def write_system(order, shift=0.):
        shifted = [(name, element, charge, x + shift) for name, element, charge, x in (residues[i] for i in order)]
        _write_ion_test_system(tmp_path, shifted, cell=[100.] * 3 + [90.] * 3)

    write_system((0, 1, 2, 3))
    original = sim_files._co_alchemical_ion_selection(ctx)
    assert original["selected_atom_indices"] == [2]
    manifest = tmp_path / sim_files.CO_ALCHEMICAL_ION_MANIFEST
    if historical:
        original.pop("pdb_sha256")
        original.pop("topology_sha256")
        original.pop("ion_settings")
        manifest.write_text(json.dumps(original))

    ctx.win = 0
    write_system((0, 1, 2, 3), shift=5.)
    translated = sim_files._co_alchemical_ion_selection(ctx)
    assert translated["selected_atom_indices"] == [2]
    assert translated["selection_reference_position"] == [5., 0., 0.]
    assert json.loads(manifest.read_text()) == translated

    write_system((0, 2, 1, 3), shift=5.)
    assert (tmp_path / "full.prmtop").stat().st_size == translated["topology_size_bytes"]
    assert (tmp_path / "full.pdb").stat().st_size == translated["pdb_size_bytes"]
    with pytest.raises(ValueError, match="selection differs from the scaffold"):
        sim_files._co_alchemical_ion_selection(ctx)
    assert json.loads(manifest.read_text()) == translated


def test_co_alchemical_restraint_cache_mismatch_rebuilds_local_group(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prmtop = (
        repo_root
        / "tests"
        / "data"
        / "ligand_params"
        / "b74b7e78c757"
        / "lig.prmtop"
    )
    cache_dir = tmp_path / "cache"

    def write_input(path: Path) -> None:
        path.write_text(
            "&cntrl\n"
            "  ntr = 1,\n"
            "  restraint_wt = 50,\n"
            "  restraintmask = '@1',\n"
            "/\n"
        )

    master = tmp_path / "master.in"
    write_input(master)
    sim_files._apply_restraintmask_length_limit(
        master,
        prmtop,
        cache_dir=cache_dir,
        cache_tag="y-mdin-template",
        cache_master=True,
        additional_groups=[("Co-alchemical ion", 10.0, [2])],
    )

    target = tmp_path / "target.in"
    write_input(target)
    sim_files._apply_restraintmask_length_limit(
        target,
        prmtop,
        cache_dir=cache_dir,
        cache_tag="y-mdin-template",
        cache_master=False,
        additional_groups=[("Co-alchemical ion", 10.0, [3])],
    )

    text = target.read_text()
    assert "ATOM 3 3" in text
    assert "ATOM 2 2" not in text


def test_nonmaster_restraint_conversion_populates_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prmtop = (
        repo_root
        / "tests"
        / "data"
        / "ligand_params"
        / "b74b7e78c757"
        / "lig.prmtop"
    )
    cache_dir = tmp_path / "cache"
    convert_calls = 0
    original_convert = sim_files._convert_restraintmask_to_legacy_group_block

    def counted_convert(*args, **kwargs):
        nonlocal convert_calls
        convert_calls += 1
        return original_convert(*args, **kwargs)

    monkeypatch.setattr(
        sim_files,
        "_convert_restraintmask_to_legacy_group_block",
        counted_convert,
    )

    rendered: list[str] = []
    for index in range(2):
        mdin = tmp_path / f"target-{index}.in"
        mdin.write_text(
            "&cntrl\n"
            "  ntr = 1,\n"
            "  restraint_wt = 50,\n"
            "  restraintmask = '@1',\n"
            "/\n"
        )
        sim_files._apply_restraintmask_length_limit(
            mdin,
            prmtop,
            cache_dir=cache_dir,
            cache_tag="z-mdin-template",
            cache_master=False,
        )
        rendered.append(mdin.read_text())

    assert convert_calls == 1
    assert rendered[0] == rendered[1]
    assert (cache_dir / "z-mdin-template.legacy_restraint").is_file()

    changed_weight = tmp_path / "changed-weight.in"
    changed_weight.write_text(
        "&cntrl\n"
        "  ntr = 1,\n"
        "  restraint_wt = 25,\n"
        "  restraintmask = '@1',\n"
        "/\n"
    )
    sim_files._apply_restraintmask_length_limit(
        changed_weight,
        prmtop,
        cache_dir=cache_dir,
        cache_tag="z-mdin-template",
        cache_master=False,
    )

    assert convert_calls == 2
    assert "Converted from restraintmask\n25\n" in changed_weight.read_text()


def test_restraint_cache_follows_atom_order(tmp_path: Path) -> None:
    topology = tmp_path / "vac.pdb"
    mdin = tmp_path / "mdin-template"
    for names, expected in ((("C1", "C2"), 1), (("C2", "C1"), 2)):
        topology.write_text("".join(
            f"HETATM{i:5} {name:4} LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
            for i, name in enumerate(names, 1)
        ) + "END\n")
        mdin.write_text("&cntrl\n ntr=1,\n restraint_wt=5,\n restraintmask='@C1',\n/\n")
        sim_files._apply_restraintmask_length_limit(
            mdin, topology, cache_dir=tmp_path / "cache", cache_tag="z-mdin-template"
        )
        assert f"ATOM {expected} {expected}\n" in mdin.read_text()


@pytest.mark.parametrize("explicit", [False, True])
def test_dd_bound_seed_and_production_restraints(tmp_path: Path, monkeypatch, explicit):
    window = tmp_path / "v-1"
    window.mkdir()
    pdb = (
        "HETATM    1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      2  CA  ALA A   2       1.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  C1  LIG A   3       2.000   0.000   0.000  1.00  0.00           C\nEND\n"
    )
    (window / "full.pdb").write_text(pdb)
    (window / "vac.pdb").write_text(pdb)
    amber_dir = Path(sim_files.__file__).parents[1] / "templates" / "amber_files_orig"
    ctx = SimpleNamespace(
        comp="v", win=-1, residue_name="LIG", window_dir=window, amber_dir=amber_dir,
        sim=SimpleNamespace(dec_method="dd", temperature=298.15, ntwx=500, dic_n_steps={"v": 100}, all_atoms="yes"),
        extra={"extra_restraints": "name CA", "extra_restraint_fc": 3.0} if explicit else {},
    )
    monkeypatch.setattr(sim_files, "_find_prmtop_for_masks", lambda _: window / "full.pdb")
    monkeypatch.setattr(sim_files, "_resolve_non_loop_mask", lambda *a, **kw: ":2")
    sim_files.sim_files_dd(ctx, [0., 1.])
    preparation = (window / "eq.in").read_text()
    assert "ntr = 1," in preparation
    assert "50\nATOM 2 3\n" in preparation
    production = (window / "mdin-template").read_text()
    if explicit:
        assert "ntr = 1," in production
        assert "Extra positional restraint\n3\nATOM 2 2\n" in production
    else:
        assert "ntr = 0," in production
        assert "ATOM " not in production


@pytest.mark.parametrize("component", ["f", "w"])
@pytest.mark.parametrize("mode", ["none", "legacy_all_atoms"])
def test_dd_solvent_production_restraints(tmp_path, monkeypatch, component, mode):
    window = tmp_path / f"{component}00"
    window.mkdir()
    pdb = (
        "HETATM    1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    2  C1  LIG A   2       1.000   0.000   0.000  1.00  0.00           C\n"
    )
    if component == "f":
        pdb += "HETATM    3  C1  LIG A   3       1.000   0.000   0.000  1.00  0.00           C\n"
    (window / "full.pdb").write_text(pdb + "END\n")
    (window / "vac.pdb").write_text(pdb + "END\n")
    amber_dir = Path(sim_files.__file__).parents[1] / "templates" / "amber_files_orig"
    ctx = SimpleNamespace(
        comp=component, win=0, residue_name="LIG", window_dir=window, amber_dir=amber_dir,
        sim=SimpleNamespace(
            dec_method="dd", temperature=298.15, ntwx=500, dic_n_steps={component: 100},
            all_atoms="yes", dd_solvent_restraint=mode,
        ),
    )
    monkeypatch.setattr(sim_files, "_find_prmtop_for_masks", lambda _: window / "full.pdb")
    sim_files.sim_files_dd(ctx, [0., 1.])
    preparation = (window / "eq.in").read_text()
    production = (window / "mdin-template").read_text()
    ligand_atoms = "ATOM 2 3" if component == "f" else "ATOM 2 2"
    assert "ntr = 1," in preparation and "50\n" + ligand_atoms in preparation
    if mode == "legacy_all_atoms":
        assert "ntr = 1," in production and "50\n" + ligand_atoms in production
    else:
        assert "ntr = 0," in production and "restraint_wt = 0.0," in production
        assert "restraintmask = ''," in production and "ATOM " not in production
    assert "timask1 = ':2'," in production
    if component == "f":
        assert "ifsc = 0," in production
        assert "timask2 = ':3'," in production and "crgmask = ':3'," in production
    else:
        assert "ifsc = 1," in production and "scmask1 = ':2'," in production


def test_legacy_restraint_conversion_appends_separate_counterion_group(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prmtop = (
        repo_root
        / "tests"
        / "data"
        / "ligand_params"
        / "b74b7e78c757"
        / "lig.prmtop"
    )
    mdin = tmp_path / "mdin-test.in"
    mdin.write_text(
        "&cntrl\n"
        "  ntr = 1,\n"
        "  restraint_wt = 50,\n"
        "  restraintmask = '@1',\n"
        "/\n"
    )

    sim_files._apply_restraintmask_length_limit(
        mdin,
        prmtop,
        additional_groups=[
            (
                sim_files.CO_ALCHEMICAL_ION_RESTRAINT_TITLE,
                sim_files.CO_ALCHEMICAL_ION_RESTRAINT_FORCE,
                [2],
            )
        ],
    )

    text = mdin.read_text()
    assert "restraintmask =" not in text
    assert text.endswith(
        "&end\n"
        "Converted from restraintmask\n"
        "50\n"
        "ATOM 1 1\n"
        "END\n"
        "Co-alchemical ion positional restraint\n"
        "10\n"
        "ATOM 2 2\n"
        "END\n"
        "END\n"
    )


def test_extra_restraints_are_included_in_legacy_group_conversion(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    prmtop = repo_root / "tests" / "data" / "ligand_params" / "b74b7e78c757" / "lig.prmtop"
    assert prmtop.exists()

    mdin = tmp_path / "mdin-test.in"
    text = (
        "&cntrl\n"
        "  ntr = 1,\n"
        "  restraint_wt = 5.0,\n"
        "  restraintmask = '@1',\n"
        "/\n"
    )
    mdin.write_text(text)

    sim_files._apply_restraintmask_length_limit(mdin, prmtop, extra_restraint=("@2", 50.0))

    converted = mdin.read_text()
    assert "restraintmask =" not in converted
    assert "Converted from restraintmask\n5\nATOM 1 1\n" in converted
    assert "Extra positional restraint\n50\nATOM 2 2\n" in converted


def test_restraintmask_without_prmtop_is_left_as_mask(tmp_path: Path) -> None:
    mdin = tmp_path / "mdin-test.in"
    original = (
        "&cntrl\n"
        "  ntr = 1,\n"
        "  restraint_wt = 5.0,\n"
        "  restraintmask = '(@CA,C,N,P31 | :apo | :1) & !@H=',\n"
        "/\n"
    )
    mdin.write_text(original)

    sim_files._apply_restraintmask_length_limit(mdin, prmtop_path=None)

    assert mdin.read_text() == original


def test_write_cmass_dump_block_uses_dumpave_footer() -> None:
    handle = io.StringIO()

    sim_files._write_cmass_dump_block(handle, istep1=2500)

    assert handle.getvalue() == (
        " &wt type='DUMPFREQ', istep1=2500, /\n"
        " &wt type='END', /\n"
        "DISANG=disang.rest\n"
        "DUMPAVE=cmass.txt\n"
        "LISTIN=POUT\n"
        "LISTOUT=POUT\n"
    )


def test_apply_fe_handoff_replaces_existing_restraint_schedule(
    tmp_path: Path,
) -> None:
    mdin = tmp_path / "eq.in"
    (tmp_path / "vac.pdb").write_text(
        "HETATM    1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    3  N1  LIG A   3       2.000   0.000   0.000  1.00  0.00           N\n"
        "HETATM    4  C2  LIG A   3       3.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    5  C3  LIG A   3       4.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    mdin.write_text(
        "&cntrl\n"
        "  nmropt = 0,\n"
        "  ntr = 0,\n"
        "  restraint_wt = 50,\n"
        "  restraintmask = ':1-2',\n"
        "/\n"
        " &wt type='REST', istep1=0, istep2=100, value1=50, value2=5, /\n"
        " &wt type='DUMPFREQ', istep1=250, /\n"
        " &wt type='END', /\n"
        "DISANG=disang.rest\n"
    )

    sim_files._apply_fe_handoff_restraint(
        mdin,
        restraint_mask="(:3@N1 | :3@C2 | :3@C3) & !@H=",
        total_steps=25_000,
    )

    text = mdin.read_text()
    _assert_fe_handoff(tmp_path, steps=25_000, dum_weight=50.0)
    assert "restraintmask" not in text
    assert "value1=50" not in text
    assert "type='REST'" not in text


def test_fe_handoff_schedule_survives_legacy_group_conversion(
    tmp_path: Path,
) -> None:
    topology = tmp_path / "vac.pdb"
    topology.write_text(
        "HETATM    1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    3  C1  LIG A   3       2.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    mdin = tmp_path / "eq.in"
    mdin.write_text("&cntrl\n/\n &wt type='END', /\n")

    sim_files._apply_fe_handoff_restraint(
        mdin,
        restraint_mask="@3",
        total_steps=25_000,
    )
    before = mdin.read_text()
    sim_files._apply_restraintmask_length_limit(mdin, topology)

    text = mdin.read_text()
    _assert_fe_handoff(tmp_path, steps=25_000, dum_weight=10.0)
    assert text == before
    assert "restraintmask =" not in text
    assert "FE constant DUM positional restraint\n10\nATOM 1 2\nEND\nEND\n" in text


def test_fe_handoff_reuses_cached_topology_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = tmp_path / "vac.pdb"
    topology.write_text(
        "HETATM    1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    3  C1  LIG A   3       2.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    cache_dir = tmp_path / ".restraintmask_cache"
    load_calls: list[Path] = []
    original_load_file = sim_files.pmd.load_file

    def counted_load_file(path):
        load_calls.append(Path(path))
        return original_load_file(path)

    monkeypatch.setattr(sim_files.pmd, "load_file", counted_load_file)

    rendered: list[str] = []
    for index in range(2):
        window = tmp_path / f"z{index:02d}"
        window.mkdir()
        mdin = window / "eq.in"
        mdin.write_text("&cntrl\n  restraint_wt = 10,\n/\n")
        sim_files._apply_fe_handoff_restraint(
            mdin,
            restraint_mask="@3",
            total_steps=25_000,
            prmtop_path=topology,
            cache_dir=cache_dir,
        )
        rendered.append(mdin.read_text())

    assert load_calls == [topology]
    assert rendered[0] == rendered[1]
    cache_files = list(cache_dir.glob("fe-handoff-*.json"))
    assert len(cache_files) == 1
    cached = json.loads(cache_files[0].read_text())
    assert cached["dum_atom_indices"] == [1, 2]
    assert cached["ligand_atom_indices"] == [3]


def test_ligand_handoff_prefers_persisted_boresch_anchor_names(
    tmp_path: Path,
) -> None:
    (tmp_path / "disang.rest").write_text(
        "# Anchor atoms :1@CA :2@CA :3@CA :10@N1 :10@C2 :10@C3 comp=z\n"
    )

    mask = sim_files._ligand_handoff_restraint_mask(
        window_dir=tmp_path,
        vac_pdb=tmp_path / "missing.pdb",
        ligand_resids=(10, 20),
    )

    assert mask == (
        "(:10@N1 | :10@C2 | :10@C3 | :20@N1 | :20@C2 | :20@C3) & !@H="
    )


def test_septop_handoff_requires_four_mapped_atoms_before_using_core(
    tmp_path: Path,
) -> None:
    window_dir = tmp_path / "x00"
    seed_dir = tmp_path / "x-1"
    window_dir.mkdir()
    seed_dir.mkdir()
    guard = {
        "endpoints": {
            "ref": {
                "final": {
                    "L1": {"resolved": True, "name": "N1"},
                    "L2": {"resolved": True, "name": "C2"},
                    "L3": {"resolved": True, "name": "C3"},
                }
            },
            "alt": {
                "final": {
                    "L1": {"resolved": True, "name": "N4"},
                    "L2": {"resolved": True, "name": "C5"},
                    "L3": {"resolved": True, "name": "C6"},
                }
            },
        }
    }
    (seed_dir / "boresch_anchor_guard.json").write_text(json.dumps(guard))
    low_mapping = {
        "scmk1_cc_site_indices": [10, 11, 12],
        "scmk1_cc_solvent_indices": [20, 21, 22],
        "scmk2_cc_site_indices": [30, 31, 32],
        "scmk2_cc_solvent_indices": [40, 41, 42],
    }

    anchor_mask = sim_files._rbfe_handoff_restraint_mask(
        window_dir=window_dir,
        vac_pdb=tmp_path / "missing.pdb",
        scmask=low_mapping,
        ref_resids=(5, 6),
        alt_resids=(7, 8),
        septop=True,
    )
    core_mask = sim_files._rbfe_handoff_restraint_mask(
        window_dir=window_dir,
        vac_pdb=tmp_path / "missing.pdb",
        scmask={
            **low_mapping,
            "scmk1_cc_site_indices": [10, 11, 12, 13],
            "scmk1_cc_solvent_indices": [20, 21, 22, 23],
            "scmk2_cc_site_indices": [30, 31, 32, 33],
            "scmk2_cc_solvent_indices": [40, 41, 42, 43],
        },
        ref_resids=(5, 6),
        alt_resids=(7, 8),
        septop=True,
    )

    assert anchor_mask == (
        "(:5@N1 | :5@C2 | :5@C3 | :6@N1 | :6@C2 | :6@C3 | "
        ":7@N4 | :7@C5 | :7@C6 | :8@N4 | :8@C5 | :8@C6) & !@H="
    )
    assert core_mask == "(@10-13,20-23,30-33,40-43) & !@H="


def test_component_l_cmass_dumpfreq_is_capped() -> None:
    assert sim_files._component_l_cmass_dumpfreq(25000) == 1000
    assert sim_files._component_l_cmass_dumpfreq(500) == 500
    assert sim_files._component_l_cmass_dumpfreq(0) == 1


def test_write_l_mdin_uses_dense_cmass_dumpfreq_without_changing_ntwx(tmp_path: Path) -> None:
    src = tmp_path / "mdin-equil"
    dst = tmp_path / "mdin-template"
    src.write_text(
        "&cntrl\n"
        "  ntx = 5,\n"
        "  irest = 1,\n"
        "  ntwx = _ntwx_,\n"
        "  ntwr = _ntwr_,\n"
        "  nstlim = _num-steps_,\n"
        "  infe = _enable_infe_,\n"
        "/\n"
        " &wt type='DUMPFREQ', istep1=_ntwx_, /\n"
        " &wt type='END', /\n"
        "DISANG=disang_file.rest\n"
        "DUMPAVE=cmass.txt\n"
    )

    sim_files._write_l_mdin_from_equil_template(
        src=src,
        dst=dst,
        mol="LIG",
        replacements={
            "_ntwx_": "25000",
            "_ntwr_": "25000",
            "_enable_infe_": "0",
        },
        total_steps=250000,
        ntwx=25000,
        eq_seed=False,
        cmass_dumpfreq=25000,
    )

    text = dst.read_text()
    assert "ntwx = 25000" in text
    assert "ntwr = 25000" in text
    assert "nstlim = 250000" in text
    assert "type='DUMPFREQ', istep1=1000" in text


def test_write_l_mdin_can_chunk_production_nstlim(tmp_path: Path) -> None:
    src = tmp_path / "mdin-equil"
    dst = tmp_path / "mdin-template"
    src.write_text(
        "&cntrl\n"
        "  nstlim = _num-steps_,\n"
        "  infe = _enable_infe_,\n"
        "/\n"
    )

    sim_files._write_l_mdin_from_equil_template(
        src=src,
        dst=dst,
        mol="LIG",
        replacements={"_enable_infe_": "0"},
        total_steps=1_000_000,
        chunk_steps=250_000,
        ntwx=25_000,
        eq_seed=False,
    )

    text = dst.read_text()
    assert "! total_steps=1000000" in text
    assert "nstlim = 250000" in text


def test_write_l_mdin_can_enable_mcwat_fe(tmp_path: Path) -> None:
    src = tmp_path / "mdin-equil"
    dst = tmp_path / "mdin-template"
    src.write_text(
        "&cntrl\n"
        "  nstlim = _num-steps_,\n"
        "  mcwat = _enable_mcwat_,\n"
        "  nmd = 1000,\n"
        "  nmc = 1000,\n"
        "  mcwatmask = ':_lig_name_',\n"
        "  mcligshift = 15,\n"
        "  mcwatretry = 3000,\n"
        "  mcresstr = \"WAT\",\n"
        "  infe = _enable_infe_,\n"
        "/\n"
    )

    sim_files._write_l_mdin_from_equil_template(
        src=src,
        dst=dst,
        mol="LIG",
        replacements={"_enable_infe_": "0"},
        total_steps=1_000_000,
        chunk_steps=250_000,
        ntwx=25_000,
        eq_seed=False,
        mcwat_fe_mask=":291",
    )

    text = dst.read_text()
    assert "  mcwat = 1,\n" in text
    assert "  nmd = 1000,\n" in text
    assert "  nmc = 1000,\n" in text
    assert "  mcwatmask = \":291\",\n" in text
    assert "  mcligshift = 15,\n" in text
    assert "  mcwatretry = 3000,\n" in text
    assert "  mcresstr = \"WAT\",\n" in text


def test_modern_fe_templates_do_not_enable_infe() -> None:
    template_dir = Path(sim_files.__file__).resolve().parents[1] / "templates" / "amber_files_orig"

    for name in ("mini-uno", "mini-unorest", "mini-unorest-dd", "mini-unorest-lig", "mini-ex"):
        content = (template_dir / name).read_text()
        assert "  infe = 1," not in content
        assert "  infe = 0," in content


def test_mini_writers_force_shake_constraints(
    tmp_path: Path,
) -> None:
    src = tmp_path / "mini.in"
    fe_dst = tmp_path / "fe-mini.in"
    fe_eq_dst = tmp_path / "fe-mini-eq.in"
    eq_dst = tmp_path / "eq-mini.in"
    src.write_text(
        "&cntrl\n"
        "  ntf = 1,\n"
        "  ntc = 1,\n"
        "  restraintmask = ':_lig_name_',\n"
        "/\n"
    )

    sim_files._sub_write_fe_mini(src, fe_dst, {"_lig_name_": "LIG"})
    sim_files._sub_write_fe_mini(src, fe_eq_dst, {"_lig_name_": "LIG"})
    sim_files._sub_write_fe_mini(src, eq_dst, {"_lig_name_": "LIG"})

    assert "  ntf = 2," in fe_dst.read_text()
    assert "  ntc = 2," in fe_dst.read_text()
    assert "  ntf = 2," in fe_eq_dst.read_text()
    assert "  ntc = 2," in fe_eq_dst.read_text()
    assert "  ntf = 2," in eq_dst.read_text()
    assert "  ntc = 2," in eq_dst.read_text()


def test_modern_templates_use_dumpave_not_pmd() -> None:
    template_dir = Path(sim_files.__file__).resolve().parents[1] / "templates" / "amber_files_orig"
    template_names = (
        "eqnpt-appear.in",
        "eqnpt-disappear.in",
        "eqnpt-eq.in",
        "eqnpt-lig.in",
        "eqnpt-water-eq.in",
        "eqnpt-water.in",
        "eqnpt-uno-eq.in",
        "eqnpt-uno.in",
        "eqnpt.in",
        "eqnpt0-lig.in",
        "eqnpt0-uno.in",
        "eqnpt0-water.in",
        "eqnpt0.in",
        "eqnvt.in",
        "mdin-equil",
        "mini-ex",
        "mini-uno",
        "mini-unorest",
        "mini-unorest-dd",
        "mini-unorest-lig",
        "mini.in",
    )

    for name in template_names:
        content = (template_dir / name).read_text()
        assert "&pmd" not in content
        assert "output_file = 'cmass.txt'" not in content
        assert "cv_file = 'cv.in'" not in content
        assert "DUMPAVE=cmass.txt" in content
        assert "LISTIN=POUT" in content
        assert "LISTOUT=POUT" in content


def test_sim_files_source_has_no_infe_one_writes() -> None:
    content = Path(sim_files.__file__).read_text()
    assert 'mdin.write("  infe = 1,\\n")' not in content
    assert 'mdin.write(" &pmd \\n")' not in content
    assert "DUMPAVE=cmass.txt" in content


def test_maybe_extra_mask_uses_absolute_indices_for_all_selected_atoms(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    build_dir = tmp_path / "build"
    work.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    (work / "full.pdb").write_text(
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CB  ALA A  10       1.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  C1  LIG B 900       2.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    4  H1  LIG B 900       3.000   0.000   0.000  1.00  0.00           H\n"
        "TER\nEND\n"
    )

    ctx = SimpleNamespace(
        extra={
            "extra_restraints": "name CB or resname LIG",
            "extra_restraint_fc": 12.5,
        },
        win=-1,
        equil_dir=work,
        build_dir=build_dir,
    )

    mask, force_const = sim_files._maybe_extra_mask(ctx, work, resid_shift=2)

    assert mask == "@2-4"
    assert force_const == pytest.approx(12.5)
    saved = json.loads((work / "extra_restraints.json").read_text())
    assert saved["mask"] == "@2-4"
    assert saved["selection"] == "name CB or resname LIG"


def test_maybe_extra_mask_resolves_current_window_atoms_and_weight(tmp_path: Path) -> None:
    equil_dir = tmp_path / "equil"
    equil_dir.mkdir(parents=True, exist_ok=True)
    (equil_dir / "extra_restraints.json").write_text(
        json.dumps({"mask": "@9", "force_const": 9.0})
    )

    ctx = SimpleNamespace(
        extra={"extra_restraints": "resid 10"},
        win=0,
        equil_dir=equil_dir,
        build_dir=tmp_path / "build",
    )
    window = tmp_path / "z00"
    window.mkdir()
    (window / "full.pdb").write_text(
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C\nEND\n"
    )
    mask, force_const = sim_files._maybe_extra_mask(ctx, window)
    assert mask == "@1"
    assert force_const == pytest.approx(10.0)


def test_sim_files_y_uses_only_first_dum_atom_position_restraint(tmp_path: Path) -> None:
    windows_dir = tmp_path / "y00"
    amber_dir = tmp_path / "amber"
    windows_dir.mkdir(parents=True)
    amber_dir.mkdir(parents=True)

    (windows_dir / "vac.pdb").write_text(
        "ATOM      1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      2  C1  LIG A   2       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C2  LIG A   2       3.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )

    (amber_dir / "mini-unorest-lig").write_text(
        "&cntrl\n"
        "  nmropt = 1,\n"
        "  restraintmask = '(:_lig_name_ | @Na+,Cl-) & !@H=',\n"
        "/\n"
    )
    (amber_dir / "mini.in").write_text("_lig_name_\n")
    (amber_dir / "eqnpt-lig.in").write_text("_temperature_ _lig_name_\n")
    (amber_dir / "eqnpt0-lig.in").write_text("_temperature_ _lig_name_\n")
    (amber_dir / "mdin-unorest-lig").write_text(
        "&cntrl\n"
            "  ntx = 5,\n"
            "  irest = 1,\n"
            "  ntwx = 250,\n"
            "  nstlim = _num-steps_,\n"
        "  dt = _step_,\n"
        "  nmropt = 1,\n"
        "  restraintmask = ':1',\n"
        "/\n"
    )

    ctx = SimpleNamespace(
        residue_name="LIG",
        window_dir=windows_dir,
        amber_dir=amber_dir,
        win=0,
        sim=SimpleNamespace(temperature=300.0, dic_n_steps={"y": 5000}, ntwx=250),
    )

    sim_files.sim_files_y(ctx, [0.0])

    mini_text = (windows_dir / "mini.in").read_text()
    eq_text = (windows_dir / "eq.in").read_text()
    template_text = (windows_dir / "mdin-template").read_text()

    assert "nmropt = 1" in mini_text
    assert ":LIG" in mini_text
    assert "@2" not in mini_text
    assert "nmropt = 1" in eq_text
    assert "nstlim = 10000" in eq_text
    assert "restraintmask" not in eq_text
    assert "@CA" not in eq_text
    _assert_fe_handoff(
        windows_dir,
        steps=50_000,
        dum_weight=10.0,
        dum_atom_range="1 1",
        dum_atom_indices=[1],
    )
    assert "restraintmask = '@1'" in template_text
    assert "@2" not in template_text
    assert "nmropt = 1" in template_text

    scaffold_dir = tmp_path / "y-1"
    scaffold_dir.mkdir()
    (scaffold_dir / "vac.pdb").write_text((windows_dir / "vac.pdb").read_text())
    ctx.window_dir = scaffold_dir
    ctx.win = -1
    sim_files.sim_files_y(ctx, [0.0, 1.0])

    scaffold_eq = (scaffold_dir / "eq.in").read_text()
    assert (scaffold_dir / "eqnpt_eq.in").exists()
    assert "nstlim = 100000" in scaffold_eq
    assert "ntwx = 10000" in scaffold_eq
    assert "dynlmb = 0.1111111111111111" in scaffold_eq
    assert "ntave = 10000" in scaffold_eq
    assert "ntwprt" not in scaffold_eq


@pytest.mark.parametrize("dec_method", ["sdr", "dd"])
def test_sim_files_z_keeps_bulk_ligand_first_atom_out_of_mdin_template(
    tmp_path: Path, dec_method: str,
) -> None:
    windows_dir = tmp_path / "z00"
    amber_dir = tmp_path / "amber"
    windows_dir.mkdir(parents=True)
    amber_dir.mkdir(parents=True)

    (windows_dir / "vac.pdb").write_text(
        "ATOM      1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      3  C1  LIG A   3       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  C2  LIG A   3       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  C1  LIG A   4       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      6  C2  LIG A   4       5.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    (windows_dir / "full.pdb").write_text(
        "ATOM      1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      3  C1  LIG A   3       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  C2  LIG A   3       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  C1  LIG A   4       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      6  C2  LIG A   4       5.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      7 Na+  Na+ A   5       6.000   0.000   0.000  1.00  0.00          NA\n"
        "ATOM      8 Cl-  Cl- A   6       7.000   0.000   0.000  1.00  0.00          CL\n"
        "ATOM      9  O   WAT A   7       8.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    (amber_dir / "mdin-unorest").write_text(
        "&cntrl\n"
        "  ntx = 5,\n"
        "  irest = 1,\n"
        "  ntwx = _ntwx_,\n"
        "  ntwprt = _num-atoms_,\n"
        "  nstlim = _num-steps_,\n"
        "  dt = _step_,\n"
        "  restraint_wt = 50.0,\n"
        "  restraintmask = ':1-2',\n"
        "/\n"
    )
    (amber_dir / "mdin-unorest-dd").write_text(
        (amber_dir / "mdin-unorest").read_text()
    )
    (amber_dir / "mini-unorest").write_text(
        "&cntrl\n"
        "  restraintmask = '(@CA,C,N,P31,Na+,Cl- | :_lig_name_ | :2) & !@H=',\n"
        "/\n"
    )
    (amber_dir / "mini-unorest-dd").write_text(
        (amber_dir / "mini-unorest").read_text()
    )
    (amber_dir / "mini.in").write_text("_lig_name_\n")
    (amber_dir / "eqnpt0-uno.in").write_text("_temperature_ _lig_name_\n")
    (amber_dir / "eqnpt-uno.in").write_text("_temperature_ _lig_name_\n")
    (amber_dir / "eqnpt-uno-eq.in").write_text("_temperature_ _lig_name_ _non_loop_\n")

    ctx = SimpleNamespace(
        working_dir=tmp_path / "work_unused",
        window_dir=windows_dir,
        amber_dir=amber_dir,
        system_root=tmp_path / "system_unused",
        build_dir=tmp_path / "build_unused",
        residue_name="LIG",
        comp="z",
        win=0,
        extra={"infe": 0},
        sim=SimpleNamespace(
            temperature=300.0,
            dic_n_steps={"z": 4000},
            ntwx=250,
            all_atoms="no",
            dec_method=dec_method,
            mcwat_fe="yes",
        ),
    )

    original_resolve = sim_files._resolve_non_loop_mask
    try:
        sim_files._resolve_non_loop_mask = lambda *args, **kwargs: ":1"
        sim_files.sim_files_z(ctx, [0.0])
    finally:
        sim_files._resolve_non_loop_mask = original_resolve

    eq_text = (windows_dir / "eq.in").read_text()
    template_text = (windows_dir / "mdin-template").read_text()
    mini_text = (windows_dir / "mini.in").read_text()

    assert "restraintmask" not in eq_text
    assert "@CA" not in eq_text
    assert "nstlim = 5000" in eq_text
    assert "ntwx = 0" in eq_text
    _assert_fe_handoff(
        windows_dir,
        steps=25_000,
        dum_weight=10.0 if dec_method == "sdr" else 0.2,
    )

    assert "restraintmask = ':1-2'," in template_text
    assert "@5" not in template_text
    assert "ntwprt = 8" in template_text
    assert "  mcwat = 1,\n" in template_text
    assert "  nmd = 1000,\n" in template_text
    assert "  nmc = 1000,\n" in template_text
    assert "  mcwatmask = \":3\",\n" in template_text
    assert "  mcligshift = 15,\n" in template_text
    assert "  mcwatretry = 3000,\n" in template_text
    assert "  mcresstr = \"WAT\",\n" in template_text

    assert ":LIG" in mini_text
    assert "@5" not in mini_text

    scaffold_dir = tmp_path / f"z-{dec_method}-1"
    scaffold_dir.mkdir()
    for name in ("vac.pdb", "full.pdb"):
        (scaffold_dir / name).write_text((windows_dir / name).read_text())
    ctx.window_dir = scaffold_dir
    ctx.win = -1
    sim_files.sim_files_z(ctx, [0.0, 1.0])

    scaffold_eq = (scaffold_dir / "eq.in").read_text()
    assert "nstlim = 100000" in scaffold_eq
    assert "ntwx = 10000" in scaffold_eq
    assert "dynlmb = 0.1111111111111111" in scaffold_eq
    assert "ntave = 10000" in scaffold_eq
    assert "ntwprt" not in scaffold_eq


def test_sim_files_d_sdr_uses_three_copy_charge_balanced_masks(
    tmp_path: Path,
) -> None:
    windows_dir = tmp_path / "d-1"
    amber_dir = tmp_path / "amber"
    windows_dir.mkdir(parents=True)
    amber_dir.mkdir(parents=True)

    (windows_dir / "vac.pdb").write_text(
        "ATOM      1  C1  LIG A  10       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C2  LIG A  10       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C1  LIG A  30       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  C2  LIG A  30       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  C1  LIG A  20       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      6  C2  LIG A  20       3.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    (amber_dir / "mdin-diff-sdr").write_text(
        "&cntrl\n"
        "  ntx = 5,\n"
        "  irest = 1,\n"
        "  ntwx = _ntwx_,\n"
        "  ntwprt = _num-atoms_,\n"
        "  nstlim = _num-steps_,\n"
        "  dt = _step_,\n"
        "  nmropt = 1,\n"
        "  restraint_wt = 50.0,\n"
        "  restraintmask = ':1-2',\n"
        "  icfe = 1,\n"
        "  clambda = lbd_val,\n"
        "  timask1 = ':mk1',\n"
        "  timask2 = ':mk2',\n"
        "  scmask1=':mk1',\n"
        "  scmask2=':mk2',\n"
        "  crgmask = ':mk3',\n"
        "  gti_bat_sc      = 1,\n"
        "/\n"
    )
    (amber_dir / "mini-diff-sdr").write_text(
        "&cntrl\n"
        "  restraintmask = ':_lig_name_',\n"
        "  timask1 = ':mk1',\n"
        "  timask2 = ':mk2',\n"
        "  scmask1=':mk1',\n"
        "  scmask2=':mk2',\n"
        "  crgmask = ':mk3',\n"
        "  gti_bat_sc      = 1,\n"
        "/\n"
    )
    (amber_dir / "eqnpt0-uno.in").write_text(
        "&cntrl\n"
        "  nmropt = 0,\n"
        "  temp0 = _temperature_,\n"
        "  ntp = 3,\n"
        "  csurften = 3,\n"
        "  restraintmask = ':_lig_name_',\n"
        "  mcwat = 1,\n"
        "/\n"
    )
    (amber_dir / "eqnpt-uno.in").write_text(
        "&cntrl\n"
        "  nmropt = 0,\n"
        "  temp0 = _temperature_,\n"
        "  ntp = 3,\n"
        "  csurften = 3,\n"
        "  restraintmask = ':_lig_name_',\n"
        "  mcwat = 1,\n"
        "/\n"
    )
    (amber_dir / "eqnpt-uno-eq.in").write_text(
        "&cntrl\n"
        "  nmropt = 0,\n"
        "  temp0 = _temperature_,\n"
        "  ntp = 3,\n"
        "  csurften = 3,\n"
        "  restraintmask = '((@CA & _non_loop_) | :_lig_name_) & !@H=',\n"
        "  mcwat = 1,\n"
        "/\n"
    )

    ctx = SimpleNamespace(
        working_dir=tmp_path / "work_unused",
        window_dir=windows_dir,
        amber_dir=amber_dir,
        system_root=tmp_path / "system_unused",
        build_dir=tmp_path / "build_unused",
        residue_name="LIG",
        comp="d",
        win=-1,
        extra={"infe": 0},
        sim=SimpleNamespace(
            temperature=300.0,
            dic_n_steps={"d": 4000},
            ntwx=250,
            all_atoms="no",
            dec_method="sdr",
        ),
    )

    original_resolve = sim_files._resolve_non_loop_mask
    try:
        sim_files._resolve_non_loop_mask = lambda *args, **kwargs: ":1"
        sim_files.sim_files_z(ctx, [0.0, 0.5, 1.0])
    finally:
        sim_files._resolve_non_loop_mask = original_resolve

    template_text = (windows_dir / "mdin-template").read_text()
    mini_text = (windows_dir / "mini.in").read_text()
    eq_text = (windows_dir / "eq.in").read_text()
    eqnpt0_text = (windows_dir / "eqnpt0.in").read_text()
    eqnpt_text = (windows_dir / "eqnpt.in").read_text()

    assert "timask1 = ':10,20'" in template_text
    assert "timask2 = ':30'" in template_text
    assert "scmask1=':10'" in template_text
    assert "scmask2=''" in template_text
    assert "crgmask = ':20'" in template_text
    assert "gti_bat_sc      = 1" in template_text
    assert "ti_vdw_mask" not in template_text
    assert "restraintmask = '(:30,20) & !@H='" in template_text
    assert "@CA" not in template_text
    assert "nmropt = 1" in template_text
    assert ":LIG" not in template_text
    assert "mcwat" not in template_text

    assert "timask1 = ':10,20'" in mini_text
    assert "timask2 = ':30'" in mini_text
    assert "scmask1=':10'" in mini_text
    assert "scmask2=''" in mini_text
    assert "crgmask = ':20'" in mini_text
    assert "gti_bat_sc      = 1" in mini_text
    assert "ti_vdw_mask" not in mini_text
    assert "restraintmask = '(@CA,C,N,P31 | :30,20) & !@H='" in mini_text
    assert ":LIG" not in mini_text

    assert "mcwat" not in eq_text
    assert "mcwatmask" not in eq_text
    assert "nmropt = 1" in eq_text
    assert "gti_bat_sc      = 1" in eq_text
    assert "restraintmask = '((@CA & :1) | :30,20) & !@H='" in eq_text
    assert ":LIG" not in eq_text
    assert "ntp = 1" in eqnpt0_text
    assert "csurften = 0" in eqnpt0_text
    assert "nmropt = 1" in eqnpt0_text
    assert "restraintmask = '(@CA,C,N,P31 | :30,20) & !@H='" in eqnpt0_text
    assert "ntp = 1" in eqnpt_text
    assert "csurften = 0" in eqnpt_text
    assert "nmropt = 1" in eqnpt_text
    assert "restraintmask = '(@CA,C,N,P31 | :30,20) & !@H='" in eqnpt_text
    assert "timask1 = ':10,20'" in eqnpt_text
    assert "timask2 = ':30'" in eqnpt_text
    assert "scmask1=':10'" in eqnpt_text
    assert "scmask2=''" in eqnpt_text
    assert "crgmask = ':20'" in eqnpt_text
    assert "gti_bat_sc      = 1" in eqnpt_text
    assert "nstlim = 100000" in eq_text
    assert "dynlmb = 0.1111111111111111" in eq_text
    assert "mbar_states = 03" in eq_text
    assert "FE target-window handoff" not in eq_text
    assert "type='REST'" not in eq_text


def test_abfe_diff_d_run_file_uses_ten_seed_lambda_states(tmp_path: Path) -> None:
    window_dir = tmp_path / "d-1"
    ctx = SimpleNamespace(
        window_dir=window_dir,
        ligand="lig",
        comp="d",
        win=-1,
        sim=SimpleNamespace(hmr="yes", system_name="sys", fe_type="uno_rest_diff"),
    )

    runfiles.write_fe_run_file(ctx, [0.0, 0.5, 1.0])

    run_local = (window_dir / "run-local.bash").read_text()
    assert (
        "lambda_eq_list=(0.0000 0.1111 0.2222 0.3333 0.4444 "
        "0.5556 0.6667 0.7778 0.8889 1.0000)"
    ) in run_local
    assert "lambda_set_list=(0.0000 0.5000 1.0000)" in run_local
    assert "RBFE minimization seed" in run_local
    assert "eq_init.rst7" in run_local
    assert "cd ../d-1" in run_local
    assert "Equilibration stage 0" not in run_local


def test_sim_files_x_uses_first_atoms_for_solvent_ligand_position_restraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sim_files, "_resolve_non_loop_mask", lambda *args, **kwargs: ":1")

    work_dir = tmp_path / "work"
    windows_dir = work_dir / "x00"
    build_dir = work_dir / "x_build_files"
    amber_dir = tmp_path / "amber"
    equil_dir = work_dir / "x-1"
    windows_dir.mkdir(parents=True)
    build_dir.mkdir(parents=True)
    amber_dir.mkdir(parents=True)
    equil_dir.mkdir(parents=True)

    (build_dir / "anchors.json").write_text(
        json.dumps(
            {
                "P1": ":1@CA",
                "P2": ":2@CA",
                "P3": ":3@CA",
                "L1": ":4@C1",
                "L2": ":4@C2",
                "L3": ":4@C3",
                "lig_res": "1",
            }
        )
    )
    (equil_dir / "scmask.json").write_text(
        json.dumps(
                {
                    "scmk1_all_indices": [3, 7, 8],
                    "scmk1_cc_solvent_indices": [7],
                    "scmk1_cc_site_indices": [3],
                    "scmk2_all_indices": [4, 5, 6],
                    "scmk2_cc_solvent_indices": [4],
                    "scmk2_cc_site_indices": [6],
            }
        )
    )
    (windows_dir / "vac.pdb").write_text(
        "ATOM      1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      3  C1  REF A   3       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  C1  REF A   4       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  C2  REF A   4       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      6  C1  ALT A   5       5.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      7  C3  ALT A   6       6.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      8  C4  ALT A   6       7.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    (windows_dir / "full.pdb").write_text(
        "ATOM      1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      3  C1  REF A   3       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  C1  REF A   4       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5  C2  REF A   4       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      6  C1  ALT A   5       5.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      7  C3  ALT A   6       6.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      8  C4  ALT A   6       7.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      9 Na+  Na+ A   7       8.000   0.000   0.000  1.00  0.00          NA\n"
        "ATOM     10 Cl-  Cl- A   8       9.000   0.000   0.000  1.00  0.00          CL\n"
        "ATOM     11  O   WAT A   9      10.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    (amber_dir / "mdin-ex").write_text(
        "&cntrl\n"
        "  ntx = 5,\n"
        "  irest = 1,\n"
        "  ntwx = 100,\n"
        "  ntwprt = _num-atoms_,\n"
        "  dt = _step_,\n"
        "  nmropt = 0,\n"
        "  restraint_wt = 50.0,\n"
        "  restraintmask = ':1-2',\n"
        "/\n"
    )
    (amber_dir / "mini-ex").write_text(
        "&cntrl\n"
        "  ntf = 1,\n"
        "  ntc = 1,\n"
        "  restraintmask = '(@CA,C,N,P31,Na+,Cl- | :_lig1_name_ | :_lig2_name_ | :2) & !@H=',\n"
        "/\n"
    )

    ctx = SimpleNamespace(
        comp="x",
        residue_name="REF",
        extra={"residue_alt": "ALT"},
        working_dir=work_dir,
        window_dir=windows_dir,
        amber_dir=amber_dir,
        win=0,
        build_dir=tmp_path / "build_unused",
        system_root=tmp_path / "system_unused",
        sim=SimpleNamespace(
            temperature=300.0,
            dic_n_steps={"x": 4000},
            ntwx=250,
            all_atoms="no",
        ),
    )

    sim_files.sim_files_x(ctx, [0.0])

    eq_text = (windows_dir / "eq.in").read_text()
    template_text = (windows_dir / "mdin-template").read_text()
    mini_text = (windows_dir / "mini.in").read_text()
    mini_eq_text = (windows_dir / "mini_eq.in").read_text()

    assert "restraintmask" not in eq_text
    assert "@CA" not in eq_text
    assert "nmropt = 1" in eq_text
    _assert_fe_handoff(windows_dir, steps=25_000, dum_weight=5.0)

    assert "(:1-2 | @7 | @4) & !@H=" in template_text
    assert "ntwprt = 10" in template_text

    assert ":REF" in mini_text
    assert ":ALT" in mini_text
    assert "  ntf = 1," in mini_text
    assert "  ntc = 2," in mini_text
    assert re.search(r"\|\s*@3\s*\|", mini_text) is None

    assert ":REF" in mini_eq_text
    assert ":ALT" in mini_eq_text
    assert "  ntf = 2," in mini_eq_text
    assert "  ntc = 2," in mini_eq_text
    assert re.search(r"\|\s*@3\s*\|", mini_eq_text) is None


def test_sim_files_x_septop_enables_lambda_dependent_boresch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sim_files, "_resolve_non_loop_mask", lambda *args, **kwargs: ":1")

    work_dir = tmp_path / "work"
    windows_dir = work_dir / "x00"
    amber_dir = tmp_path / "amber"
    equil_dir = work_dir / "x-1"
    windows_dir.mkdir(parents=True)
    amber_dir.mkdir(parents=True)
    equil_dir.mkdir(parents=True)

    (equil_dir / "scmask.json").write_text(
        json.dumps(
            {
                "scmk1_all_indices": [3, 7],
                "scmk1_cc_solvent_indices": [],
                "scmk1_cc_site_indices": [],
                "scmk2_all_indices": [4, 6],
                "scmk2_cc_solvent_indices": [],
                "scmk2_cc_site_indices": [],
            }
        )
    )
    (windows_dir / "vac.pdb").write_text(
        "ATOM      1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      2  Pb  DUM A   2       1.000   0.000   0.000  1.00  0.00          PB\n"
        "ATOM      3  C1  REF A   3       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  C1  REF A   4       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      5 Na+  Na+ A   5       2.000   2.000   3.000  1.00  0.00          NA\n"
        "ATOM      6  C1  ALT A   6       4.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      7  C1  ALT A   7       5.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    (amber_dir / "mdin-ex").write_text(
        "&cntrl\n"
        "  ntx = 5,\n"
        "  irest = 1,\n"
        "  ntwx = 100,\n"
        "  ntwprt = 10,\n"
        "  dt = _step_,\n"
        "  nmropt = 1,\n"
        "  restraint_wt = 50.0,\n"
        "  restraintmask = ':1-2',\n"
        "  timask1 = 'timk1',\n"
        "  timask2 = 'timk2',\n"
        "  scmask1='scmk1',\n"
        "  scmask2='scmk2',\n"
        "  gti_vdw_exp     = 2\n"
        "/\n"
    )
    (amber_dir / "mini-ex").write_text(
        "&cntrl\n"
        "  ntf = 1,\n"
        "  ntc = 1,\n"
        "  nmropt = 1,\n"
        "  restraintmask = ':_lig1_name_ | :_lig2_name_',\n"
        "  gti_vdw_exp     = 2\n"
        "/\n"
    )

    ctx = SimpleNamespace(
        comp="x",
        residue_name="REF",
        extra={"residue_alt": "ALT"},
        working_dir=work_dir,
        window_dir=windows_dir,
        amber_dir=amber_dir,
        win=0,
        build_dir=tmp_path / "build_unused",
        system_root=tmp_path / "system_unused",
        sim=SimpleNamespace(
            fe_type="relative_septop",
            temperature=300.0,
            dic_n_steps={"x": 4000},
            ntwx=250,
            all_atoms="no",
        ),
    )

    sim_files.sim_files_x(ctx, [0.0, 1.0])

    eq_text = (windows_dir / "eq.in").read_text()
    template_text = (windows_dir / "mdin-template").read_text()

    assert "timask1 = ':3,7'" in template_text
    assert "timask2 = ':4,6'" in template_text
    assert "nmropt = 1" in eq_text
    assert "gti_bat_sc      = 1" in eq_text
    assert "gti_bat_sc      = 1" in template_text
    mini_text = (windows_dir / "mini.in").read_text()
    mini_eq_text = (windows_dir / "mini_eq.in").read_text()
    assert "gti_bat_sc      = 1" in mini_text
    assert "  ntf = 1," in mini_text
    assert "  ntc = 2," in mini_text
    assert "  ntf = 2," in mini_eq_text
    assert "  ntc = 2," in mini_eq_text
    assert "scmask1='@3,7'" in eq_text
    assert "scmask2='@4,6'" in eq_text
    assert "scmask1='@3,7'" in template_text
    assert "scmask2='@4,6'" in template_text
    assert "restraintmask" not in eq_text
    assert "@CA" not in eq_text
    _assert_fe_handoff(windows_dir, steps=25_000, dum_weight=5.0)
    assert "(:1-2 | @7 | @4) & !@H=" in template_text
    assert (windows_dir / "lambda.sch").read_text() == (
        "TypeRestBA, smooth_step2, symmetric, 1.0, 0.0\n"
    )


@pytest.mark.parametrize("codes", ["-HHHH", "--HHHH-"])
def test_non_loop_mask_uses_actual_amber_ids_after_multiple_caps(tmp_path, codes):
    ctx = _ctx(tmp_path, with_manifest=True, dssp_results=[list(codes)])
    (ctx.build_dir / "protein_renum.txt").write_text(
        "ACE  10 ACE 1\nALA  11 ALA 2\nNME  12 NME 3\nACE B 21 ACE 4\n"
        "ALA B 22 ALA 5\nALA B 23 ALA 6\nALA B 24 ALA 7\nALA B 25 ALA 8\nNME B 26 NME 9\n"
    )
    assert sim_files._resolve_non_loop_mask(ctx, shift=2) == ":6-9"


def test_sampled_x_masks_reject_archived_solvent_substitution(tmp_path):
    from batter.utils.sdr import validate_sampled_x_masks

    window, scaffold = tmp_path / "x00", tmp_path / "x-1"
    window.mkdir()
    scaffold.mkdir()
    records = [
        f"ATOM  {i:5}  {atom:<3} {res:3} A{i:4}    {i:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00           C"
        for i, (res, atom) in enumerate(
            [("DUM", "DU"), ("REF", "C1"), ("REF", "C1"), ("COF", "CA"),
             ("ALT", "C1"), ("ALT", "C1")], 1
        )
    ]
    (scaffold / "vac.pdb").write_text("\n".join([*records, "END"]) + "\n")
    (scaffold / "scmask.json").write_text(json.dumps({
        "scmk1_all_indices": [2, 6], "scmk2_all_indices": [3, 5],
    }))
    output = window / "md-01.out"
    output.write_text("timask1=':2,6', timask2=':3,5', scmask1='@2,6', scmask2='@3,5'\n")
    assert validate_sampled_x_masks(output)
    output.write_text("timask1=':2,5', timask2=':3,4'\n")
    with pytest.raises(ValueError, match="sampled RBFE masks"):
        validate_sampled_x_masks(output)
    output.write_text("timask1=':2,6', timask2=':3,5', scmask1='@4', scmask2='@3,5'\n")
    with pytest.raises(ValueError, match="soft-core region"):
        validate_sampled_x_masks(output)
    output.write_text("timask1=':2,6'\n")
    assert not validate_sampled_x_masks(output)


def test_sdr_minimum_requires_both_executed_regions_and_honors_configured_drms(tmp_path):
    from batter.utils.amber_controls import check_sdr_minimum, final_amber_minima

    stored = (Path(__file__).parent / "data/fe_finished/executions/rep1/simulations/G1I/fe/z/z00/mini.in.out")
    data = stored.read_text()
    rows = final_amber_minima(data, ti=True)
    assert len(rows) == 2
    assert rows[0]["rms_kcal_mol_angstrom"] == pytest.approx(0.25043)
    with pytest.raises(ValueError, match="one or both TI regions"):
        final_amber_minima(data[:data.rindex("| TI region  2")], ti=True)
    deck = tmp_path / "mini.in"
    deck.write_text("&cntrl\n icfe=1, drms=0.239005736, /\n")
    with pytest.raises(ValueError, match="RMS force"):
        check_sdr_minimum(stored, deck)
    deck.write_text("&cntrl\n icfe=1, /\n")
    check_sdr_minimum(stored, deck)
    first, second = data.rsplit("| TI region  2", 1)
    with pytest.raises(ValueError, match="Invalid final energy or gradient"):
        final_amber_minima(first+"| TI region  2"+second.replace("2.5043E-01", "NaN"), ti=True)


def test_staged_sdr_minimizations_relax_hydrogens_and_target_force(tmp_path):
    for name in ("mini.in", "mini_eq.in"):
        (tmp_path / name).write_text("&cntrl\n  ntc=2,\n ntf = 2,\n maxcyc = 2000,\n/\n")
    sim_files._staged_sdr_minimizations(SimpleNamespace(equilibration_profile="az_mdrun"), tmp_path)
    for name in ("mini.in", "mini_eq.in"):
        mdin = (tmp_path / name).read_text()
        assert "ntc=1" in mdin and "ntf = 1" in mdin
        assert "maxcyc = 5000, drms=0.239005736" in mdin
