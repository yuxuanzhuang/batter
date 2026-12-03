from __future__ import annotations

import json
from pathlib import Path

from batter.config.simulation import SimulationConfig
from batter.exec.handlers.fe_analysis import analyze_handler
from batter.pipeline.step import Step
from batter.systems.core import SimSystem, SystemMeta


def _sim_cfg() -> SimulationConfig:
    return SimulationConfig.model_validate(
        {
            "system_name": "sys",
            "fe_type": "rest",
            "components": ["z", "x"],
            "component_lambdas": {"x": [0.0, 1.0]},
            "lambdas": [0.0, 1.0],
            "eq_steps": 1000,
            "n_bootstraps": 16,
            "buffer_x": 15.0,
            "buffer_y": 15.0,
            "buffer_z": 15.0,
        }
    )


def test_analyze_handler_rbfe_pair_forces_x_and_writes_summary(
    tmp_path: Path, monkeypatch
) -> None:
    pair_root = tmp_path / "simulations" / "transformations" / "A~B"
    (pair_root / "fe" / "x").mkdir(parents=True, exist_ok=True)

    called = {}

    def _fake_analyze_lig_task(**kwargs):
        called.update(kwargs)
        results_dir = Path(kwargs["lig_path"]) / "Results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "Results.dat").write_text("x\t1.00\t0.10\nTotal\t1.00\t0.10\n")
        (results_dir / "fe_timeseries.json").write_text(
            json.dumps({"fe_value": [1.0], "fe_std": [0.1]})
        )
        (results_dir / "fe_timeseries.png").write_bytes(b"png")

    monkeypatch.setattr(
        "batter.exec.handlers.fe_analysis.analyze_lig_task", _fake_analyze_lig_task
    )

    system = SimSystem(
        name="sys:A~B:run",
        root=pair_root,
        meta=SystemMeta.from_mapping(
            {
                "ligand": "A~B",
                "residue_name": "AAA",
                "mode": "RBFE",
                "pair_id": "A~B",
                "ligand_ref": "A",
                "ligand_alt": "B",
            }
        ),
    )

    res = analyze_handler(
        Step(name="analyze"),
        system,
        {"sim": _sim_cfg()},
    )

    assert called["components"] == ["x"]
    assert called["n_bootstraps"] == 16
    summary = pair_root / "fe" / "Results" / "rbfe_pair_summary.json"
    assert summary.exists()
    payload = json.loads(summary.read_text())
    assert payload["pair_id"] == "A~B"
    assert payload["ligand_ref"] == "A"
    assert payload["ligand_alt"] == "B"
    assert payload["total_dg_kcal_mol"] == 1.0
    assert payload["components"] == ["x"]
    assert "rbfe_pair_summary_json" in res.artifacts


def test_analyze_handler_treats_rocklin_no_as_false(tmp_path: Path, monkeypatch) -> None:
    ligand_root = tmp_path / "simulations" / "LIG"
    (ligand_root / "fe" / "z").mkdir(parents=True)
    (ligand_root / "fe" / "y").mkdir()

    called = {}

    def _fake_analyze_lig_task(**kwargs):
        called.update(kwargs)
        results_dir = Path(kwargs["lig_path"]) / "Results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "Results.dat").write_text("Total\t-1.00\t0.10\n")

    monkeypatch.setattr(
        "batter.exec.handlers.fe_analysis.analyze_lig_task", _fake_analyze_lig_task
    )

    sim_cfg = _sim_cfg().model_copy(
        update={"components": ["z", "y"], "rocklin_correction": "no"}
    )
    system = SimSystem(
        name="sys:LIG:run",
        root=ligand_root,
        meta=SystemMeta.from_mapping(
            {"ligand": "LIG", "residue_name": "LIG"}
        ),
    )

    analyze_handler(Step(name="analyze"), system, {"sim": sim_cfg})

    assert called["rocklin_correction"] is False


def test_analysis_does_not_export_partial_cycle_as_binding_energy(tmp_path):
    root = tmp_path / "LIG"
    (root / "fe/z").mkdir(parents=True)
    system = SimSystem(name="sys:LIG:test", root=root, meta=SystemMeta.from_mapping({"ligand": "LIG"}))
    sim = _sim_cfg().model_copy(update={"fe_type": "uno_dd"})
    old = root / "fe/Results"
    old.mkdir()
    (root / "fe/analyze.ok").touch()
    (old / "Results.dat").write_text("Total -10 1\n")
    (old / "total_results.json").write_text('{"total_dG":-10,"total_se":1}')

    from pytest import raises
    with raises(ValueError, match="requires.*z.*y"):
        analyze_handler(Step(name="analyze"), system, {"sim": sim, "components": ["z"]})
    assert not (root / "fe/analyze.ok").exists()
    assert not (old / "Results.dat").exists()
    from batter.orchestrate.results_io import fallback_totals_from_json
    assert fallback_totals_from_json(old) == (None, None)
    archived, = (root / "fe/analysis_history").iterdir()
    assert (archived / "Results.dat").read_text() == "Total -10 1\n"
    assert "requires" in (archived / "reason.txt").read_text()
