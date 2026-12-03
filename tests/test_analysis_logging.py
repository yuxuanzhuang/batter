from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

try:
    import seaborn  # noqa: F401
except ModuleNotFoundError:
    sys.modules["seaborn"] = types.ModuleType("seaborn")

from batter.analysis import analysis as analysis_mod
import batter
import logging


def test_mbar_extract_window_does_not_remove_global_logger(
    tmp_path: Path, monkeypatch
) -> None:
    win_dir = tmp_path / "z00"
    win_dir.mkdir()
    (win_dir / "md-00.out").write_text("dummy\n")

    def _fail_remove(*args, **kwargs):
        raise AssertionError("logger.remove should not be called during FE analysis")

    monkeypatch.setattr(analysis_mod.logger, "remove", _fail_remove)
    monkeypatch.setattr(analysis_mod.logger, "debug", lambda *a, **k: None)
    monkeypatch.setattr(analysis_mod.logger, "warning", lambda *a, **k: None)
    monkeypatch.setattr(analysis_mod, "exclude_outliers", lambda df, iclam: df)

    index = pd.MultiIndex.from_arrays(
        [[0.0, 1.0], [0.0, 0.0]],
        names=["time", "lambdas"],
    )
    parsed = pd.DataFrame(
        {0.0: [0.0, 1.0], 1.0: [0.5, 1.5]},
        index=index,
    )
    monkeypatch.setattr(analysis_mod, "extract_u_nk", lambda *a, **k: parsed)

    out = analysis_mod.MBARAnalysis._extract_all_for_window(
        win_i=0,
        comp_folder=str(tmp_path),
        component="z",
        temperature=300.0,
        analysis_start_step=0,
        truncate=False,
    )

    assert not out.empty


def test_component_results_json_includes_backward_and_convergence_data(
    tmp_path: Path,
) -> None:
    class DummyAnalysis(analysis_mod.FEAnalysisBase):
        def run_analysis(self):
            pass

        def plot_convergence(self, ax=None, **kwargs):
            pass

    ana = DummyAnalysis()
    ana.results["fe"] = 1.5
    ana.results["fe_error"] = 0.2
    ana.results["fe_timeseries"] = np.array([[1.0, 0.1], [1.5, 0.2]])
    ana.results["fe_timeseries_backward"] = np.array([[2.0, 0.3], [1.5, 0.2]])
    ana.results["convergence"]["time_convergence"] = pd.DataFrame(
        {
            "Forward": [1.0, 1.5],
            "Forward_Error": [0.1, 0.2],
            "Backward": [2.0, 1.5],
            "Backward_Error": [0.3, 0.2],
        },
        index=pd.Index([0.5, 1.0], name="data_fraction"),
    )
    ana.results["convergence"]["block_convergence"] = pd.DataFrame(
        {"FE": [1.4, 1.6], "FE_Error": [0.2, 0.25]},
        index=pd.Index([1, 2], name="block"),
    )
    ana.results["convergence"]["block_timeseries"] = pd.DataFrame(
        {"FE": [1.4, 1.6], "FE_Error": [0.2, 0.25]},
        index=pd.Index([0.5, 1.0], name="fraction"),
    )
    ana.results["convergence"]["overlap_matrix"] = np.array([[1.0, 0.2], [0.2, 1.0]])

    out = tmp_path / "z_results.json"
    ana.dump(out)

    payload = json.loads(out.read_text())
    assert payload["fe_timeseries"] == [[1.0, 0.1], [1.5, 0.2]]
    assert payload["fe_timeseries_backward"] == [[2.0, 0.3], [1.5, 0.2]]
    assert payload["convergence"]["time_convergence"]["columns"] == [
        "data_fraction",
        "Forward",
        "Forward_Error",
        "Backward",
        "Backward_Error",
    ]
    assert payload["convergence"]["time_convergence"]["records"][0]["Backward"] == 2.0
    assert payload["convergence"]["block_convergence"]["records"][1]["FE"] == 1.6
    assert payload["convergence"]["overlap_matrix"] == [[1.0, 0.2], [0.2, 1.0]]


def test_mbar_convergence_fallback_only_reports_measured_endpoint(tmp_path: Path) -> None:
    (tmp_path / "z").mkdir()
    ana = analysis_mod.MBARAnalysis(
        lig_folder=str(tmp_path),
        component="z",
        windows=[0, 1],
        temperature=300.0,
        detect_equil=False,
        dt=0.004,
    )
    ana.results["fe"] = 1.25
    ana.results["fe_error"] = 0.5

    ana._set_convergence_fallback("too few frames", n_points=3)

    assert ana.results["fe_timeseries"].shape == (3, 2)
    assert ana.results["fe_timeseries_backward"].shape == (3, 2)
    assert np.isnan(ana.results["fe_timeseries"][:-1]).all()
    assert np.allclose(ana.results["fe_timeseries"][-1], [1.25, 0.5])
    assert list(ana.results["convergence"]["time_convergence"].columns) == [
        "Forward",
        "Forward_Error",
        "Backward",
        "Backward_Error",
    ]


def _bootstrap_guard_analysis(
    tmp_path: Path,
    monkeypatch,
    *,
    n_bootstraps: int,
    n_samples: int,
) -> tuple[analysis_mod.MBARAnalysis, dict[str, int]]:
    (tmp_path / "z").mkdir(exist_ok=True)
    seen: dict[str, int] = {}

    class FakeMBAR:
        def __init__(self, n_bootstraps=0):
            seen["n_bootstraps"] = n_bootstraps

        def fit(self, _u_df):
            self.delta_f_ = pd.DataFrame([[0.0, 1.0], [-1.0, 0.0]])
            self.d_delta_f_ = pd.DataFrame([[0.0, 0.2], [0.2, 0.0]])
            self.overlap_matrix = np.eye(2)
            return self

    monkeypatch.setattr(analysis_mod, "MBAR", FakeMBAR)
    monkeypatch.setattr(analysis_mod.pickle, "dump", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        analysis_mod,
        "forward_backward_convergence",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("skip diagnostics")),
    )

    ana = analysis_mod.MBARAnalysis(
        lig_folder=str(tmp_path),
        component="z",
        windows=[0, 1],
        temperature=300.0,
        detect_equil=False,
        n_bootstraps=n_bootstraps,
        dt=0.004,
    )
    index = pd.MultiIndex.from_arrays(
        [np.arange(n_samples, dtype=float), np.zeros(n_samples)],
        names=["time", "lambdas"],
    )
    df0 = pd.DataFrame({0.0: np.zeros(n_samples), 1.0: np.ones(n_samples)}, index=index)
    df1 = pd.DataFrame({0.0: np.ones(n_samples), 1.0: np.zeros(n_samples)}, index=index)
    df1.index = pd.MultiIndex.from_arrays([np.arange(n_samples), np.ones(n_samples)], names=index.names)
    ana._data_list = [df0, df1]
    ana._u_df = pd.concat([df0, df1])
    ana._data_initialized = True

    ana.run_analysis()
    return ana, seen


def test_mbar_bootstrap_guard_disables_sparse_data(tmp_path: Path, monkeypatch) -> None:
    ana, seen = _bootstrap_guard_analysis(
        tmp_path,
        monkeypatch,
        n_bootstraps=64,
        n_samples=6,
    )

    assert seen["n_bootstraps"] == 0
    assert ana.results["requested_n_bootstraps"] == 64
    assert ana.results["effective_n_bootstraps"] == 0
    assert ana.results["bootstrap_sample_counts"] == [6, 6]
    assert "Disabled MBAR bootstrapping" in ana.results["bootstrap_warning"]


def test_mbar_bootstrap_guard_caps_large_request_by_sample_count(
    tmp_path: Path, monkeypatch
) -> None:
    ana, seen = _bootstrap_guard_analysis(
        tmp_path,
        monkeypatch,
        n_bootstraps=64,
        n_samples=12,
    )

    assert seen["n_bootstraps"] == 12
    assert ana.results["requested_n_bootstraps"] == 64
    assert ana.results["effective_n_bootstraps"] == 12
    assert "Reduced MBAR bootstraps" in ana.results["bootstrap_warning"]


@pytest.mark.parametrize("unit, scale", [("kT", 1.0), ("kcal/mol", 0.0019872041 * 300.0), ("kJ/mol", 0.0019872041 * 300.0 * 4.184)])
def test_mbar_analysis_reports_endpoint_uncertainty(
    tmp_path: Path, monkeypatch, unit, scale
) -> None:
    (tmp_path / "z").mkdir(exist_ok=True)

    class FakeMBAR:
        def __init__(self, n_bootstraps=0):
            pass

        def fit(self, _u_df):
            self.delta_f_ = pd.DataFrame(
                [
                    [0.0, 1.0, 2.0],
                    [-1.0, 0.0, 1.0],
                    [-2.0, -1.0, 0.0],
                ]
            )
            self.d_delta_f_ = pd.DataFrame(
                [
                    [0.0, 0.1, 0.5],
                    [0.1, 0.0, 0.1],
                    [0.5, 0.1, 0.0],
                ]
            )
            self.overlap_matrix = np.eye(3)
            return self

    monkeypatch.setattr(analysis_mod, "MBAR", FakeMBAR)
    monkeypatch.setattr(analysis_mod.pickle, "dump", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        analysis_mod,
        "forward_backward_convergence",
        lambda *args, **kwargs: pd.DataFrame({
            "Forward": [2.0], "Forward_Error": [0.5],
            "Backward": [2.0], "Backward_Error": [0.5],
        }),
    )

    monkeypatch.setattr(
        analysis_mod, "block_average",
        lambda *args, **kwargs: pd.DataFrame({"FE": [2.0], "FE_Error": [0.5]}),
    )
    ana = analysis_mod.MBARAnalysis(
        energy_unit=unit,
        lig_folder=str(tmp_path),
        component="z",
        windows=[0, 1, 2],
        temperature=300.0,
        detect_equil=False,
        n_bootstraps=0,
        dt=0.004,
    )
    data_list = []
    for state in (0.0, 0.5, 1.0):
        index = pd.MultiIndex.from_arrays(
            [np.arange(12, dtype=float), np.full(12, state)],
            names=["time", "lambdas"],
        )
        data_list.append(
            pd.DataFrame(
                {0.0: np.zeros(12), 0.5: np.ones(12), 1.0: np.full(12, 2.0)},
                index=index,
            )
        )
    ana._data_list = data_list
    ana._u_df = pd.concat(data_list)
    ana._data_initialized = True

    ana.run_analysis()

    adjacent_quadrature = np.sqrt(0.1**2 + 0.1**2) * scale
    assert ana.results["fe_error"] == 0.5 * scale
    assert ana.results["fe_error"] != adjacent_quadrature
    expected = [2.0 * scale, 0.5 * scale]
    for key in ("fe_timeseries", "fe_timeseries_backward"):
        np.testing.assert_allclose(ana.results[key][-1], expected)
    np.testing.assert_allclose(
        ana.results["convergence"]["block_timeseries"].iloc[-1], expected
    )


def _external_records(tag, values, forces=(5, 250, 250, 250, 250, 250)):
    ids = ("1,4", "2,1,4", "3,2,1,4", "1,4,5", "2,1,4,5", "1,4,5,6")
    lines = []
    for i, (iat, center, force) in enumerate(zip(ids, values, forces)):
        lo, hi = (0, 999) if i == 0 else (0, 180)
        if i in (2, 4, 5):
            lo, hi = center - 180, center + 180
        lines.append(f"&rst iat={iat}, r1={lo}, r2={center}, r3={center}, r4={hi}, "
                     f"rk2={force}, rk3={force}, &end #{tag}")
    return "\n".join(lines) + "\n"


def test_boresch_analysis_selects_ligand_specific_tag(
    tmp_path: Path, monkeypatch
) -> None:
    disang = tmp_path / "disang.rest"
    disang.write_text(_external_records("Lig_TR_REF", range(1, 7)) + _external_records("Lig_TR_ALT", range(11, 17)))

    seen: list[tuple[float, float, float, float, float, float]] = []

    def _fake_fe_int(r0, a1_0, t1_0, a2_0, t2_0, t3_0, *args):
        seen.append((r0, a1_0, t1_0, a2_0, t2_0, t3_0))
        return r0

    monkeypatch.setattr(
        analysis_mod.BoreschAnalysis, "fe_int", staticmethod(_fake_fe_int)
    )

    ana = analysis_mod.BoreschAnalysis(
        disangfile=disang,
        k_r=1.0,
        k_a=1.0,
        temperature=300.0,
        restraint_tag="Lig_TR_ALT",
    )
    ana.run_analysis()

    assert ana.results["fe"] == 11.0
    assert seen == [(11.0, 12.0, 13.0, 14.0, 15.0, 16.0)]


def test_boresch_fe_int_uses_numpy_trapezoid_without_trapz(monkeypatch) -> None:
    real_trapezoid = getattr(analysis_mod.np, "trapezoid", None)
    if real_trapezoid is None:
        real_trapezoid = analysis_mod.np.trapz
    calls = 0

    def _trapezoid(y, x):
        nonlocal calls
        calls += 1
        return real_trapezoid(y, x)

    monkeypatch.setattr(analysis_mod.np, "trapezoid", _trapezoid, raising=False)
    monkeypatch.delattr(analysis_mod.np, "trapz", raising=False)

    result = analysis_mod.BoreschAnalysis.fe_int(
        5.0,
        90.0,
        180.0,
        90.0,
        180.0,
        180.0,
        10.0,
        10.0,
        298.15,
    )

    assert np.isfinite(result)
    assert calls > 0


def test_analyze_lig_task_writes_backward_fe_timeseries(
    tmp_path: Path, monkeypatch
) -> None:
    lig_path = tmp_path / "lig"
    (lig_path / "x").mkdir(parents=True)

    class FakeMBARAnalysis:
        def __init__(self, **kwargs):
            self.results = {}

        def run_analysis(self):
            self.results = {
                "fe": 4.0,
                "fe_error": 0.4,
                "fe_timeseries": np.array([[1.0, 0.1], [2.0, 0.2]]),
                "fe_timeseries_backward": np.array([[3.0, 0.3], [4.0, 0.4]]),
            }

        def plot_convergence(self, save_path=None, title=None):
            if save_path:
                Path(save_path).write_bytes(b"png")

    monkeypatch.setattr(analysis_mod, "MBARAnalysis", FakeMBARAnalysis)

    analysis_mod.analyze_lig_task(
        lig_path=str(lig_path / "fe"),
        lig="LIG",
        components=["x"],
        rest=(0.0, 0.0, 0.0, 0.0, 0.0),
        temperature=300.0,
        water_model="TIP3P",
        component_windows_dict={"x": [0, 1]},
        raise_on_error=True,
        dt=0.004,
    )

    payload = json.loads((lig_path / "fe" / "Results" / "fe_timeseries.json").read_text())
    assert payload["fe_value"][:2] == [1.0, 2.0]
    assert payload["fe_std"][:2] == [0.1, 0.2]
    assert payload["backward_fe_value"][:2] == [3.0, 4.0]
    assert payload["backward_fe_std"][:2] == [0.3, 0.4]
    assert payload["components"]["x"]["fe_timeseries"] == [[1.0, 0.1], [2.0, 0.2]]
    assert payload["components"]["x"]["fe_timeseries_backward"] == [
        [3.0, 0.3],
        [4.0, 0.4],
    ]


def test_analyze_lig_task_adds_septop_boresch_corrections(
    tmp_path: Path, monkeypatch
) -> None:
    lig_path = tmp_path / "fe"
    x_boresch = lig_path / "x" / "x-1" / "disang.rest"
    x_boresch.parent.mkdir(parents=True)
    x_boresch.write_text(_external_records("Lig_TR_REF", [2,20,21,22,23,24]) + _external_records("Lig_TR_ALT", [3,30,31,32,33,34]))

    class FakeMBARAnalysis:
        def __init__(self, **kwargs):
            self.results = {}

        def run_analysis(self):
            self.results = {
                "fe": 10.0,
                "fe_error": 1.0,
                "fe_timeseries": np.array([[10.0, 1.0], [10.0, 1.0]]),
                "fe_timeseries_backward": np.array([[10.0, 1.0], [10.0, 1.0]]),
            }

        def plot_convergence(self, save_path=None, title=None):
            if save_path:
                Path(save_path).write_bytes(b"png")

    def _fake_fe_int(r0, *args):
        return r0

    monkeypatch.setattr(analysis_mod, "MBARAnalysis", FakeMBARAnalysis)
    monkeypatch.setattr(
        analysis_mod.BoreschAnalysis, "fe_int", staticmethod(_fake_fe_int)
    )

    analysis_mod.analyze_lig_task(
        lig_path=str(lig_path),
        lig="LIG",
        components=["x"],
        rest=(0.0, 0.0, 5.0, 250.0, 0.0),
        temperature=300.0,
        water_model="TIP3P",
        component_windows_dict={"x": [0, 1]},
        raise_on_error=True,
        dt=0.004,
    )

    results = (lig_path / "Results" / "Results.dat").read_text().splitlines()
    assert "Boresch_REF\t2.00\t0.00" in results
    assert "Boresch_ALT\t-3.00\t0.00" in results
    assert "Total\t9.00\t1.00" in results

    payload = json.loads((lig_path / "Results" / "fe_timeseries.json").read_text())
    assert payload["fe_value"][:2] == [9.0, 9.0]


def test_disang_restraint_tag_count_matches_exact_tag(tmp_path: Path) -> None:
    disang = tmp_path / "disang.rest"
    disang.write_text(
        "&rst iat=1,2, r2=1.0, &end #Lig_TR\n"
        "&rst iat=1,2, r2=2.0, &end #Lig_TR_REF\n"
        "&rst iat=1,2, r2=3.0, &end #Lig_TR_ALT\n"
    )

    assert analysis_mod._disang_restraint_tag_count(disang, "Lig_TR") == 1
    assert analysis_mod._disang_restraint_tag_count(disang, "Lig_TR_REF") == 1
    assert analysis_mod._disang_restraint_tag_count(disang, "Lig_TR_ALT") == 1
    assert not analysis_mod._disang_has_complete_boresch_block(disang, "Lig_TR")


def test_analyze_lig_task_adds_reduced_abfe_correction(
    tmp_path: Path, monkeypatch
) -> None:
    lig_path = tmp_path / "fe"
    z_boresch = lig_path / "z" / "z-1" / "disang.rest"
    z_boresch.parent.mkdir(parents=True)
    z_boresch.write_text(_external_records("Lig_TR", [2,20,21]))

    class FakeMBARAnalysis:
        def __init__(self, **kwargs):
            self.results = {}

        def run_analysis(self):
            self.results = {
                "fe": 10.0,
                "fe_error": 1.0,
                "fe_timeseries": np.array([[10.0, 1.0], [10.0, 1.0]]),
                "fe_timeseries_backward": np.array([[10.0, 1.0], [10.0, 1.0]]),
            }

        def plot_convergence(self, save_path=None, title=None):
            if save_path:
                Path(save_path).write_bytes(b"png")

    monkeypatch.setattr(analysis_mod, "MBARAnalysis", FakeMBARAnalysis)
    monkeypatch.setattr(
        analysis_mod.ReducedExternalRestraintAnalysis,
        "fe_int",
        staticmethod(lambda values, *args: float(values[0])),
    )

    analysis_mod.analyze_lig_task(
        lig_path=str(lig_path),
        lig="SOD",
        components=["z"],
        rest=(0.0, 0.0, 5.0, 250.0, 0.0),
        temperature=300.0,
        water_model="TIP3P",
        component_windows_dict={"z": [0, 1]},
        raise_on_error=True,
        dt=0.004,
    )

    results = (lig_path / "Results" / "Results.dat").read_text()
    assert "Boresch" not in results
    assert "Reduced_TR\t-2.00\t0.00" in results
    assert "z\t-10.00\t1.00" in results
    assert "Total\t-12.00\t1.00" in results


def test_ligand_rest_component_direction_registered() -> None:
    assert analysis_mod.COMPONENT_DIRECTION_DICT["l"] == 1


def test_rest_mbar_extracts_keyed_ligand_restraints(tmp_path: Path) -> None:
    comp_dir = tmp_path / "l"
    for win, force in [(0, 0.0), (1, 10.0)]:
        win_dir = comp_dir / f"l{win:02d}"
        win_dir.mkdir(parents=True)
        win_dir.joinpath("disang.rest").write_text(
            "&rst iat=101,202,              "
            "r1=     0.0000, r2=    2.5000, r3=    2.5000, r4=  999.0000, "
            f"rk2= {force:10.7f}, rk3= {force:10.7f}, &end #Lig_TR\n"
            "&rst iat=301,101,202,          "
            "r1=     0.0000, r2=   90.0000, r3=   90.0000, r4=  180.0000, "
            f"rk2= {force:10.7f}, rk3= {force:10.7f}, &end #Lig_TR\n"
            "&rst iat=401,301,101,202,      "
            "r1= -120.0000, r2=   60.0000, r3=   60.0000, r4=  240.0000, "
            f"rk2= {force:10.7f}, rk3= {force:10.7f}, &end #Lig_TR\n"
            "&rst iat=4363,4364,4365,4366,    "
            "r1= -179.5156, r2=    0.4844, r3=    0.4844, r4=  180.4844, "
            f"rk2= {force:10.7f}, rk3= {force:10.7f}, &end #Lig_D\n"
        )

    ana = analysis_mod.RESTMBARAnalysis(
        lig_folder=str(tmp_path),
        component="l",
        windows=[0, 1],
        temperature=300.0,
        detect_equil=False,
        dt=0.004,
    )

    rfc, req, rty, num_rest = ana._extract_restraints_from_windows()

    assert num_rest == 4
    assert rty == ["d", "a", "t", "t"]
    assert np.allclose(req[:, 0], [2.5, 2.5])
    assert np.allclose(req[:, 1], [90.0, 90.0])
    assert np.allclose(req[:, 2], [60.0, 60.0])
    assert np.allclose(req[:, 3], [0.4844, 0.4844])
    assert np.allclose(rfc[0], np.zeros(4))
    assert np.isclose(rfc[1, 0], 10.0)
    assert np.isclose(rfc[1, 1], 10.0 * (np.pi / 180.0) ** 2)
    assert np.isclose(rfc[1, 2], 10.0 * (np.pi / 180.0) ** 2)
    assert np.isclose(rfc[1, 3], 10.0 * (np.pi / 180.0) ** 2)


def test_mbar_extract_window_skips_incomplete_mdout(tmp_path: Path, monkeypatch) -> None:
    win_dir = tmp_path / "z00"
    win_dir.mkdir()
    bad = win_dir / "md-01.out"
    good = win_dir / "md-02.out"
    bad.write_text("job started but amber never wrote headers\n")
    good.write_text("parseable amber output\n")

    monkeypatch.setattr(analysis_mod.logger, "debug", lambda *a, **k: None)
    monkeypatch.setattr(analysis_mod.logger, "warning", lambda *a, **k: None)
    monkeypatch.setattr(analysis_mod, "exclude_outliers", lambda df, iclam: df)

    index = pd.MultiIndex.from_arrays(
        [[0.0, 1.0], [0.0, 0.0]],
        names=["time", "lambdas"],
    )
    parsed = pd.DataFrame(
        {0.0: [0.0, 1.0], 1.0: [0.5, 1.5]},
        index=index,
    )

    def _fake_extract(path, *args, **kwargs):
        if Path(path).name == "md-01.out":
            raise ValueError(f'no "CONTROL DATA" section found in file {path}')
        return parsed

    monkeypatch.setattr(analysis_mod, "extract_u_nk", _fake_extract)

    out = analysis_mod.MBARAnalysis._extract_all_for_window(
        win_i=0,
        comp_folder=str(tmp_path),
        component="z",
        temperature=300.0,
        analysis_start_step=0,
        truncate=False,
    )

    assert not out.empty


def test_mbar_extract_window_skips_detect_equilibration_for_single_sample(
    tmp_path: Path, monkeypatch
) -> None:
    win_dir = tmp_path / "z00"
    win_dir.mkdir()
    (win_dir / "md-01.out").write_text("short smoke-test amber output\n")

    index = pd.MultiIndex.from_arrays(
        [[0.0], [0.0]],
        names=["time", "lambdas"],
    )
    parsed = pd.DataFrame({0.0: [0.0], 1.0: [0.5]}, index=index)

    monkeypatch.setattr(analysis_mod.logger, "debug", lambda *a, **k: None)
    monkeypatch.setattr(analysis_mod.logger, "warning", lambda *a, **k: None)
    monkeypatch.setattr(analysis_mod, "extract_u_nk", lambda *a, **k: parsed)
    monkeypatch.setattr(analysis_mod, "exclude_outliers", lambda df, iclam: df.iloc[0:0])
    monkeypatch.setattr(
        analysis_mod,
        "detect_equilibration",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("detect_equilibration should be skipped")
        ),
    )

    out = analysis_mod.MBARAnalysis._extract_all_for_window(
        win_i=0,
        comp_folder=str(tmp_path),
        component="z",
        temperature=300.0,
        analysis_start_step=0,
        truncate=True,
    )

    assert len(out) == 1


def _global_equil_window(
    times: np.ndarray, sampled_state: int, n_states: int = 2
) -> pd.DataFrame:
    index = pd.MultiIndex.from_arrays(
        [times, np.full(len(times), float(sampled_state))],
        names=["time", "lambdas"],
    )
    data = {
        float(state): np.sin(times / 7.0) + sampled_state + state * 0.25
        for state in range(n_states)
    }
    return pd.DataFrame(data, index=index)


def test_mbar_global_equilibration_uses_physical_time_with_unequal_windows(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "z").mkdir()
    ana = analysis_mod.MBARAnalysis(
        lig_folder=str(tmp_path),
        component="z",
        windows=[0, 1],
        temperature=300.0,
        detect_equil=True,
        dt=0.004,
    )
    data = [
        _global_equil_window(np.arange(0.0, 121.0, 1.0), 0),
        _global_equil_window(np.arange(0.0, 101.0, 2.0), 1),
    ]
    seen: dict[str, np.ndarray] = {}

    def _fake_detect(values, nskip=1):
        seen["values"] = np.asarray(values)
        assert nskip == 10
        return 5, 2.0, 20.0

    monkeypatch.setattr(analysis_mod, "detect_equilibration", _fake_detect)

    filtered = ana._finalize_data_list(data)
    attrs = json.loads((tmp_path / "Results" / "z_df_list_attrs.json").read_text())
    equil = attrs["equilibration"]

    assert len(seen["values"]) == 51
    assert equil["common_time_step_ps"] == 2.0
    assert equil["detected_t0_ps"] == 10.0
    assert equil["applied_t0_ps"] == 10.0
    assert equil["applied_g_time_ps"] == 4.0
    assert equil["status"] == "applied"
    assert [len(df) for df in filtered] == [28, 23]
    for df in filtered:
        times = df.index.get_level_values("time").to_numpy(dtype=float)
        assert times[0] == 10.0
        assert np.all(np.diff(times) >= 4.0)


def test_mbar_global_equilibration_guard_preserves_minimum_samples(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "z").mkdir()
    ana = analysis_mod.MBARAnalysis(
        lig_folder=str(tmp_path),
        component="z",
        windows=[0, 1],
        temperature=300.0,
        detect_equil=True,
        dt=0.004,
    )
    data = [
        _global_equil_window(np.arange(15.0), 0),
        _global_equil_window(np.arange(15.0), 1),
    ]
    monkeypatch.setattr(
        analysis_mod, "detect_equilibration", lambda values, nskip=1: (12, 5.0, 1.0)
    )

    filtered, equil = ana._apply_global_equilibration(data)

    assert equil["detected_t0_ps"] == 12.0
    assert equil["applied_t0_ps"] == 5.0
    assert equil["applied_g_time_ps"] <= 1.000001
    assert equil["status"] == "applied_with_guard"
    assert "equilibration_cutoff_reduced" in equil["guard_actions"]
    assert "decorrelation_spacing_reduced" in equil["guard_actions"]
    assert [len(df) for df in filtered] == [10, 10]


def test_mbar_detect_equil_false_retains_all_native_samples(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "z").mkdir()
    ana = analysis_mod.MBARAnalysis(
        lig_folder=str(tmp_path),
        component="z",
        windows=[0, 1],
        temperature=300.0,
        detect_equil=False,
        dt=0.004,
    )
    data = [
        _global_equil_window(np.arange(20.0), 0),
        _global_equil_window(np.arange(0.0, 30.0, 2.0), 1),
    ]
    monkeypatch.setattr(
        analysis_mod,
        "detect_equilibration",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("detect_equilibration should be disabled")
        ),
    )

    filtered, equil = ana._apply_global_equilibration(data)

    assert [len(df) for df in filtered] == [20, 15]
    assert equil["status"] == "disabled"
    assert equil["retained_window_sample_counts"] == [20, 15]


def test_mbar_global_equilibration_detection_failure_retains_all_samples(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "z").mkdir()
    ana = analysis_mod.MBARAnalysis(
        lig_folder=str(tmp_path),
        component="z",
        windows=[0, 1],
        temperature=300.0,
        detect_equil=True,
        dt=0.004,
    )
    data = [
        _global_equil_window(np.arange(20.0), 0),
        _global_equil_window(np.arange(20.0), 1),
    ]
    monkeypatch.setattr(
        analysis_mod,
        "detect_equilibration",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("bad trace")),
    )

    filtered, equil = ana._apply_global_equilibration(data)

    assert [len(df) for df in filtered] == [20, 20]
    assert equil["status"] == "guarded_all_samples"
    assert equil["guard_actions"] == ["global_detection_failed"]
    assert "bad trace" in equil["warning"]


def test_rest_mbar_extract_window_does_not_remove_global_logger(
    tmp_path: Path, monkeypatch
) -> None:
    win_dir = tmp_path / "a00"
    win_dir.mkdir()
    (win_dir / "md-01.nc").write_text("")
    seen_nc_lists: list[list[str]] = []

    def _fail_remove(*args, **kwargs):
        raise AssertionError("logger.remove should not be called during FE analysis")

    def _fake_generate_results_rest(
        nc_list, component, blocks=5, top="full", workdir=None
    ):
        seen_nc_lists.append(list(nc_list))
        Path(workdir).joinpath("restraints.dat").write_text("0 1.0\n1 1.5\n")

    monkeypatch.setattr(analysis_mod.logger, "remove", _fail_remove)
    monkeypatch.setattr(analysis_mod.logger, "debug", lambda *a, **k: None)
    monkeypatch.setattr(analysis_mod, "generate_results_rest", _fake_generate_results_rest)

    out = analysis_mod.RESTMBARAnalysis._extract_all_for_window(
        win_i=0,
        comp_folder=str(tmp_path),
        component="a",
        temperature=300.0,
        analysis_start_step=0,
        rfc=np.array([[1.0]]),
        req=np.array([[1.0]]),
        rty=["d"],
        num_rest=1,
        num_win=1,
        truncate=False,
        dt=0.004,
        ntwx=0,
    )

    assert not out.empty
    assert seen_nc_lists == [["md-01.nc"]]


def test_rest_mbar_extract_window_reads_segmented_cmass_without_cpptraj(
    tmp_path: Path, monkeypatch
) -> None:
    win_dir = tmp_path / "l00"
    win_dir.mkdir()
    (win_dir / "cmass.txt").write_text("100 99.0 99.0\n")
    (win_dir / "cmass-02.txt").write_text(
        "# step r1 r2\n"
        "0 19.0 29.0\n"
        "100 2.0 3.0\n"
        "200 2.5 3.5\n"
    )
    (win_dir / "cmass-01.txt").write_text(
        "# step r1 r2\n"
        "0 9.0 9.0\n"
        "0 9.1 9.1\n"
        "100 1.0 1.0\n"
        "200 1.5 1.5\n"
    )

    def _fail_generate_results_rest(*args, **kwargs):
        raise AssertionError("segmented cmass traces should avoid cpptraj extraction")

    monkeypatch.setattr(analysis_mod, "generate_results_rest", _fail_generate_results_rest)

    kT = 0.0019872041 * 300.0
    out = analysis_mod.RESTMBARAnalysis._extract_all_for_window(
        win_i=0,
        comp_folder=str(tmp_path),
        component="l",
        temperature=300.0,
        analysis_start_step=200,
        rfc=np.array([[1.0, 1.0], [1.0, 1.0]]),
        req=np.array([[2.0, 3.0], [2.5, 3.5]]),
        rty=["d", "d"],
        num_rest=2,
        num_win=2,
        truncate=False,
        dt=0.004,
        ntwx=100,
    )

    assert len(out) == 2
    assert list(out.columns) == [0.0, 1.0]
    np.testing.assert_allclose(out[0.0].to_numpy(), [0.0, 0.5 / kT])
    np.testing.assert_allclose(out[1.0].to_numpy(), [0.5 / kT, 0.0])


def test_generate_results_rest_accepts_successful_run_with_log(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "restraints.in").write_text(
        "parm vac.prmtop\n"
        "trajin md02.nc\n"
        "distance d0 :1@C :2@C out restraints.dat\n"
    )
    monkeypatch.chdir(tmp_path)

    calls: list[str] = []

    def _fake_run_with_log(command: str, working_dir=None):
        calls.append(command)
        assert Path(working_dir) == tmp_path
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(analysis_mod, "run_with_log", _fake_run_with_log)

    analysis_mod.generate_results_rest(["md-01.nc"], "l", top="full")

    assert calls == [
        f"{analysis_mod.cpptraj} -i restraints_curr.in > restraints.log 2>&1"
    ]
    assert (tmp_path / "restraints_curr.in").read_text().splitlines() == [
        "parm ../l-1/full.prmtop",
        "trajin md-01.nc",
        "distance d0 :1@C :2@C out restraints.dat",
    ]


def test_allow_loguru_record_suppresses_alchemlyb_info() -> None:
    record = {
        "name": "alchemlyb.parsing.amber",
        "level": type("L", (), {"no": logging.INFO})(),
    }
    assert batter._allow_loguru_record(record) is False


def test_allow_loguru_record_keeps_alchemlyb_warning() -> None:
    record = {
        "name": "alchemlyb.parsing.amber",
        "level": type("L", (), {"no": logging.WARNING})(),
    }
    assert batter._allow_loguru_record(record) is True


def test_silence_alchemlyb_only_sets_python_loggers_to_warning() -> None:
    amber_logger = logging.getLogger("alchemlyb.parsing.amber")
    prev_level = amber_logger.level
    amber_logger.setLevel(logging.INFO)

    try:
        with analysis_mod.SilenceAlchemlybOnly():
            assert logging.getLogger("alchemlyb").level == logging.WARNING
            assert logging.getLogger("alchemlyb.parsing").level == logging.WARNING
            assert amber_logger.level == logging.WARNING
        assert amber_logger.level == logging.INFO
    finally:
        amber_logger.setLevel(prev_level)


def test_remd_mbar_uses_reported_times_instead_of_bar_interval(tmp_path):
    path = tmp_path / "md-01.out"
    path.write_text(
        " TEMP0 = 298.15 REPNUM = 1 EXCHANGE# = 1\n"
        " NSTEP = 3750 TIME(PS) = 65.000\n"
        "MBAR Energy analysis:\nEnergy at 0.0 = -5\n"
        " NSTEP = 5000 TIME(PS) = 70.000\n"
        " NSTEP = 8750 TIME(PS) = 85.000\n"
        "MBAR Energy analysis:\nEnergy at 0.0 = -6\n"
        " NSTEP = 10000 TIME(PS) = 90.000\n"
    )
    df = pd.DataFrame({0.0: [-5., -6.]}, index=pd.MultiIndex.from_arrays(
        [[54., 58.], [0., 0.]], names=["time", "lambdas"]
    ))
    corrected = analysis_mod._restore_mbar_times(str(path), df)
    assert list(corrected.index.get_level_values("time")) == [70., 90.]
    assert list(corrected[0.0]) == [-5., -6.]
    assert list(df.index.get_level_values("time")) == [54., 58.]
    # Truncation after the last energy block does not invent another timestamp.
    path.write_text(path.read_text().rsplit(" NSTEP = 10000", 1)[0])
    corrected = analysis_mod._restore_mbar_times(str(path), df)
    assert list(corrected.index.get_level_values("time")) == [70.]


@pytest.mark.parametrize("count", [3, 5, 6])
def test_standard_state_release_matches_independent_periodic_quadrature(tmp_path, count):
    from scipy.integrate import quad

    temperature, k_r = 300, 2.0
    angular_forces = [0.05, 0.1, 0.15, 0.2, 0.25][:count - 1]
    kT = 1.987204118e-3 * temperature
    values = [3.0, 75.0, -130.0, 115.0, 60.0, 178.0][:count]
    radial = quad(lambda r: r**2 * np.exp(-k_r * (r - 3.0)**2 / kT), 0, np.inf)[0]
    volume = radial
    for i, target_deg in enumerate(values[1:], 1):
        k_a = angular_forces[i - 1]
        target = np.radians(target_deg)
        if i in (1, 3):
            volume *= quad(
                lambda x: np.sin(x) * np.exp(-k_a * (x - target)**2 / kT),
                0, np.pi,
            )[0]
        else:
            # Integrate against the physical absolute angle around the full circle.
            seam = (target + 2 * np.pi) % (2 * np.pi) - np.pi
            volume *= quad(
                lambda x: np.exp(-k_a * np.angle(np.exp(1j * (x - target)))**2 / kT),
                -np.pi, np.pi, points=[seam],
            )[0]
    expected = kT * np.log(volume / (1660.0 * {3: 1, 5: 4*np.pi, 6: 8*np.pi**2}[count]))
    disang = tmp_path / "disang.rest"
    lines = _external_records("Lig_TR", values, [k_r, *angular_forces])
    disang.write_text(lines.replace("rk2=2.0", "rk2=2.0D+00"))
    cls = analysis_mod.BoreschAnalysis if count == 6 else analysis_mod.ReducedExternalRestraintAnalysis
    # The production DISANG wins if a stale configuration has different strengths.
    analyzer = cls(disang, 10, 10, temperature)
    analyzer.run_analysis()
    assert analyzer.results["fe"] == pytest.approx(expected, abs=1e-8)


def test_mbar_burn_in_is_relative_to_first_restart_and_stays_exclusive(tmp_path, monkeypatch):
    win = tmp_path / "z00"
    win.mkdir()
    (win / "md-01.out").write_text(" begin time read from input coords = 75.0 ps\n")
    ix = pd.MultiIndex.from_arrays([[76., 77., 78.], [0.] * 3], names=["time", "lambdas"])
    df = pd.DataFrame({0.: [1., 2., 3.]}, index=ix)
    monkeypatch.setattr(analysis_mod, "extract_u_nk", lambda *a, **k: df)
    monkeypatch.setattr(analysis_mod, "exclude_outliers", lambda df, iclam: df)
    extract = analysis_mod.MBARAnalysis._extract_all_for_window
    out = extract(0, str(tmp_path), "z", 300., 2, False, dt=1.)
    assert list(out.index.get_level_values("time")) == [1.0]
    assert out.iloc[0, 0] == 3.0
    with pytest.raises(ValueError, match="No MBAR samples remain"):
        extract(0, str(tmp_path), "z", 300., 3, False, dt=1.)


def test_restraint_trace_uses_dump_steps_and_restart_clock(tmp_path):
    win = tmp_path / "l00"
    win.mkdir()
    for idx, start, dt in [(1, 20.0, 0.004), (2, 29.0, 0.002)]:
        (win / f"md-{idx:02d}.out").write_text(
            f" dt = {dt},\n begin time read from input coords = {start} ps\n"
        )
        (win / f"cmass-{idx:02d}.txt").write_text("0 0\n1000 179\n2000 -179\n")
    kT = 0.0019872041 * 300.
    out = analysis_mod.RESTMBARAnalysis._extract_all_for_window(
        0, str(tmp_path), "l", 300., 2000,
        np.ones((2, 1)), np.array([[179.], [-179.]]), ["t"], 1, 2, False,
        dt=0.004, ntwx=25000,
    )
    np.testing.assert_allclose(out.index.get_level_values("time"), [3., 5.])
    np.testing.assert_allclose(out.values * kT, [[0., 4.], [4., 0.]])


def test_restraint_trace_rejects_legacy_collective_variables(tmp_path):
    (tmp_path / "cmass.txt").write_text("# MD time (ps), CV(1:2)\n105.0 3.0 4.0\n")
    assert analysis_mod.RESTMBARAnalysis._read_cmass_values(tmp_path, 2, 0, 1000, .004) is None


def test_native_amber_mbar_uses_fixture_nstep_times():
    path = (Path(__file__).parent / "data/fe_finished/executions/rep1"
            / "simulations/G1I/fe/z/z09/mdin-01.out")
    # This non-exchange run reports 30 energy blocks, each before the
    # corresponding TI region's NSTEP, at 4 ps intervals from a 5 ps restart.
    ix = pd.MultiIndex.from_arrays(
        [5. + np.arange(1, 31)*.4, [.39]*30], names=["time", "lambdas"]
    )
    parsed = pd.DataFrame({0.: np.arange(30)}, index=ix)
    out = analysis_mod._restore_mbar_times(str(path), parsed)
    np.testing.assert_allclose(out.index.get_level_values("time"), 5 + 4 * np.arange(1, 31))


def test_legacy_seed_excluded_only_when_its_active_restraint_mask_differs(tmp_path):
    header = " irest={irest}, ntr=1, restraintmask='{mask}',\n"
    (tmp_path / "mdin-00.out").write_text(header.format(irest=0, mask=":1-2 | @CA"))
    (tmp_path / "mdin-01.out").write_text(header.format(irest=1, mask=":1-2"))
    for filename in ("mdin-00.nc", "mdin-01.nc", "md-00.nc"):
        (tmp_path / filename).touch()
    get_nc = analysis_mod.RESTMBARAnalysis._window_nc_list
    assert set(get_nc(tmp_path)) == {"mdin-01.nc", "md-00.nc"}
    (tmp_path / "mdin-00.out").write_text(header.format(irest=0, mask=":1-2"))
    assert set(get_nc(tmp_path)) == {"mdin-00.nc", "mdin-01.nc", "md-00.nc"}

    fixture = (Path(__file__).parent / "data/fe_finished/executions/rep1"
               / "simulations/G1I/fe/z/z00")
    assert analysis_mod.legacy_seed_has_preparation_restraints(fixture)


def test_mbar_cache_rebuilds_legacy_and_incompatible_parsed_frames(tmp_path, monkeypatch):
    (tmp_path / "z").mkdir()
    cache = tmp_path / "Results/z_df_list.pickle"
    window = _global_equil_window(np.arange(20), sampled_state=0)
    inputs = dict(lig_folder=str(tmp_path), component="z", windows=[0],
                  temperature=300., dt=.004, detect_equil=False, load=True)
    ana = analysis_mod.MBARAnalysis(**inputs)
    with cache.open("wb") as stream:
        analysis_mod.pickle.dump([window], stream)  # pre-clock-fix cache
    calls = []

    def parse(analysis):
        calls.append(analysis.analysis_start_step)
        return analysis._finalize_data_list([window.copy()])

    monkeypatch.setattr(analysis_mod.MBARAnalysis, "_get_data_list", parse)
    ana.get_mbar_data()
    analysis_mod.MBARAnalysis(**inputs).get_mbar_data()
    analysis_mod.MBARAnalysis(**inputs, analysis_start_step=5).get_mbar_data()
    assert calls == [0, 5]


def _dd_solvent_output(window, segment, ntr, *, group=False):
    window.mkdir(parents=True, exist_ok=True)
    mask = "" if group else "restraintmask=':LIG',"
    group_text = "Converted from restraintmask\n50\nATOM 1 16\nEND\nEND\n" if group else ""
    path = window / f"md-{segment:02d}.out"
    path.write_text(
        f" &cntrl\n  ntr={ntr}, {mask}\n /\n{group_text}"
        f"2.  CONTROL DATA FOR THE RUN\n   ibelly = 0, ntr = {ntr}\n"
        "3.  ATOMIC COORDINATES AND VELOCITIES\n"
    )
    return path


def _dd_test_samples(path, **kwargs):
    state = int(Path(path).parent.name[1:])
    times = np.arange(1, 9, dtype=float)
    index = pd.MultiIndex.from_arrays([times, np.repeat(float(state), len(times))],
                                      names=["time", "lambdas"])
    x = np.linspace(-1, 1, len(times)) + state * 0.1
    return pd.DataFrame({0.: x**2, 1.: (x - .1)**2}, index=index)


def test_dd_solvent_prevents_mixed_production_segments_and_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis_mod, "extract_u_nk", _dd_test_samples)
    free = _dd_solvent_output(tmp_path / "f/f00", 1, 0)
    restrained = _dd_solvent_output(tmp_path / "f/f00", 2, 1, group=True)
    _dd_solvent_output(tmp_path / "f/f01", 1, 1, group=True)
    ana = analysis_mod.MBARAnalysis(str(tmp_path), "f", [0, 1], 298., dt=.004,
                                    detect_equil=False, n_jobs=1)
    with pytest.raises(ValueError, match="different Hamiltonians") as error:
        ana.get_mbar_data()
    assert str(free) in str(error.value) and str(restrained) in str(error.value)
    restrained.unlink()
    with pytest.raises(ValueError, match="f01/md-01.out"):
        ana.get_mbar_data()


@pytest.mark.parametrize("f_switch,w_switch", [(0, 0), (1, 1), (1, 0)])
def test_dd_solvent_cycle_reports_actual_echoed_controls(tmp_path, monkeypatch, f_switch, w_switch):
    monkeypatch.setattr(analysis_mod, "extract_u_nk", _dd_test_samples)
    for comp, switch in (("f", f_switch), ("w", w_switch)):
        for w in range(2):
            directory = tmp_path / comp / f"{comp}{w:02d}"
            _dd_solvent_output(directory, 1, switch, group=comp == "w")
            # A regenerated template can disagree with the production output.
            (directory / "mdin-template").write_text(f" ntr = {1-switch},\n")
    def analyze():
        analysis_mod.analyze_lig_task(
            str(tmp_path), "LIG", ["f", "w"], (0.,)*5, 298., "tip3p",
            {"f": [0, 1], "w": [0, 1]}, detect_equil=False, dt=.004,
            n_workers=1, n_bootstraps=0,
        )
    results = tmp_path / "Results"
    if f_switch != w_switch:
        with pytest.raises(ValueError, match="matching solvent f and w"):
            analyze()
        assert not (results / "Results.dat").exists()
        return
    analyze()
    mode = "position_restrained" if f_switch else "none"
    data = json.loads((results / "fe_timeseries.json").read_text())
    for comp in ("f", "w"):
        component_result = json.loads((results / f"{comp}_results.json").read_text())
        evidence = data["dd_solvent_restraint_evidence"][comp]
        assert set(evidence) == {mode}
        assert component_result["dd_solvent_restraint_evidence"] == evidence
    total = float((results / "Results.dat").read_text().splitlines()[-1].split()[1])
    assert np.isfinite(total)


def test_amber_positional_controls_preserve_force_and_ti_mask_evidence(tmp_path):
    mdout = tmp_path / "md-01.out"
    mdout.write_text(
        "&cntrl\n ntr=1, restraint_wt=5.0D+01, timask1=':2', timask2=\":3\",\n/\n"
        "restraintmask=':2 & !@H=', ! previous ntr=0, restraint_wt=10\n"
        "3.  ATOMIC COORDINATES AND VELOCITIES\n ntr=0, restraint_wt=0.0,"
    )
    assert analysis_mod.amber_positional_controls(mdout) == {
        "ntr": "1", "restraint_wt": "5.0D+01", "timask1": ":2", "timask2": ":3",
        "restraintmask": ":2&!@H=",
    }


@pytest.mark.parametrize("format", ["netcdf", "ascii"])
def test_coion_references_validate_retained_window_centers(tmp_path, monkeypatch, format):
    from netCDF4 import Dataset

    root = tmp_path / "y"
    for idx, center in enumerate([17., 19.]):
        win = root / f"y{idx:02d}"
        win.mkdir(parents=True)
        ref = win / "eq.rst7"
        coords = [[0., 0., 0.], [center, 2., 3.]]
        if format == "netcdf":
            with Dataset(ref, "w", format="NETCDF3_CLASSIC") as ds:
                ds.createDimension("atom", 2)
                ds.createDimension("spatial", 3)
                ds.createVariable("coordinates", "f8", ("atom", "spatial"))[:] = coords
        else:
            ref.write_text("reference\n2 0.0\n" + "".join(f"{v:12.7f}" for row in coords for v in row) + "\n")
        (win / "md-01.out").write_text(
            f"| REFC: y{idx:02d}/eq.rst7\n &cntrl\n ntr=1,\n /\n"
            "Co-alchemical ion positional restraint\n10\nATOM 2 2\nEND\nEND\n"
        )
    monkeypatch.setattr(analysis_mod, "extract_u_nk", lambda *a, **k: _global_equil_window(np.arange(20), sampled_state=0))
    monkeypatch.setattr(analysis_mod, "exclude_outliers", lambda df, iclam: df)
    inputs = dict(lig_folder=str(tmp_path), component="y", windows=[0., 1.],
                  temperature=300., dt=.004, detect_equil=False, n_jobs=1, load=False)
    with pytest.raises(ValueError, match="Incompatible co-ion positional restraint centers"):
        analysis_mod.MBARAnalysis(**inputs).get_mbar_data()
    import shutil
    shutil.copyfile(root / "y00/eq.rst7", root / "y01/eq.rst7")
    ana = analysis_mod.MBARAnalysis(**inputs)
    ana.get_mbar_data()
    assert len(ana.results["coion_reference_evidence"]["verified"]) == 2
    (root / "y01/eq.rst7").unlink()
    ana = analysis_mod.MBARAnalysis(**{**inputs, "load": True})
    ana.get_mbar_data()
    assert ana.results["coion_reference_evidence"]["unverified"] == [str(root / "y01/md-01.out")]


@pytest.mark.parametrize("change", ["missing", "duplicate", "disconnected", "flat_bottom", "short_tail"])
def test_unsupported_harmonic_release_cannot_produce_a_binding_total(tmp_path, change):
    disang = tmp_path / "z/z-1/disang.rest"
    disang.parent.mkdir(parents=True)
    lines = _external_records("Lig_TR", [3, 90, -15, 80, 1, -175]).splitlines()
    if change == "missing":
        lines = []
    elif change == "duplicate":
        lines.append(lines[-1])
    elif change == "disconnected":
        lines[-1] = lines[-1].replace("1,4,5,6", "8,9,10,11")
    elif change == "flat_bottom":
        lines[0] = lines[0].replace("r3=3", "r3=4")
    else:
        lines[0] = lines[0].replace("r4=999", "r4=3.1")
    disang.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="external restraint|radial restraint|non-harmonic"):
        analysis_mod.analyze_lig_task(str(tmp_path), "LIG", ["z"], (), 300.0, "tip3p",
                                      {"z": [0, 1]}, dt=.004)
    assert not (tmp_path / "Results/Results.dat").exists()


def test_unmatched_production_disang_rejects_cycle(tmp_path):
    for i, r in enumerate([2, 3]):
        disang = tmp_path / f"z/z0{i}/disang.rest"
        disang.parent.mkdir(parents=True)
        disang.write_text(_external_records("Lig_TR", [r, 80, 90]))
    with pytest.raises(ValueError, match="Production windows disagree"):
        analysis_mod.analyze_lig_task(str(tmp_path), "LIG", ["z"], (), 300., "tip3p",
                                      {"z": [0, 1]}, dt=.004)


def test_sampled_ion_guards_use_executed_inventory_and_common_forces(tmp_path):
    wall = "&rst iat=1,2, r1=0, r2=10, r3=999, r4=999, rk2=2, rk3=0, &end #Ion_Guard"
    def observation(i, content, count):
        window = tmp_path / f"z0{i}"
        window.mkdir()
        mdout = window / "md-00.out"
        mdout.write_text(f"Restraints will be read from file: disang.rest\nNumber of restraints read = {count}\n")
        (window / "disang.rest").write_text(content)
        return str(mdout), analysis_mod._ion_guard_observation(mdout)
    guarded = observation(0, wall, 1)
    free = observation(1, "", 0)
    with pytest.raises(ValueError, match="Inconsistent ion-guard Hamiltonians"):
        analysis_mod._check_ion_guard_observations([free, guarded])
    shifted = observation(2, wall.replace("r2=10", "r2=12"), 1)
    with pytest.raises(ValueError, match="distances, or strengths"):
        analysis_mod._check_ion_guard_observations([guarded, shifted])
    with pytest.raises(ValueError, match="Amber read 2 restraints"):
        observation(3, wall, 2)


def test_septop_signs_close_the_two_absolute_cycles():
    direction = analysis_mod.COMPONENT_DIRECTION_DICT
    z_ref, z_alt = 19.0, 14.0
    release_ref, release_alt = -8.0, -6.0
    bind_ref = direction["z"] * z_ref + direction["Boresch"] * release_ref
    bind_alt = direction["z"] * z_alt + direction["Boresch"] * release_alt
    for ref_label, alt_label in (("Boresch_REF", "Boresch_ALT"), ("Reduced_TR_REF", "Reduced_TR_ALT")):
        x = z_ref - z_alt
        ddg = direction["x"] * x + direction[ref_label] * release_ref + direction[alt_label] * release_alt
        assert ddg == bind_alt - bind_ref == 3.0


def test_portable_results_require_a_finite_aggregate(tmp_path):
    from batter.orchestrate.results_io import parse_results_dat, fallback_totals_from_json
    table = tmp_path / "Results.dat"
    table.write_text("z 10 0.1\nTotal nan nan\n")
    (tmp_path / "z_results.json").write_text('{"fe": 10, "fe_error": 0.1}')
    assert parse_results_dat(table)[:2] == fallback_totals_from_json(tmp_path) == (None, None)
    exact = {"total_dG": -10.2344, "total_se": 0.123}
    (tmp_path / "fe_timeseries.json").write_text(json.dumps(exact))
    table.write_text("Total -10.23 0.12\n")
    assert parse_results_dat(table)[:2] == (-10.2344, 0.123)
    table.write_text("Total -13.23 0.12\n")
    assert parse_results_dat(table)[:2] == (-13.23, 0.12)


@pytest.mark.parametrize("fault", ["missing_window", "missing_endpoint", "wrong_sampled_state", "nonfinite_energy"])
def test_incomplete_alchemical_cycle_never_reaches_mbar(tmp_path, fault):
    (tmp_path / "z").mkdir()
    ana = analysis_mod.MBARAnalysis(str(tmp_path), "z", [0, 1], 310., dt=.004)
    grid = [0.1, 0.9] if fault == "missing_endpoint" else [0., 1.]
    frames = []
    for i in range(2):
        state = 0.0 if fault == "wrong_sampled_state" else grid[i]
        index = pd.MultiIndex.from_tuples([(0., state)], names=["time", "lambdas"])
        frames.append(pd.DataFrame([[0., 0.]], index=index, columns=grid))
    if fault == "missing_window":
        ana.windows = [0, 2]
    if fault == "nonfinite_energy":
        frames[-1].iloc[0, 0] = np.inf
    ana._data_list = frames
    ana._data_initialized = True
    with pytest.raises(ValueError, match="sampled windows|lambda 0 and 1|complete MBAR grid"):
        ana.run_analysis()


def test_sampled_x_mask_mismatch_rejects_retained_segment(tmp_path, monkeypatch):
    output = _dd_solvent_output(tmp_path / "x/x00", 1, 0)
    monkeypatch.setattr(analysis_mod, "extract_u_nk", _dd_test_samples)
    def reject(mdout):
        assert mdout == output
        raise ValueError("Incompatible sampled RBFE masks")
    monkeypatch.setattr(analysis_mod, "validate_sampled_x_masks", reject)
    with pytest.raises(ValueError, match="Incompatible sampled RBFE"):
        analysis_mod.MBARAnalysis._extract_all_for_window(0, str(tmp_path/"x"), "x", 298., 0, False)


def test_mbar_rejects_mixed_receptor_com_ensembles(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis_mod, "extract_u_nk", _dd_test_samples)
    for i, k in enumerate((0, 10)):
        window = tmp_path / "z" / f"z0{i}"
        out = _dd_solvent_output(window, 1, 0)
        out.write_text("&cntrl\n nmropt=1,infe=0,\n/\nDISANG=disang.rest\n")
        (window / "disang.rest").write_text(
            f"&rst iat=-1,-1, igr1=1,0, igr2=3,7,0, r1=0,r2=0,r3=3,r4=999,rk2={k},rk3={k}, &end\n"
        )
    analysis = analysis_mod.MBARAnalysis(str(tmp_path), "z", [0, 1], 298., dt=.004, detect_equil=False, n_jobs=1)
    with pytest.raises(ValueError, match="Different receptor COM Hamiltonians"):
        analysis.get_mbar_data()
