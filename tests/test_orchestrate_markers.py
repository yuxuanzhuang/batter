from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from batter.orchestrate import markers
from batter.orchestrate.markers import _spec_satisfied
from batter.orchestrate.state_registry import register_phase_state
from batter.pipeline.pipeline import Pipeline
from batter.systems.core import SimSystem


def _make_system(root) -> SimSystem:
    return SimSystem(name=root.name, root=root, meta={"ligand": root.name})


def _register_example(root, phase: str) -> None:
    register_phase_state(
        root,
        phase,
        required=["marker.ok"],
        success=["marker.ok"],
        failure=["marker.fail"],
    )


def test_partition_children_by_status(tmp_path):
    phase = "example_phase"
    ok_root = tmp_path / "ok"
    fail_root = tmp_path / "fail"
    ok_root.mkdir()
    fail_root.mkdir()

    for root in (ok_root, fail_root):
        _register_example(root, phase)

    (ok_root / "marker.ok").write_text("done")
    (fail_root / "marker.fail").write_text("boom")

    systems = [_make_system(ok_root), _make_system(fail_root)]
    ok, bad = markers.partition_children_by_status(systems, phase)

    assert [s.name for s in ok] == ["ok"]
    assert [s.name for s in bad] == ["fail"]


def test_handle_phase_failures_prune_and_raise(tmp_path):
    phase = "example_phase"
    ok_root = tmp_path / "ok"
    fail_root = tmp_path / "fail"
    ok_root.mkdir()
    fail_root.mkdir()

    for root in (ok_root, fail_root):
        _register_example(root, phase)

    (ok_root / "marker.ok").write_text("done")
    (fail_root / "marker.fail").write_text("boom")

    systems = [_make_system(ok_root), _make_system(fail_root)]

    pruned = markers.handle_phase_failures(list(systems), phase, mode="prune")
    assert [s.name for s in pruned] == ["ok"]

    with pytest.raises(RuntimeError) as exc:
        markers.handle_phase_failures(list(systems), phase, mode="raise")
    msg = str(exc.value)
    assert "batter run <run.yaml> --on-failure retry" in msg
    assert "batter run <run.yaml> --clean-failures" in msg


def test_handle_phase_failures_retry_removes_jobid(tmp_path):
    phase = "example_phase"
    fail_root = tmp_path / "fail"
    fail_root.mkdir()
    _register_example(fail_root, phase)

    (fail_root / "marker.fail").write_text("boom")
    (fail_root / "JOBID").write_text("12345\n")

    systems = [_make_system(fail_root)]
    retried = markers.handle_phase_failures(list(systems), phase, mode="retry")

    assert [s.name for s in retried] == ["fail"]
    assert not (fail_root / "marker.fail").exists()
    assert not (fail_root / "JOBID").exists()


def test_filter_needing_phase_and_is_done(tmp_path):
    phase = "example_phase"
    done_root = tmp_path / "done"
    todo_root = tmp_path / "todo"
    done_root.mkdir()
    todo_root.mkdir()

    for root in (done_root, todo_root):
        _register_example(root, phase)

    (done_root / "marker.ok").write_text("done")

    done_sys = _make_system(done_root)
    todo_sys = _make_system(todo_root)

    assert markers.is_done(done_sys, phase) is True
    remaining = markers.filter_needing_phase([done_sys, todo_sys], phase)
    assert [s.name for s in remaining] == ["todo"]


def test_equil_analysis_requires_current_stable_distance_for_auto_anchor(tmp_path):
    root = tmp_path / "lig"
    equil = root / "equil"
    equil.mkdir(parents=True)
    (equil / "representative.pdb").write_text("MODEL\nENDMDL\n")
    stable_path = equil / "stable_boresch_distance.json"
    prolif_path = equil / "prolif_interactions.json"
    stable_path.write_text(json.dumps({"schema_version": 1}) + "\n")

    auto_anchor_system = _make_system(root)
    assert markers.is_done(auto_anchor_system, "equil_analysis") is False
    prolif_path.write_text(
        json.dumps(
            {
                "schema_version": markers._PROLIF_INTERACTIONS_SCHEMA_VERSION,
                "usable": True,
            }
        )
        + "\n"
    )

    stable_path.write_text(
        json.dumps(
            {
                "schema_version": markers._STABLE_BORESCH_DISTANCE_SCHEMA_VERSION,
                "usable": False,
                "reason": "no pair",
            }
        )
        + "\n"
    )
    assert markers.is_done(auto_anchor_system, "equil_analysis") is True

    prolif_path.write_text(
        json.dumps(
            {
                "schema_version": markers._PROLIF_INTERACTIONS_SCHEMA_VERSION - 1,
                "usable": True,
            }
        )
        + "\n"
    )
    assert markers.is_done(auto_anchor_system, "equil_analysis") is False
    prolif_path.write_text(
        json.dumps(
            {
                "schema_version": markers._PROLIF_INTERACTIONS_SCHEMA_VERSION,
                "usable": True,
            }
        )
        + "\n"
    )
    assert markers.is_done(auto_anchor_system, "equil_analysis") is True

    stable_path.write_text(json.dumps({"schema_version": 1}) + "\n")
    pinned_receptor_anchor_system = SimSystem(
        name=root.name,
        root=root,
        anchors=("resid 10 and name CA",),
        meta={"ligand": root.name},
    )
    assert markers.is_done(pinned_receptor_anchor_system, "equil_analysis") is False

    stable_path.write_text(
        json.dumps(
            {
                "schema_version": markers._STABLE_BORESCH_DISTANCE_SCHEMA_VERSION,
                "usable": True,
            }
        )
        + "\n"
    )
    assert markers.is_done(pinned_receptor_anchor_system, "equil_analysis") is True


def test_prepare_fe_requires_current_stable_distance_when_equil_is_bound(tmp_path):
    root = tmp_path / "lig"
    equil = root / "equil"
    fe = root / "fe"
    equil.mkdir(parents=True)
    fe.mkdir()
    (equil / "representative.pdb").write_text("MODEL\nENDMDL\n")
    (fe / "prepare_fe.ok").write_text("done\n")
    (fe / "prepare_fe_windows.ok").write_text("done\n")
    stable_path = equil / "stable_boresch_distance.json"
    stable_path.write_text(json.dumps({"schema_version": 1}) + "\n")

    system = _make_system(root)
    assert markers.is_done(system, "prepare_fe") is False

    stable_path.write_text(
        json.dumps(
            {
                "schema_version": markers._STABLE_BORESCH_DISTANCE_SCHEMA_VERSION,
                "usable": True,
            }
        )
        + "\n"
    )
    assert markers.is_done(system, "prepare_fe") is True


@dataclass
class StubBackend:
    calls: List[str]

    def __init__(self):
        self.calls = []

    def run_parallel(self, pipeline, systems, description="", max_workers=None):
        self.calls.append(description or "run")


def test_run_phase_skipping_done_behavior(tmp_path):
    phase = "example_phase"

    todo_root = tmp_path / "todo"
    todo_root.mkdir()
    _register_example(todo_root, phase)
    todo_system = _make_system(todo_root)

    backend = StubBackend()
    pipeline = Pipeline([])

    skipped = markers.run_phase_skipping_done(pipeline, [todo_system], phase, backend)
    assert skipped is False
    assert backend.calls == [phase]

    done_root = tmp_path / "done"
    done_root.mkdir()
    _register_example(done_root, phase)
    (done_root / "marker.ok").write_text("done")
    done_system = _make_system(done_root)

    backend2 = StubBackend()
    skipped_done = markers.run_phase_skipping_done(pipeline, [done_system], phase, backend2)
    assert skipped_done is True
    assert backend2.calls == []


def test_run_phase_skipping_done_allows_prune_on_backend_error(tmp_path):
    phase = "example_phase"
    todo_root = tmp_path / "todo"
    todo_root.mkdir()
    _register_example(todo_root, phase)
    todo_system = _make_system(todo_root)
    pipeline = Pipeline([])

    class FailingBackend:
        def __init__(self):
            self.calls = 0

        def run_parallel(self, pipeline, systems, description="", max_workers=None):
            self.calls += 1
            raise RuntimeError("boom")

    backend = FailingBackend()
    skipped = markers.run_phase_skipping_done(
        pipeline,
        [todo_system],
        phase,
        backend,
        on_failure="prune",
    )
    assert skipped is False
    assert backend.calls == 1

    backend2 = FailingBackend()
    with pytest.raises(RuntimeError):
        markers.run_phase_skipping_done(
            pipeline,
            [todo_system],
            phase,
            backend2,
            on_failure="raise",
        )
    assert backend2.calls == 1


def test_spec_satisfied_writes_progress(tmp_path):
    run_root = tmp_path / "run"
    root = run_root / "simulations" / "LIG1"
    (run_root / "artifacts").mkdir(parents=True)
    (run_root / "simulations").mkdir(parents=True)
    target = root / "foo" / "FINISHED"
    target.parent.mkdir(parents=True)
    target.write_text("")
    spec = [["foo/FINISHED"]]

    assert _spec_satisfied(root, spec, "fe") is True

    progress = run_root / "artifacts" / "progress" / "fe" / "simulations__LIG1.csv"
    assert progress.exists()
    assert "foo/FINISHED" in progress.read_text()


def test_prepare_fe_progress_path(tmp_path):
    run_root = tmp_path / "run"
    root = run_root / "simulations" / "LIG1"
    (run_root / "artifacts").mkdir(parents=True)
    (run_root / "simulations").mkdir(parents=True)
    target = root / "foo" / "FINISHED"
    target.parent.mkdir(parents=True)
    target.write_text("")
    spec = [["foo/FINISHED"]]

    assert _spec_satisfied(root, spec, "prepare_fe") is True

    progress = (
        run_root
        / "artifacts"
        / "progress"
        / "prepare_fe"
        / "simulations__LIG1.csv"
    )
    assert progress.exists()
    assert "foo/FINISHED" in progress.read_text()


def test_prepare_fe_weak_saved_state_requires_windows_marker(tmp_path):
    root = tmp_path / "LIG1"
    root.mkdir()
    register_phase_state(
        root,
        "prepare_fe",
        required=[["fe/prepare_fe.ok"]],
        success=[["fe/prepare_fe.ok"]],
    )
    fe_root = root / "fe"
    fe_root.mkdir()
    (fe_root / "prepare_fe.ok").write_text("ok\n")

    system = _make_system(root)
    assert markers.is_done(system, "prepare_fe") is False

    (fe_root / "prepare_fe_windows.ok").write_text("ok\n")
    assert markers.is_done(system, "prepare_fe") is True


def test_equil_progress_invalidated_when_finished_marker_missing(tmp_path):
    run_root = tmp_path / "run"
    root = run_root / "simulations" / "LIG1"
    (run_root / "artifacts" / "progress" / "equil").mkdir(parents=True, exist_ok=True)
    (run_root / "simulations").mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)

    # stale cache from a prior failed run (marker was removed manually later)
    progress = run_root / "artifacts" / "progress" / "equil" / "simulations__LIG1.csv"
    progress.write_text("equil/FAILED,1\n")

    systems = [_make_system(root)]
    remaining = markers.filter_needing_phase(systems, "equil")

    assert [s.name for s in remaining] == ["LIG1"]
    assert progress.exists() is False


def test_removing_cached_artifact_invalidates_success(tmp_path):
    system = _make_system(tmp_path)
    marker = tmp_path / "marker.ok"
    _register_example(tmp_path, "example_phase")
    marker.touch()
    assert markers.is_done(system, "example_phase")
    marker.unlink()
    assert not markers.is_done(system, "example_phase")
    assert markers.partition_children_by_status([system], "example_phase") == ([], [system])


def test_retry_preserves_completed_windows_and_outstanding_jobids(tmp_path):
    windows = [tmp_path / "fe" / "z" / f"z{i:02d}" for i in range(3)]
    for i, window in enumerate(windows):
        window.mkdir(parents=True)
        (window / "JOBID").write_text(str(123 + i))
    (windows[0] / "FINISHED").touch()
    (windows[1] / "FAILED").touch()
    system = _make_system(tmp_path)
    assert markers.handle_phase_failures([system], "fe", "retry") == [system]
    assert (windows[0] / "FINISHED").exists()
    assert (windows[0] / "JOBID").read_text() == "123"
    assert not (windows[1] / "FAILED").exists()
    assert not (windows[1] / "JOBID").exists()
    assert (windows[2] / "JOBID").read_text() == "125"


def test_retry_before_any_marker_exists(tmp_path):
    _register_example(tmp_path, "example_phase")
    child = _make_system(tmp_path)
    assert markers.handle_phase_failures([child], "example_phase", "retry") == [child]


def test_retry_keeps_completed_receipt_with_stale_failure(tmp_path):
    finished = tmp_path / "fe" / "z" / "z00"
    failed = tmp_path / "fe" / "z" / "z01"
    for folder in (finished, failed):
        folder.mkdir(parents=True)
        (folder / "FAILED").touch()
        (folder / "JOBID").write_text("42\n")
    (finished / "FINISHED").touch()
    (failed / "EQ_FINISHED").touch()  # This is a production retry.
    child = _make_system(tmp_path)
    assert markers.handle_phase_failures([child], "fe", "retry") == [child]
    assert not (finished / "FAILED").exists()
    assert (finished / "JOBID").read_text() == "42\n"
    assert not (failed / "JOBID").exists()


def test_retry_rechecks_failure_after_acquiring_submission_lock(tmp_path, monkeypatch):
    from contextlib import contextmanager

    _register_example(tmp_path, "example_phase")
    marker = tmp_path / "marker.fail"
    marker.touch()

    @contextmanager
    def acquire_after_competing_retry(workdir):
        assert workdir == tmp_path
        marker.unlink()
        (tmp_path / "JOBID").write_text("43\n")
        yield

    monkeypatch.setattr(markers, "_job_lock", acquire_after_competing_retry)
    child = _make_system(tmp_path)
    assert markers.handle_phase_failures([child], "example_phase", "retry") == [child]
    assert (tmp_path / "JOBID").read_text() == "43\n"


def test_failed_reanalysis_cannot_advance_stale_artifacts(tmp_path):
    equil = tmp_path / "equil"
    equil.mkdir()
    (equil / "representative.pdb").touch()
    (equil / "prolif_interactions.json").write_text(
        json.dumps({"schema_version": markers._PROLIF_INTERACTIONS_SCHEMA_VERSION})
    )
    (equil / "stable_boresch_distance.json").write_text('{"schema_version":1}')
    system = _make_system(tmp_path)
    assert not markers.is_done(system, "equil_analysis")
    assert markers.partition_children_by_status([system], "equil_analysis") == ([], [system])


def test_archived_representative_without_trajectory_can_advance_then_refresh(tmp_path, monkeypatch):
    from batter.exec.handlers import equil_analysis
    from batter.pipeline.step import Step

    system = _make_system(tmp_path)
    equil = tmp_path / "equil"
    equil.mkdir()
    (equil / "FINISHED").touch()
    (equil / "full.pdb").write_text("original topology")
    (equil / "representative.pdb").write_text("archived structure")
    (equil / "representative.rst7").write_text("archived coordinates")

    def from_representative(*, paths, **kwargs):
        paths["prolif_interactions"].write_text(json.dumps({
            "schema_version": markers._PROLIF_INTERACTIONS_SCHEMA_VERSION,
            "mode": "representative_only",
        }))

    monkeypatch.setattr(equil_analysis, "_write_representative_only_prolif", from_representative)
    params = {"sim": {"system_name": "archive", "fe_type": "md", "eq_steps": 100},
              "store_debug_files": True}
    result = equil_analysis.equil_analysis_handler(Step(name="equil_analysis"), system, params)
    stable = json.loads(result.artifacts["stable_boresch_distance"].read_text())
    assert stable["mode"] == "archived_representative"
    assert stable["usable"] is False
    assert (equil / "representative.pdb").read_text() == "archived structure"
    assert markers.partition_children_by_status([system], "equil_analysis") == ([system], [])
    # An incomplete archive cannot be treated as a completed analysis.
    restart = equil / "representative.rst7"
    restart.write_bytes(b"")
    assert not markers.is_done(system, "equil_analysis")
    restart.write_text("restored coordinates")
    # Restoring trajectories allows trajectory-based analysis on the next resume.
    (equil / "md-01.nc").write_bytes(bytes(2048))
    assert not markers.is_done(system, "equil_analysis")
