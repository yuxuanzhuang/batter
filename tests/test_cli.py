from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import click
import pandas as pd
import pytest
from click.testing import CliRunner

from batter.cli.run import cli
from batter.api import run_analysis_from_execution
from batter.runtime.fe_repo import FERecord, FEResultsRepository, WindowResult
from batter.runtime.portable import ArtifactStore
from tests.data import EQUIL_FINISHED_DIR, FE_FINISHED_EXECUTION_DIR


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


def test_slurm_env_capture_prefers_invoked_batter_script(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from batter.cli import shared as cli_shared

    invoked_batter = tmp_path / "dev_env" / "bin" / "batter"
    fallback_batter = tmp_path / "base_env" / "bin" / "batter"
    invoked_batter.parent.mkdir(parents=True)
    fallback_batter.parent.mkdir(parents=True)
    invoked_batter.write_text("#!/usr/bin/env python\n")
    fallback_batter.write_text("#!/usr/bin/env python\n")

    monkeypatch.setattr(sys, "argv", [str(invoked_batter), "run"])
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fallback_batter) if name == "batter" else None,
    )

    assert cli_shared._which_batter() == str(invoked_batter)
    assert f"BATTER_ENV_BIN={invoked_batter.parent}" in (
        cli_shared._batter_path_export_block()
    )


def test_manager_command_block_preserves_failure_status() -> None:
    from batter.cli import shared as cli_shared

    block = cli_shared._manager_command_with_status("bash -c 'exit 23'")
    result = subprocess.run(["bash", "-c", block], text=True, capture_output=True)

    assert result.returncode == 23
    assert "Job completed." not in result.stdout
    assert "BATTER manager failed with status 23." in result.stderr


def test_cli_run_invokes_run_from_yaml(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text("dummy: true\n")

    class DummySection:
        def __init__(self, **values):
            self.__dict__.update(values)

        def model_copy(self, update: dict | None = None):
            data = dict(self.__dict__)
            if update:
                data.update(update)
            return DummySection(**data)

    class DummyRunConfig:
        def __init__(self, run=None):
            default_run = {"output_folder": "out", "run_id": "auto", "dry_run": False}
            run_data = dict(default_run)
            if run:
                run_data.update(run)
            self.protocol = "rbfe"
            self.run = DummySection(**run_data)

        def model_copy(self, update: dict | None = None):
            data = {"run": self.run}
            if update:
                data.update(update)
            run_payload = data["run"]
            if isinstance(run_payload, DummySection):
                run_values = dict(run_payload.__dict__)
            else:
                run_values = dict(run_payload)
            return DummyRunConfig(run=run_values)

        def resolved_sim_config(self):
            return object()

    monkeypatch.setattr(
        "batter.cli.run_cmds.RunConfig.load",
        staticmethod(lambda path: DummyRunConfig()),
    )

    called = {}

    def fake_run_from_yaml(path, **kwargs):
        called["path"] = path
        called["kwargs"] = kwargs

    monkeypatch.setattr("batter.cli.run_cmds.run_from_yaml", fake_run_from_yaml)

    result = runner.invoke(
        cli,
        [
            "run",
            str(yaml_path),
            "--on-failure",
            "prune",
            "--run-id",
            "test",
            "--allow-run-id-mismatch",
            "--dry-run",
            "--only-rbfe-network",
        ],
    )
    assert result.exit_code == 0
    assert called["path"] == yaml_path
    assert called["kwargs"]["on_failure"] == "prune"
    assert called["kwargs"]["run_overrides"]["run_id"] == "test"
    assert called["kwargs"]["run_overrides"]["allow_run_id_mismatch"] is True
    assert called["kwargs"]["run_overrides"]["dry_run"] is True
    assert called["kwargs"]["run_overrides"]["only_rbfe_network"] is True


def test_cli_run_preserves_yaml_on_failure_when_flag_omitted(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text("dummy: true\n")

    class DummySection:
        def __init__(self, **values):
            self.__dict__.update(values)

        def model_copy(self, update: dict | None = None):
            data = dict(self.__dict__)
            if update:
                data.update(update)
            return DummySection(**data)

    class DummyRunConfig:
        def __init__(self, run=None):
            default_run = {"output_folder": "out", "run_id": "auto", "dry_run": False}
            run_data = dict(default_run)
            if run:
                run_data.update(run)
            self.run = DummySection(**run_data)

        def model_copy(self, update: dict | None = None):
            data = {"run": self.run}
            if update:
                data.update(update)
            run_payload = data["run"]
            if isinstance(run_payload, DummySection):
                run_values = dict(run_payload.__dict__)
            else:
                run_values = dict(run_payload)
            return DummyRunConfig(run=run_values)

        def resolved_sim_config(self):
            return object()

    monkeypatch.setattr(
        "batter.cli.run_cmds.RunConfig.load",
        staticmethod(lambda path: DummyRunConfig()),
    )

    called = {}

    def fake_run_from_yaml(path, **kwargs):
        called["path"] = path
        called["kwargs"] = kwargs

    monkeypatch.setattr("batter.cli.run_cmds.run_from_yaml", fake_run_from_yaml)

    result = runner.invoke(cli, ["run", str(yaml_path)])
    assert result.exit_code == 0
    assert called["path"] == yaml_path
    assert called["kwargs"]["on_failure"] is None


def test_cli_fe_list_table(monkeypatch, tmp_path: Path, runner: CliRunner) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    df = pd.DataFrame(
        [
            {
                "run_id": "run1",
                "system_name": "sys",
                "fe_type": "abfe",
                "temperature": 300.0,
                "method": "mbar",
                "total_dG": -5.1,
                "total_se": 0.2,
                "created_at": "2024-01-01T00:00:00Z",
            }
        ]
    )
    monkeypatch.setattr("batter.cli.fe_cmds.list_fe_runs", lambda path: df)

    result = runner.invoke(cli, ["fe", "list", str(work_dir)])
    assert result.exit_code == 0
    assert "run1" in result.output
    assert "sys" in result.output


def test_cli_fe_show(monkeypatch, tmp_path: Path, runner: CliRunner) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    record = FERecord(
        run_id="run1",
        ligand="LIG1",
        mol_name="LIG",
        system_name="sys",
        fe_type="abfe",
        temperature=300.0,
        total_dG=-5.0,
        total_se=0.2,
        components=["elec"],
        windows=[
            WindowResult(component="elec", lam=0.0, dG=-1.0),
        ],
    )
    monkeypatch.setattr(
        "batter.cli.fe_cmds.load_fe_run",
        lambda path, run_id, ligand=None: record,
    )

    result = runner.invoke(
        cli, ["fe", "show", str(work_dir), "run1", "--ligand", "LIG1"]
    )
    assert result.exit_code == 0
    assert "run_id     : run1" in result.output
    assert "total_dG   : -5.000" in result.output


def test_cli_fe_analysis_inclusion_interactive_updates_flag(
    tmp_path: Path, runner: CliRunner
) -> None:
    work_dir = tmp_path / "work"
    repo = FEResultsRepository(ArtifactStore(work_dir))
    repo.save(
        FERecord(
            run_id="run1",
            ligand="A~B",
            mol_name="A",
            system_name="sys",
            fe_type="rbfe",
            temperature=300.0,
            total_dG=1.0,
            total_se=0.2,
            components=["x"],
            protocol="rbfe",
        )
    )

    result = runner.invoke(
        cli,
        ["fe", "analysis-inclusion", str(work_dir)],
        input="disable 1\nquit\n",
    )

    assert result.exit_code == 0
    assert "Disabled 1 index row" in result.output
    row = repo.index().iloc[0]
    assert bool(row["include_in_analysis"]) is False


def test_cli_run_slurm_submit_uses_header(monkeypatch, tmp_path: Path, runner: CliRunner) -> None:
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text("dummy: true\n")
    header_root = tmp_path / "headers"
    fake_batter = tmp_path / "env" / "bin" / "batter"
    fake_batter.parent.mkdir(parents=True)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fake_batter) if name == "batter" else None,
    )

    class DummySection:
        def __init__(self, **values):
            self.__dict__.update(values)

        def model_copy(self, update: dict | None = None):
            data = dict(self.__dict__)
            if update:
                data.update(update)
            return DummySection(**data)

    class DummyRunConfig:
        def __init__(self, run=None):
            default_run = {
                "output_folder": tmp_path / "out",
                "run_id": "auto",
                "dry_run": False,
                "slurm": None,
                "slurm_header_dir": header_root,
                "allow_run_id_mismatch": False,
                "email_on_completion": "dest@example.com",
            }
            run_data = dict(default_run)
            if run:
                run_data.update(run)
            self.run = DummySection(**run_data)
            self.create = DummySection(system_name="sys")
            self.protocol = "abfe"

        def model_copy(self, update: dict | None = None):
            data = {"run": self.run}
            if update:
                data.update(update)
            run_payload = data["run"]
            run_values = dict(run_payload.__dict__)
            return DummyRunConfig(run=run_values)

        def resolved_sim_config(self):
            return object()

    monkeypatch.setattr(
        "batter.cli.run_cmds.RunConfig.load",
        staticmethod(lambda path: DummyRunConfig()),
    )
    monkeypatch.setattr(
        "batter.cli.run_cmds._preflight_required_packages_for_cli",
        lambda: None,
    )

    rendered = {}

    def fake_render(name, header_path, body_path, replacements, header_root=None):
        rendered["header_root"] = header_root
        return "#SBATCH --dummy\n"

    monkeypatch.setattr(
        "batter.cli.run_cmds.render_slurm_with_header_body", fake_render
    )

    class DummyProc:
        returncode = 0
        stdout = "Submitted batch job 123"
        stderr = ""

    calls = {}

    def fake_run(cmd, stdout=None, stderr=None, text=None):
        calls["cmd"] = cmd
        return DummyProc()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli, ["run", str(yaml_path), "--slurm-submit"])
    assert result.exit_code == 0
    # ensure header_root threaded through to renderer
    assert rendered["header_root"] == header_root
    # job script should be written under temp path
    scripts = list(tmp_path.glob("*_job_manager.sbatch"))
    assert len(scripts) == 1
    assert scripts[0].exists()
    script_text = scripts[0].read_text()
    assert "#SBATCH --job-name=fep_" in script_text
    assert "#SBATCH --signal=B:USR1@60" in script_text
    assert "/simulations/manager" in script_text
    assert "__JOB_NAME__" not in script_text
    assert "--on-failure" not in script_text
    assert "# BATTER environment captured at submit time" in script_text
    assert f"BATTER_ENV_BIN={fake_batter.parent}" in script_text
    assert 'export PATH="$BATTER_ENV_BIN:$PATH"' in script_text
    assert script_text.index("BATTER_ENV_BIN=") < script_text.index(
        str(yaml_path.resolve())
    )
    assert "trap batter_manager_notify_timeout USR1" in script_text
    assert "_notify-run-timeout" in script_text
    assert "The run is not finished yet" not in script_text
    assert f"run {yaml_path.resolve()} --slurm-submit" in script_text
    # sbatch invoked on the generated script
    assert scripts[0].name in calls["cmd"]


@pytest.mark.parametrize("entry", ["run", "run-exec"])
@pytest.mark.parametrize("override", [None, "owners"])
def test_pilot_manager_partition(monkeypatch, tmp_path, runner, entry, override):
    source = Path(__file__).resolve().parents[1] / "examples/adrb2_sdr_pilot.yaml"
    execution = tmp_path / "executions" / "g1i-pilot"
    stored = execution / "artifacts/config/run_config.yaml"
    stored.parent.mkdir(parents=True)
    shutil.copyfile(source, stored)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("batter.cli.run_cmds._preflight_required_packages_for_cli", lambda: None)
    monkeypatch.setattr(
        "batter.cli.run_cmds.render_slurm_with_header_body",
        lambda *args, **kwargs: "#!/bin/bash\n#SBATCH -p old\n",
    )
    calls = []

    def reject_submission(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, "", "partition unavailable")

    monkeypatch.setattr("batter.cli.run_cmds.subprocess.run", reject_submission)
    args = [entry, str(execution if entry == "run-exec" else stored), "--slurm-submit"]
    if override:
        args.extend(["--partition", override])
    result = runner.invoke(cli, args)
    (script,) = tmp_path.glob("*_job_manager.sbatch")
    assert calls == [["sbatch", "--partition", override or "rondror,owners", script.name]]
    assert result.exit_code == 1
    assert "partition unavailable" in result.output
    assert "Submitted jobscript" not in result.output
    if override:
        assert f"--partition {override}" in script.read_text()


def test_cli_run_slurm_submit_checks_dependencies_before_sbatch(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text("dummy: true\n")

    class DummySection:
        def __init__(self, **values):
            self.__dict__.update(values)

        def model_copy(self, update: dict | None = None):
            data = dict(self.__dict__)
            if update:
                data.update(update)
            return DummySection(**data)

    class DummyRunConfig:
        def __init__(self):
            self.run = DummySection(
                output_folder=tmp_path / "out",
                run_id="auto",
                dry_run=False,
                slurm_header_dir=None,
                allow_run_id_mismatch=False,
            )
            self.create = DummySection(system_name="sys")
            self.protocol = "abfe"

        def model_copy(self, update: dict | None = None):
            return self

        def resolved_sim_config(self):
            return object()

    monkeypatch.setattr(
        "batter.cli.run_cmds.RunConfig.load",
        staticmethod(lambda path: DummyRunConfig()),
    )

    def fail_preflight() -> None:
        raise click.ClickException("Missing required BATTER Python package(s): prolif")

    monkeypatch.setattr(
        "batter.cli.run_cmds._preflight_required_packages_for_cli",
        fail_preflight,
    )

    def fail_sbatch(*args, **kwargs):
        raise AssertionError("sbatch should not be called when preflight fails")

    monkeypatch.setattr("subprocess.run", fail_sbatch)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli, ["run", str(yaml_path), "--slurm-submit"])

    assert result.exit_code == 1
    assert "Missing required BATTER Python package(s): prolif" in result.output
    assert not list(tmp_path.glob("*_job_manager.sbatch"))


def test_cli_internal_timeout_notification_forwards_run_details(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text("dummy: true\n")
    run_dir = tmp_path / "work" / "executions" / "run1"
    resume_command = f"batter run {yaml_path} --slurm-submit"
    rc = object()
    called: dict[str, object] = {}

    monkeypatch.setattr(
        "batter.cli.run_cmds.RunConfig.load", staticmethod(lambda path: rc)
    )

    def fake_notify(config, run_id, execution_dir, command):
        called.update(
            config=config,
            run_id=run_id,
            run_dir=execution_dir,
            resume_command=command,
        )

    monkeypatch.setattr("batter.cli.run_cmds._notify_run_timeout", fake_notify)

    result = runner.invoke(
        cli,
        [
            "_notify-run-timeout",
            str(yaml_path),
            "--run-id",
            "run1",
            "--run-dir",
            str(run_dir),
            "--resume-command",
            resume_command,
        ],
    )

    assert result.exit_code == 0
    assert called == {
        "config": rc,
        "run_id": "run1",
        "run_dir": run_dir,
        "resume_command": resume_command,
    }


def test_cli_fe_analyze_invokes_api(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: dict[str, Any] = {}

    def fake_run(
        work_dir,
        run_id,
        *,
        ligand,
        components=None,
        n_workers,
        analysis_start_step,
        n_bootstraps=None,
        overwrite=True,
        raise_on_error=True,
    ):
        called["work_dir"] = work_dir
        called["run_id"] = run_id
        called["ligand"] = ligand
        called["components"] = components
        called["n_workers"] = n_workers
        called["analysis_start_step"] = analysis_start_step
        called["n_bootstraps"] = n_bootstraps
        called["overwrite"] = overwrite
        called["raise_on_error"] = raise_on_error

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run)
    result = runner.invoke(
        cli,
        [
            "fe",
            "analyze",
            str(tmp_path),
            "run1",
            "--ligand",
            "LIG1",
            "--workers",
            "3",
            "--analysis-start-step",
            "2500",
            "--n-bootstrap",
            "64",
        ],
    )
    assert result.exit_code == 0
    assert called["work_dir"] == tmp_path
    assert called["run_id"] == "run1"
    assert called["ligand"] == "LIG1"
    assert called["n_workers"] == 3
    assert called["analysis_start_step"] == 2500
    assert called["n_bootstraps"] == 64
    assert called["overwrite"] is False
    assert called["raise_on_error"] is False


def test_cli_fe_analyze_can_disable_global_equilibration(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: dict[str, Any] = {}

    def fake_run(work_dir, run_id, **kwargs):
        called.update(kwargs)

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)

    result = runner.invoke(
        cli,
        [
            "fe",
            "analyze",
            str(tmp_path),
            "run1",
            "--no-detect-equil",
        ],
    )

    assert result.exit_code == 0
    assert called["detect_equil"] is False


def test_cli_fe_analyze_slurm_submit_uses_job_manager(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    fake_batter = tmp_path / "env" / "bin" / "batter"
    fake_batter.parent.mkdir(parents=True)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fake_batter) if name == "batter" else None,
    )

    rendered = {}

    def fake_render(name, header_path, body_path, replacements, header_root=None):
        rendered["name"] = name
        rendered["header_path"] = header_path
        rendered["body_path"] = body_path
        rendered["replacements"] = replacements
        rendered["header_root"] = header_root
        return (
            "#!/usr/bin/env bash\n"
            "#SBATCH --job-name=old\n"
            "#SBATCH --partition=old\n"
        )

    monkeypatch.setattr(
        "batter.cli.fe_cmds.render_slurm_with_header_body", fake_render
    )

    class DummyProc:
        returncode = 0
        stdout = "Submitted batch job 456"
        stderr = ""

    calls = {}

    def fake_run(cmd, stdout=None, stderr=None, text=None):
        calls["cmd"] = cmd
        return DummyProc()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        cli,
        [
            "fe",
            "analyze",
            str(work_dir),
            "rep1",
            "--ligand",
            "LIG1",
            "--workers",
            "3",
            "--analysis-start-step",
            "2500",
            "--no-detect-equil",
            "--n-bootstrap",
            "64",
            "--overwrite",
            "--slurm-submit",
            "--partition",
            "gpu",
        ],
    )

    assert result.exit_code == 0
    assert rendered["name"] == "job_manager.header"
    assert rendered["header_root"] is None
    scripts = list(tmp_path.glob("*_job_manager.sbatch"))
    assert len(scripts) == 1
    script_text = scripts[0].read_text()
    assert "#SBATCH --job-name=fep_" in script_text
    assert "/fe_analyze/rep1" in script_text
    assert "#SBATCH --partition=gpu" in script_text
    assert "#SBATCH --account=BIP152" in script_text
    assert "# BATTER environment captured at submit time" in script_text
    assert f"BATTER_ENV_BIN={fake_batter.parent}" in script_text
    assert "fe analyze" in script_text
    assert str(work_dir.resolve()) in script_text
    assert "rep1" in script_text
    assert "--ligand LIG1" in script_text
    assert "--workers 3" in script_text
    assert "--analysis-start-step 2500" in script_text
    assert "--no-detect-equil" in script_text
    assert "--n-bootstrap 64" in script_text
    assert "--overwrite" in script_text
    assert "--no-raise-on-error" in script_text
    assert "--local-run" in script_text
    assert "--slurm-submit" not in script_text
    assert scripts[0].name in calls["cmd"]


def test_cli_fe_analyze_job_array_writes_script_and_tasks(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    work_dir = tmp_path / "work"
    run_dir = work_dir / "executions" / "rep1"
    index_dir = run_dir / "artifacts" / "ligand_params"
    config_dir = run_dir / "artifacts" / "config"
    index_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)
    (config_dir / "run_meta.json").write_text(json.dumps({"protocol": "abfe"}))
    (index_dir / "index.json").write_text(
        json.dumps(
            {
                "ligands": [
                    {"ligand": "LIG1", "residue_name": "l1"},
                    {"ligand": "LIG2", "residue_name": "l2"},
                ]
            }
        )
    )

    fake_batter = tmp_path / "env" / "bin" / "batter"
    fake_batter.parent.mkdir(parents=True)
    fake_batter.write_text("#!/bin/sh\n")
    fake_batter.chmod(0o755)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fake_batter) if name == "batter" else None,
    )

    def fail_run(*args, **kwargs):
        raise AssertionError("run_analysis_from_execution should not run")

    def fail_sbatch(*args, **kwargs):
        raise AssertionError("sbatch should not be called for --job-array")

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fail_run)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fail_run)
    monkeypatch.setattr("subprocess.run", fail_sbatch)

    script_path = tmp_path / "custom_array.sbatch"
    result = runner.invoke(
        cli,
        [
            "fe",
            "analyze",
            str(work_dir),
            "rep1",
            "--job-array",
            "--workers",
            "2",
            "--array-limit",
            "3",
            "--array-output",
            str(script_path),
            "--analysis-start-step",
            "2500",
            "--n-bootstrap",
            "64",
            "--overwrite",
            "--partition",
            "owners",
        ],
    )

    assert result.exit_code == 0
    assert "Wrote SLURM array script" in result.output
    assert script_path.exists()
    tasks_path = script_path.with_suffix(".tasks.tsv")
    assert tasks_path.read_text().splitlines() == ["rep1\tLIG1", "rep1\tLIG2"]
    script_text = script_path.read_text()
    assert "#SBATCH --partition=owners" in script_text
    assert "#SBATCH --account=BIP152" in script_text
    assert "#SBATCH --cpus-per-task=2" in script_text
    assert "#SBATCH --array=1-2%3" in script_text
    assert f"BATTER_ENV_BIN={fake_batter.parent}" in script_text
    assert "fe analyze" in script_text
    assert str(work_dir.resolve()) in script_text
    assert '--ligand "$TARGET"' in script_text
    assert '--workers "$WORKERS"' in script_text
    assert "--analysis-start-step 2500" in script_text
    assert "--n-bootstrap 64" in script_text
    assert "--overwrite" in script_text
    assert "--no-raise-on-error" in script_text
    assert "--local-run" in script_text
    assert "--job-array" not in script_text
    assert "--slurm-submit" not in script_text
    assert "unset PYTHONPATH" in script_text


def test_cli_fe_analyze_job_array_rbfe_endpoint_filter(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    work_dir = tmp_path / "work"
    run_dir = work_dir / "executions" / "rep1"
    index_dir = run_dir / "artifacts" / "ligand_params"
    config_dir = run_dir / "artifacts" / "config"
    trans_root = run_dir / "simulations" / "transformations"
    index_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)
    (trans_root / "A~B").mkdir(parents=True)
    (trans_root / "B~C").mkdir(parents=True)
    (config_dir / "run_meta.json").write_text(json.dumps({"protocol": "rbfe"}))
    (index_dir / "index.json").write_text(
        json.dumps(
            {
                "ligands": [
                    {"ligand": "A", "residue_name": "aaa"},
                    {"ligand": "B", "residue_name": "bbb"},
                    {"ligand": "C", "residue_name": "ccc"},
                ]
            }
        )
    )
    fake_batter = tmp_path / "env" / "bin" / "batter"
    fake_batter.parent.mkdir(parents=True)
    fake_batter.write_text("#!/bin/sh\n")
    fake_batter.chmod(0o755)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fake_batter) if name == "batter" else None,
    )

    script_path = tmp_path / "rbfe_array.sbatch"
    result = runner.invoke(
        cli,
        [
            "fe",
            "analyze",
            str(work_dir),
            "rep1",
            "--ligand",
            "A",
            "--job-array",
            "--array-output",
            str(script_path),
        ],
    )

    assert result.exit_code == 0
    assert script_path.with_suffix(".tasks.tsv").read_text().splitlines() == [
        "rep1\tA~B"
    ]
    script_text = script_path.read_text()
    assert "#SBATCH --partition=batch" in script_text
    assert "#SBATCH --account=BIP152" in script_text
    assert "#SBATCH --array=1-1%2" in script_text


def test_cli_fe_analyze_job_array_rbfe_septop_uses_pairs(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    work_dir = tmp_path / "work"
    run_dir = work_dir / "executions" / "rep1"
    index_dir = run_dir / "artifacts" / "ligand_params"
    config_dir = run_dir / "artifacts" / "config"
    trans_root = run_dir / "simulations" / "transformations"
    index_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)
    (trans_root / "A~B").mkdir(parents=True)
    (trans_root / "B~C").mkdir(parents=True)
    (config_dir / "run_meta.json").write_text(json.dumps({"protocol": "rbfe_septop"}))
    (index_dir / "index.json").write_text(
        json.dumps(
            {
                "ligands": [
                    {"ligand": "A", "residue_name": "aaa"},
                    {"ligand": "B", "residue_name": "bbb"},
                    {"ligand": "C", "residue_name": "ccc"},
                ]
            }
        )
    )
    fake_batter = tmp_path / "env" / "bin" / "batter"
    fake_batter.parent.mkdir(parents=True)
    fake_batter.write_text("#!/bin/sh\n")
    fake_batter.chmod(0o755)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fake_batter) if name == "batter" else None,
    )

    script_path = tmp_path / "septop_array.sbatch"
    result = runner.invoke(
        cli,
        [
            "fe",
            "analyze",
            str(work_dir),
            "rep1",
            "--job-array",
            "--array-output",
            str(script_path),
        ],
    )

    assert result.exit_code == 0
    assert script_path.with_suffix(".tasks.tsv").read_text().splitlines() == [
        "rep1\tA~B",
        "rep1\tB~C",
    ]
    assert "#SBATCH --array=1-2%2" in script_path.read_text()


def test_cli_fe_analyze_job_array_rejects_slurm_submit(
    tmp_path: Path, runner: CliRunner
) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    result = runner.invoke(
        cli,
        ["fe", "analyze", str(work_dir), "rep1", "--job-array", "--slurm-submit"],
    )

    assert result.exit_code == 1
    assert "--job-array cannot be combined with --slurm-submit" in result.output


def test_cli_fe_analyze_accepts_execution_dir(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: dict[str, Any] = {}
    run_dir = tmp_path / "tyk2_rbfe" / "executions" / "rep3"
    run_dir.mkdir(parents=True)

    def fake_run(
        work_dir,
        run_id,
        *,
        ligand,
        components=None,
        n_workers,
        analysis_start_step,
        n_bootstraps=None,
        overwrite=True,
        raise_on_error=True,
    ):
        called["work_dir"] = work_dir
        called["run_id"] = run_id

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run)

    result = runner.invoke(cli, ["fe", "analyze", str(run_dir)])

    assert result.exit_code == 0
    assert called == {"work_dir": tmp_path / "tyk2_rbfe", "run_id": "rep3"}


def test_cli_fe_analyze_can_disable_raise(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: dict[str, Any] = {}

    def fake_run(
        work_dir,
        run_id,
        *,
        ligand,
        components=None,
        n_workers,
        analysis_start_step,
        n_bootstraps=None,
        overwrite=True,
        raise_on_error=True,
    ):
        called["raise_on_error"] = raise_on_error

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run)
    result = runner.invoke(
        cli,
        [
            "fe",
            "analyze",
            str(tmp_path),
            "run1",
            "--no-raise-on-error",
        ],
    )
    assert result.exit_code == 0
    assert called["raise_on_error"] is False


def test_cli_fe_analyze_uses_all_runs_when_run_id_omitted(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: list[tuple[Path, str | None]] = []

    executions = tmp_path / "executions"
    (executions / "rep1").mkdir(parents=True)
    (executions / "rep2").mkdir(parents=True)

    def fake_run(
        work_dir,
        run_id,
        *,
        ligand,
        components=None,
        n_workers,
        analysis_start_step,
        n_bootstraps=None,
        overwrite=True,
        raise_on_error=True,
    ):
        called.append((work_dir, run_id))

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run)

    result = runner.invoke(cli, ["fe", "analyze", str(tmp_path)])

    assert result.exit_code == 0
    assert called == [(tmp_path, "rep1"), (tmp_path, "rep2")]
    assert "2 run(s)" in result.output


def _copy_finished_run(tmp_path: Path) -> Path:
    src = FE_FINISHED_EXECUTION_DIR
    dest = tmp_path / "work" / "executions" / "rep1"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src,
        dest,
        dirs_exist_ok=True,
        symlinks=True,
        ignore_dangling_symlinks=True,
    )
    return tmp_path / "work"


def test_cli_fe_analyze_on_finished_run(
    tmp_path: Path, runner: CliRunner, monkeypatch
) -> None:
    work_dir = _copy_finished_run(tmp_path)

    # failed because one ligand is missing files
    called: list[bool] = []

    def fake_run(*args, raise_on_error=True, **kwargs):
        called.append(raise_on_error)
        if raise_on_error:
            raise RuntimeError("boom")

    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run)
    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)

    result = runner.invoke(
        cli, ["fe", "analyze", str(work_dir), "rep1", "--raise-on-error"]
    )
    assert result.exit_code == 1

    result = runner.invoke(cli, ["fe", "analyze", str(work_dir), "rep1"])
    assert result.exit_code == 0
    assert called == [True, False]


def test_cli_fe_ligand_analyze_invokes_api_abfe(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: dict[str, Any] = {}
    lig_dir = tmp_path / "executions" / "rep1" / "simulations" / "LIG1"
    (lig_dir / "fe").mkdir(parents=True, exist_ok=True)

    def fake_run(
        work_dir,
        run_id,
        *,
        ligand,
        components=None,
        n_workers,
        analysis_start_step,
        n_bootstraps=None,
        overwrite=True,
        raise_on_error=True,
    ):
        called["work_dir"] = work_dir
        called["run_id"] = run_id
        called["ligand"] = ligand
        called["n_workers"] = n_workers
        called["analysis_start_step"] = analysis_start_step
        called["n_bootstraps"] = n_bootstraps
        called["overwrite"] = overwrite
        called["raise_on_error"] = raise_on_error

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run)

    result = runner.invoke(
        cli,
        [
            "fe",
            "ligand-analyze",
            str(lig_dir),
            "--workers",
            "2",
            "--analysis-start-step",
            "500",
            "--n-bootstrap",
            "8",
        ],
    )

    assert result.exit_code == 0
    assert called["work_dir"] == tmp_path
    assert called["run_id"] == "rep1"
    assert called["ligand"] == "LIG1"
    assert called["n_workers"] == 2
    assert called["analysis_start_step"] == 500
    assert called["n_bootstraps"] == 8
    assert called["overwrite"] is False
    assert called["raise_on_error"] is True


def test_cli_fe_ligand_analyze_invokes_api_rbfe_pair(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: dict[str, Any] = {}
    fe_dir = (
        tmp_path
        / "executions"
        / "rep2"
        / "simulations"
        / "transformations"
        / "A~B"
        / "fe"
    )
    fe_dir.mkdir(parents=True, exist_ok=True)

    def fake_run(
        work_dir,
        run_id,
        *,
        ligand,
        components=None,
        n_workers,
        analysis_start_step,
        n_bootstraps=None,
        overwrite=True,
        raise_on_error=True,
    ):
        called["work_dir"] = work_dir
        called["run_id"] = run_id
        called["ligand"] = ligand

    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run)

    result = runner.invoke(cli, ["fe", "ligand-analyze", str(fe_dir)])

    assert result.exit_code == 0
    assert called["work_dir"] == tmp_path
    assert called["run_id"] == "rep2"
    assert called["ligand"] == "A~B"


def test_cli_fe_ligand_analyze_requires_fe_folder(
    tmp_path: Path, runner: CliRunner
) -> None:
    lig_dir = tmp_path / "executions" / "rep1" / "simulations" / "LIG1"
    lig_dir.mkdir(parents=True, exist_ok=True)

    result = runner.invoke(cli, ["fe", "ligand-analyze", str(lig_dir)])
    assert result.exit_code == 1
    assert "Expected FE folder" in result.output


def test_cli_fe_ligand_analyze_runs_in_place_without_execution_layout(
    monkeypatch, tmp_path: Path, runner: CliRunner
) -> None:
    called: dict[str, Any] = {}
    pair_dir = tmp_path / "EJM_31~EJM_46"
    win_dir = pair_dir / "fe" / "x" / "x00"
    win_dir.mkdir(parents=True, exist_ok=True)
    (win_dir / "mdin-template").write_text(
        " &cntrl\n  dt = 0.002,\n  ntwx = 250,\n  temp0 = 310.0,\n /\n"
    )

    def fake_run_in_place(system, params):
        called["root"] = system.root
        called["ligand"] = system.meta.get("ligand")
        called["mode"] = system.meta.get("mode")
        called["n_workers"] = params.get("n_workers")
        called["dt"] = params.get("dt")
        called["ntwx"] = params.get("ntwx")
        called["temperature"] = params.get("temperature")

    def fake_run_analysis(*args, **kwargs):
        raise AssertionError("run_analysis_from_execution should not be used")

    monkeypatch.setattr("batter.cli.fe_cmds._run_in_place_ligand_analysis", fake_run_in_place)
    monkeypatch.setattr("batter.cli.fe_cmds.run_analysis_from_execution", fake_run_analysis)
    monkeypatch.setattr("batter.api.run_analysis_from_execution", fake_run_analysis)

    result = runner.invoke(
        cli,
        ["fe", "ligand-analyze", str(pair_dir), "--workers", "6"],
    )

    assert result.exit_code == 0
    assert called["root"] == pair_dir
    assert called["ligand"] == "EJM_31~EJM_46"
    assert called["mode"] == "RBFE"
    assert called["n_workers"] == 6
    assert called["dt"] == 0.002
    assert called["ntwx"] == 250
    assert called["temperature"] == 310.0


def test_cli_clone_exec(tmp_path: Path, runner: CliRunner, monkeypatch) -> None:
    work_dir = _copy_finished_run(tmp_path)
    src_exec = work_dir / "executions" / "src"
    src_exec.mkdir(parents=True)

    called = {}

    def fake_clone_execution(**kwargs):
        called.update(kwargs)
        return work_dir / "executions" / "src-clone"

    monkeypatch.setattr("batter.cli.exec_cmds.clone_execution", fake_clone_execution)

    result = runner.invoke(
        cli,
        [
            "clone-exec",
            str(work_dir),
            "src",
            "--only-equil",
            "--mode",
            "symlink",
            "--force",
        ],
    )
    assert result.exit_code == 0
    assert called["src_run_id"] == "src"
    assert called["only_equil"] is True
    assert called["mode"] == "symlink"
    assert called["overwrite"] is True
