from __future__ import annotations

from pathlib import Path
import json
import shutil
import os
import subprocess
import sys
from typing import Iterable, List, Tuple

import pytest

from batter.config.run import RunConfig
from batter.config import load_run_config
from batter.config.simulation import SimulationConfig
from batter.orchestrate import run as run_mod
from batter.orchestrate.run import run_from_yaml
from batter.pipeline.step import ExecResult


DATA_DIR = Path(__file__).parent / "data"
YAML_FILES: List[Path] = sorted(DATA_DIR.glob("*.yaml"))


def _iter_yaml_files() -> Iterable[Path]:
    """
    Yield all YAML files to be tested.

    Returns
    -------
    Iterable[pathlib.Path]
        Paths to all YAML files under ``tests/data``.
    """
    return YAML_FILES


@pytest.mark.parametrize("yaml_path", _iter_yaml_files(), ids=lambda p: p.name)
def test_yaml_parse_and_validate(yaml_path: Path) -> None:
    """
    Parse every YAML config and validate it by constructing a SimulationConfig.

    This test exercises the configuration parsing layer end-to-end without
    actually launching simulations.

    Parameters
    ----------
    yaml_path : pathlib.Path
        Path to a YAML configuration file.

    Raises
    ------
    AssertionError
        If required sections are missing, or validators raise.
    """
    assert yaml_path.exists(), f"Config file not found: {yaml_path}"

    cfg: RunConfig = load_run_config(str(yaml_path))
    assert hasattr(cfg, "create"), "RunConfig missing 'create' section"
    assert hasattr(cfg, "fe_sim") or hasattr(
        cfg, "fe"
    ), "RunConfig missing 'fe_sim'/'fe' section"

    fe_section = getattr(cfg, "fe_sim", None) or getattr(cfg, "fe", None)

    # Build the merged model; this runs field + model validators (including _finalize).
    sim_cfg: SimulationConfig = SimulationConfig.from_sections(
        create=cfg.create,
        fe=fe_section,
        protocol=cfg.protocol,
    )

    # A few light sanity checks that derived fields were computed.
    assert isinstance(sim_cfg.component_lambdas, dict)
    assert isinstance(sim_cfg.components, list)
    assert sim_cfg.dec_int in {"mbar", "ti"}

@pytest.mark.parametrize("yaml_path", _iter_yaml_files(), ids=lambda p: p.name)
def test_yaml_has_minimal_keys(yaml_path: Path) -> None:
    """
    Ensure each YAML file is non-empty and parsable to a RunConfig.

    Parameters
    ----------
    yaml_path : pathlib.Path
        Path to a YAML configuration file.
    """
    txt = yaml_path.read_text(encoding="utf-8").strip()
    assert txt, f"YAML is empty: {yaml_path}"

    # Basic round-trip via loader
    cfg: RunConfig = load_run_config(str(yaml_path))
    assert getattr(cfg, "create", None) is not None
    assert (
        getattr(cfg, "fe_sim", None) is not None or getattr(cfg, "fe", None) is not None
    )


@pytest.mark.heavy
@pytest.mark.parametrize("yaml_path", _iter_yaml_files(), ids=lambda p: p.name)
def test_cli_batter_run_dry(
    yaml_path: Path, tmp_path: Path,
) -> None:
    """
    Optional: smoke-test the CLI with a dry run for each YAML.

    This test is **skipped by default** to avoid heavy work. Enable it by setting:
        BATTER_TEST_RUN_CLI=1

    It looks for a ``--dry-run`` (or ``--check``) flag in ``batter run --help`` and uses it if present.

    Parameters
    ----------
    yaml_path : pathlib.Path
        Path to a YAML configuration.
    tmp_path : pathlib.Path
        Temporary directory for CLI outputs, if needed.

    Notes
    -----
    - If ``batter`` is not on PATH, the test is skipped.
    - If no dry-run-like flag is detected, the test is skipped to avoid running full simulations.
    """
    # heavy marker handles skipping unless BATTER_TEST_RUN_CLI=1

    # Ensure 'batter' is invokable
    try:
        help_out = subprocess.run(
            ["batter", "run", "--help"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("'batter' CLI not found or not runnable in this environment.")

    # Detect a safe flag to avoid heavy execution
    has_dry = "--dry-run" in help_out
    has_check = "--check" in help_out
    if not (has_dry or has_check):
        pytest.skip("No --dry-run/--check flag; skipping heavy CLI invocation.")

    # Prefer --dry-run; fall back to --check
    safe_flag = "--dry-run" if has_dry else "--check"

    # Optional: direct output somewhere harmless
    out_dir = tmp_path / "cli_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Run the CLI.
    # Many CLIs accept the YAML as the positional argument after 'run'; adjust if needed.
    cmd: List[str] = [
        "batter",
        "run",
        safe_flag,
        str(yaml_path),
        "--output-folder",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)

    # Helpful debugging on failure
    if proc.returncode != 0:
        sys.stderr.write(f"\n--- STDERR ({yaml_path.name}) ---\n{proc.stderr}\n")
        sys.stderr.write(f"\n--- STDOUT ({yaml_path.name}) ---\n{proc.stdout}\n")

    assert proc.returncode == 0, f"CLI failed for {yaml_path.name} (see logs above)"


@pytest.mark.heavy
def test_runs_prepare_fe(tmp_path: Path) -> None:
    """
    Test that a dry run can reuse a pre-equilibrated folder through FE setup.

    This test is **skipped by default** to avoid heavy work. Enable it by setting:
        BATTER_TEST_RUN_CLI=1
    """
    # heavy marker handles skipping unless BATTER_TEST_RUN_CLI=1

    src = DATA_DIR / "equil_finished"
    work_dir = tmp_path / "equil_finished"
    shutil.copytree(src, work_dir)

    calls: list[str] = []

    yaml_path = DATA_DIR / "mabfe.yaml"
    run_from_yaml(
        yaml_path,
        on_failure="raise",
        run_overrides={"output_folder": work_dir, "run_id": "rep1", "dry_run": True},
    )

    # both ligands should have FE prep markers emitted
    for lig in ("CAU", "G1I"):
        lig_dir = (
            work_dir / "executions" / "rep1" / "simulations" / lig / "fe"
        )
        assert (lig_dir / "prepare_fe.ok").exists()
        assert (lig_dir / "prepare_fe_windows.ok").exists()


def test_run_from_yaml_passes_max_active_jobs(monkeypatch, tmp_path: Path) -> None:
    """Ensure run.max_active_jobs is handed to the SlurmJobManager constructor."""

    run_dir = tmp_path / "out" / "executions" / "rep1"
    run_dir.mkdir(parents=True)
    lig_path = tmp_path / "lig.sdf"
    lig_path.write_text("dummy")

    run_yaml = tmp_path / "run.yaml"
    run_yaml.write_text(
        f"""
protocol: abfe
backend: local
run:
  output_folder: "{tmp_path / 'out'}"
  run_id: auto
  max_active_jobs: 7
create:
  system_name: example
  ligand_paths:
    LIG: "{lig_path}"
fe_sim:
  lambdas: [0.0, 1.0]
  eq_steps: 1000
  n_steps: {{z: 50000}}
"""
    )

    # Stub out components that would otherwise perform heavy work
    class DummyBuilder:
        def build(self, sys_exec, create_args):
            sys_exec.root.mkdir(parents=True, exist_ok=True)
            return sys_exec

    class Sentinel(Exception):
        pass

    seen: dict[str, int | None] = {}

    def fake_mgr(*args, **kwargs):
        seen["max_active_jobs"] = kwargs.get("max_active_jobs")
        raise Sentinel

    monkeypatch.setattr(run_mod, "SlurmJobManager", fake_mgr)
    monkeypatch.setattr(run_mod, "register_local_handlers", lambda backend: None)
    monkeypatch.setattr(run_mod, "_select_system_builder", lambda *a, **k: DummyBuilder())
    monkeypatch.setattr(
        run_mod,
        "select_run_id",
        lambda *a, **k: ("rep1", run_dir),
    )
    monkeypatch.setattr(
        run_mod,
        "_compute_run_signature",
        lambda *a, **k: ("sig", {"payload": True}),
    )
    monkeypatch.setattr(run_mod, "_stored_signature", lambda rd: (None, rd / "sig"))
    monkeypatch.setattr(run_mod, "_stored_payload", lambda rd: None)
    monkeypatch.setattr(run_mod, "_resolve_signature_conflict", lambda *a, **k: True)
    monkeypatch.setattr(run_mod, "discover_staged_ligands", lambda run_dir: {})
    monkeypatch.setattr(
        run_mod,
        "resolve_ligand_map",
        lambda rc, yaml_dir: ({"LIG": lig_path}, {"LIG": "LIG"}),
    )
    monkeypatch.setattr(run_mod, "_store_ligand_names", lambda *a, **k: None)
    monkeypatch.setattr(
        run_mod, "_materialize_extra_conf_restraints", lambda *a, **k: None
    )
    monkeypatch.setattr(
        run_mod, "_preflight_required_python_packages", lambda: None
    )

    with pytest.raises(Sentinel):
        run_from_yaml(run_yaml)

    assert seen["max_active_jobs"] == 7


def test_run_from_yaml_notifies_on_failure(monkeypatch, tmp_path: Path) -> None:
    run_dir = tmp_path / "out" / "executions" / "rep1"
    path = tmp_path / "run.yaml"
    path.write_text("protocol: abfe\n")

    rc = type(
        "DummyRC",
        (),
        {
            "run": type(
                "DummyRun",
                (),
                {
                    "output_folder": tmp_path / "out",
                    "email_on_completion": "dest@example.com",
                    "email_sender": "sender@example.com",
                },
            )(),
            "create": type("DummyCreate", (), {"system_name": "sys"})(),
            "protocol": "abfe",
        },
    )()

    seen: dict[str, object] = {}

    def fake_impl(path_arg, rc_arg, on_failure=None, run_overrides=None, run_state=None):
        assert path_arg == path
        assert rc_arg is rc
        run_state["run_id"] = "rep1"
        run_state["run_dir"] = run_dir
        raise RuntimeError("boom")

    def fake_notify(rc_arg, run_id, run_dir_arg, error):
        seen["rc"] = rc_arg
        seen["run_id"] = run_id
        seen["run_dir"] = run_dir_arg
        seen["error"] = error

    monkeypatch.setattr(run_mod.RunConfig, "load", lambda _: rc)
    monkeypatch.setattr(run_mod, "_run_from_yaml_impl", fake_impl)
    monkeypatch.setattr(run_mod, "_notify_run_failure", fake_notify)

    with pytest.raises(RuntimeError, match="boom"):
        run_from_yaml(path)

    assert seen["rc"] is rc
    assert seen["run_id"] == "rep1"
    assert seen["run_dir"] == run_dir
    assert str(seen["error"]) == "boom"


@pytest.mark.heavy
def test_cli_rbfe_lomap_dry_run(tmp_path: Path) -> None:
    """
    End-to-end RBFE dry-run smoke test for the LoMap atom mapper configuration.

    This test is skipped by default. Enable with:
        BATTER_TEST_RUN_CLI=1
    """
    run_yaml = DATA_DIR / "rbfe_lomap.yaml"
    out_dir = tmp_path / "rbfe_lomap_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        [
            "batter",
            "run",
            "--dry-run",
            str(run_yaml),
            "--output-folder",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
    )

    if proc.returncode != 0:
        sys.stderr.write(f"\n--- STDERR (rbfe_lomap.yaml) ---\n{proc.stderr}\n")
        sys.stderr.write(f"\n--- STDOUT (rbfe_lomap.yaml) ---\n{proc.stdout}\n")

    assert proc.returncode == 0


@pytest.mark.parametrize(
    "recorded_mode, requested_mode, expected",
    [
        ("historical", None, "legacy_all_atoms"),
        ("historical", "legacy_all_atoms", "legacy_all_atoms"),
        ("historical", "none", "conflict"),
        ("none", "legacy_all_atoms", "conflict"),
        (None, None, "none"),
    ],
)
def test_dd_solvent_resume_uses_recorded_hamiltonian(
    tmp_path, monkeypatch, recorded_mode, requested_mode, expected
):
    import yaml
    from batter.orchestrate import run_support

    root = tmp_path / "out"
    ligand = tmp_path / "LIG.sdf"
    ligand.touch()
    run_dir = root / "executions" / "rep1"
    config_dir = run_dir / "artifacts" / "config"
    config_dir.mkdir(parents=True)
    settings = {
        "protocol": "dd",
        "run": {"output_folder": str(root), "run_id": "rep1", "allow_run_id_mismatch": True},
        "create": {"system_name": "SYS", "ligand_paths": {"LIG": str(ligand)}},
        "fe_sim": {"lambdas": [0.0, 1.0], "n_steps": dict.fromkeys("evfw", 100)},
    }
    infile = tmp_path / "run.yaml"
    infile.write_text(yaml.safe_dump(settings))
    if recorded_mode:
        resolved = {"fe_type": "dd"}
        if recorded_mode != "historical":
            resolved["dd_solvent_restraint"] = recorded_mode
        (config_dir / "sim.resolved.yaml").write_text(yaml.safe_dump(resolved))
        signature, payload = run_support.compute_run_signature(infile, None)
        (config_dir / "run_config.hash").write_text(signature)
        (config_dir / "run_config.normalized.json").write_text(json.dumps(payload))
    if requested_mode is not None:
        settings["fe_sim"]["dd_solvent_restraint"] = requested_mode
        infile.write_text(yaml.safe_dump(settings))
    original = {p: p.read_bytes() for p in config_dir.iterdir()}

    class StubBuilder:
        def build(self, system, _):
            return system

        def make_child_for_ligand(self, system, ligand_name, path):
            return None

    monkeypatch.setattr(run_mod, "_preflight_required_python_packages", lambda: None)
    monkeypatch.setattr(run_mod, "register_local_handlers", lambda _: None)
    monkeypatch.setattr(run_mod, "_select_system_builder", lambda *_: StubBuilder())

    class ConfigChecked(Exception):
        pass

    def check_pipeline(template, sim):
        assert sim.dd_solvent_restraint == expected
        raise ConfigChecked

    monkeypatch.setattr(run_mod, "select_pipeline", lambda *a, **kw: run_mod.Pipeline([]))
    monkeypatch.setattr(run_mod, "_build_per_ligand_pipeline", check_pipeline)
    if expected == "conflict":
        with pytest.raises(ValueError, match="fresh run ID"):
            run_from_yaml(infile)
        assert original == {p: p.read_bytes() for p in config_dir.iterdir()}
    else:
        with pytest.raises(ConfigChecked):
            run_from_yaml(infile)
        saved = json.loads((config_dir / "run_config.normalized.json").read_text())
        assert saved["config"]["fe_sim"]["dd_solvent_restraint"] == expected
        assert yaml.safe_load((config_dir / "sim.resolved.yaml").read_text())["dd_solvent_restraint"] == expected


@pytest.mark.parametrize("converted", [True, False])
def test_dd_resume_identifies_executed_controls_without_saved_config(tmp_path, converted):
    from batter.orchestrate.run_support import stored_dd_solvent_mode

    window = tmp_path / "simulations" / "A" / "fe" / "f" / "f00"
    window.mkdir(parents=True)
    (window / "vac.pdb").write_text(
        "HETATM    1  Pb  DUM A   1       0.000   0.000   0.000  1.00  0.00          PB\n"
        "HETATM    2  C1  LIG A   2       1.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  C1  LIG A   3       1.000   0.000   0.000  1.00  0.00           C\n"
    )
    mask = "" if converted else "restraintmask=':LIG',"
    groups = "Converted from restraintmask\n50\nATOM 2 3\nEND\nEND\n" if converted else ""
    out = window / "md-00.out"
    out.write_text(
        "&cntrl\n ntr=1, timask1=':2', timask2=':3',\n"
        f" restraint_wt=5.0D+01, {mask}\n/\n{groups}"
        "3.  ATOMIC COORDINATES AND VELOCITIES\n"
    )
    assert stored_dd_solvent_mode(tmp_path, None) == "legacy_all_atoms"
    (window / "mdin-template").write_text("&cntrl\n ntr=0,\n/\n")
    with pytest.raises(ValueError, match="Conflicting"):
        stored_dd_solvent_mode(tmp_path, None)
    (window / "mdin-template").unlink()
    out.write_text(out.read_text().replace("ATOM 2 3", "ATOM 1 3").replace(":LIG", "@CA"))
    with pytest.raises(ValueError, match="Non-legacy"):
        stored_dd_solvent_mode(tmp_path, None)


def test_cold_dd_resume_rejects_unresolved_or_custom_production(tmp_path):
    from batter.orchestrate.run_support import stored_dd_solvent_mode

    window = tmp_path / "simulations" / "A" / "fe" / "w" / "w01"
    window.mkdir(parents=True)
    out = window / "mdin-00.out"
    out.write_text("&cntrl\n irest=0, ntr=1, restraint_wt=5, restraintmask='@CA'\n/\n")
    with pytest.raises(ValueError, match="weight"):
        stored_dd_solvent_mode(tmp_path, None)
    out.write_text("&cntrl\n ntr=1,\n/\n")
    with pytest.raises(ValueError, match="Cannot verify"):
        stored_dd_solvent_mode(tmp_path, None)
    out.unlink()
    (window / "md-00.rst7").touch()
    with pytest.raises(ValueError, match="Missing"):
        stored_dd_solvent_mode(tmp_path, None)


def test_concurrent_dd_modes_cannot_share_execution(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from batter.orchestrate.run_support import pin_dd_solvent_mode, stored_dd_solvent_mode

    def reserve(mode):
        try:
            pin_dd_solvent_mode(tmp_path, mode)
        except ValueError:
            return None
        return mode

    with ThreadPoolExecutor(max_workers=2) as pool:
        modes = list(pool.map(reserve, ["none", "legacy_all_atoms"]))
    assert [mode for mode in modes if mode] == [stored_dd_solvent_mode(tmp_path, None)]


def test_dd_builder_refuses_to_replace_started_window(tmp_path):
    from types import SimpleNamespace
    from batter._internal.builders.fe_alchemical import AlchemicalFEBuilder

    comp_dir = tmp_path / "fe" / "f"
    window = comp_dir / "f00"
    window.mkdir(parents=True)
    old = window / "md-00.out"
    old.write_text("&cntrl\n ntr=0\n/\n")
    builder = AlchemicalFEBuilder(
        ligand="LIG", residue_name="LIG", param_dir_dict={},
        sim_config=SimpleNamespace(dd_solvent_restraint="legacy_all_atoms"),
        component="f", component_windows=[0.0, 1.0], working_dir=comp_dir,
        system_root=tmp_path, win=0,
    )
    with pytest.raises(ValueError, match="fresh run ID"):
        builder.build()
    assert old.read_text() == "&cntrl\n ntr=0\n/\n"


def test_native_preparation_identity_includes_pose_and_receptor_bytes(tmp_path):
    from batter.config.run import RunConfig
    from batter.orchestrate.run_support import compatible_preparation, resolve_preparation

    receptor = tmp_path / "protein.pdb"
    pose = tmp_path / "ligand.sdf"
    receptor.write_text("first receptor")
    pose.write_text("first pose")
    rc = RunConfig.model_validate({
        "protocol": "md", "backend": "local",
        "run": {"output_folder": str(tmp_path / "output")},
        "create": {"protein_input": receptor, "ligand_paths": {"LIG": str(pose)},
                   "membrane_build": {"lipids": {"POPC": 1}}},
        "fe_sim": {"eq_steps": 1000},
    })
    directory = tmp_path / "execution"
    sim = rc.resolved_sim_config()
    original = resolve_preparation(rc, sim, tmp_path, directory, {}).identity
    assert compatible_preparation(directory, original, reserve=True)
    assert compatible_preparation(directory, original)
    for source in (pose, receptor):
        previous = source.read_bytes()
        source.write_text("changed coordinates")
        assert not compatible_preparation(directory, resolve_preparation(rc, sim, tmp_path, directory, {}).identity)
        source.write_bytes(previous)
    assert not compatible_preparation(directory, {})


def test_existing_pre_native_runs_keep_their_equilibration_profile(tmp_path):
    from batter.orchestrate.run_support import compatible_preparation

    recorded = tmp_path / "artifacts/config/run_config.hash"
    recorded.parent.mkdir(parents=True)
    recorded.write_text("historical execution")
    assert compatible_preparation(tmp_path, {})
    assert not compatible_preparation(tmp_path, {"equilibration_profile": "az_mdrun"})


@pytest.mark.parametrize("with_mapping", [False, True])
def test_native_run_resumes_from_verified_raw_inputs(tmp_path, monkeypatch, with_mapping):
    import yaml

    root = tmp_path / "run"
    recipe = tmp_path / "recipe"
    source = recipe / "originals"
    source.mkdir(parents=True)
    files = {
        "protein_input": ("receptor.pdb", "deposited coordinates"),
        "system_input": ("bath.prmtop", "raw topology"),
        "system_coordinate": ("frame.rst7", "raw coordinates"),
    }
    settings = {}
    for key, (name, content) in files.items():
        (source / name).write_text(content)
        settings[key] = "originals/" + name
    (source / "pose.sdf").write_text("original pose")
    (source / "restrain.json").write_text("[]")
    settings["extra_conformation_restraints"] = "originals/restrain.json"
    if with_mapping:
        (source / "poses.json").write_text('{"the pose":"pose.sdf"}')
        settings["ligand_input"] = "originals/poses.json"
    else:
        settings["ligand_paths"] = {"THE_POSE": "originals/pose.sdf"}
    config = {
        "protocol": "md",
        "run": {"run_id": "rep1", "output_folder": str(root), "allow_run_id_mismatch": True},
        "create": settings.copy() if with_mapping else {"receptor_prep": {}, **settings},
        "fe_sim": {"eq_steps": 1000},
    }
    if with_mapping:
        config["fe_sim"]["equilibration_profile"] = "az_mdrun"
    recipe_file = recipe / "run.yaml"
    recipe_file.write_text(yaml.safe_dump(config))
    execution = root / "executions/rep1"

    class InputsVerified(Exception):
        pass

    def pipeline(*args, sys_params, **kwargs):
        for key, (_, content) in files.items():
            assert Path(sys_params[key]).read_text() == content
        assert Path(sys_params["extra_conformation_restraints"]).read_text() == "[]"
        pose, = sys_params["ligand_paths"].values()
        assert Path(pose).read_text() == "original pose"
        raise InputsVerified

    monkeypatch.setattr(run_mod, "select_pipeline", pipeline)
    monkeypatch.setattr(run_mod, "_preflight_required_python_packages", lambda: None)
    monkeypatch.setattr(run_mod, "register_local_handlers", lambda _: None)
    with pytest.raises(InputsVerified):
        run_from_yaml(recipe_file)

    receipt = execution / "artifacts/config/preparation-identity.json"
    saved = receipt.read_bytes()
    assert (execution / "artifacts/config/run_meta.json").is_file()
    assert "ligand/THE_POSE" in json.loads(saved)["input_sha256"]

    # Move the execution together with its recipe, leaving the original inputs behind.
    moved_recipe = tmp_path / "another" / "recipe"
    moved_recipe.mkdir(parents=True)
    moved_yaml = moved_recipe / "run.yaml"
    config["run"]["output_folder"] = str(tmp_path / "another/run")
    moved_yaml.write_text(yaml.safe_dump(config))
    root.rename(config["run"]["output_folder"])
    execution = Path(config["run"]["output_folder"]) / "executions/rep1"
    with pytest.raises(InputsVerified):
        run_from_yaml(moved_yaml)

    moved_originals = moved_recipe / "originals"
    moved_originals.mkdir()
    (moved_originals / "pose.sdf").write_text("different pose")
    with pytest.raises(ValueError, match="Preparation inputs or equilibration profile changed"):
        run_from_yaml(moved_yaml)
    (moved_originals / "pose.sdf").unlink()

    # Changed missing paths cannot become aliases for yesterday's inputs through allow-mismatch.
    config["create"]["protein_input"] = "originals/new-receptor.pdb"
    moved_yaml.write_text(yaml.safe_dump(config))
    with pytest.raises(FileNotFoundError, match="Missing original preparation input protein_input"):
        run_from_yaml(moved_yaml)
    config["create"]["protein_input"] = settings["protein_input"]
    moved_yaml.write_text(yaml.safe_dump(config))

    config["create"]["receptor_prep"] = {"gaps": "split"}
    moved_yaml.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Preparation inputs or equilibration profile changed"):
        run_from_yaml(moved_yaml)
    if with_mapping:
        del config["create"]["receptor_prep"]
        (moved_originals / "poses.json").write_text('{"the pose":"replacement.sdf"}')
        moved_yaml.write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match="Preparation inputs or equilibration profile changed"):
            run_from_yaml(moved_yaml)
        (moved_originals / "poses.json").unlink()
    else:
        config["create"]["receptor_prep"] = {}
    moved_yaml.write_text(yaml.safe_dump(config))

    raw = execution / "inputs/protein.pdb"
    raw.write_text("aligned or repaired coordinates")
    with pytest.raises(FileNotFoundError, match="No byte-identical staged copy of protein_input"):
        run_from_yaml(moved_yaml)
    assert (execution / "artifacts/config/preparation-identity.json").read_bytes() == saved

    config["run"]["run_id"] = "fresh"
    moved_yaml.write_text(yaml.safe_dump(config))
    with pytest.raises(FileNotFoundError, match="Missing original preparation input"):
        run_from_yaml(moved_yaml)


def test_legacy_run_still_validates_missing_restraint_file(tmp_path):
    import yaml

    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({
        "protocol": "md", "run": {"output_folder": "out"},
        "create": {"ligand_paths": {"lig": "pose.pdb"},
                   "extra_conformation_restraints": "absent.json"},
        "fe_sim": {"eq_steps": 1000},
    }))
    with pytest.raises(ValueError, match="extra_conformation_restraints file does not exist"):
        RunConfig.load(path)


@pytest.mark.parametrize("builder_name", ["MABFEBuilder", "MASFEBuilder"])
def test_overwriting_root_staging_preserves_physical_run_pins(tmp_path, builder_name):
    from types import SimpleNamespace
    from batter.systems.core import SimSystem
    from batter.systems.mabfe import MABFEBuilder
    from batter.systems.masfe import MASFEBuilder

    pins = tmp_path / "artifacts/config"
    pins.mkdir(parents=True)
    for name in ("dd_solvent_restraint", "preparation-identity.json", "run_meta.json"):
        (pins / name).write_text("reserved before builder.build")
    (pins / "rbfe_network.json").write_text("old network")
    (tmp_path / "artifacts/old-generated.prmtop").write_text("old topology")
    args = SimpleNamespace(system_name="SYS", protein_input=None, system_input=None,
                           system_coordinate=None, ligand_paths={}, lipid_mol=[],
                           anchor_atoms=[], overwrite=True)
    builder = {"MABFEBuilder": MABFEBuilder, "MASFEBuilder": MASFEBuilder}[builder_name]()
    builder.build(SimSystem(name="SYS", root=tmp_path), args)
    assert {p.name for p in pins.iterdir()} == {
        "dd_solvent_restraint", "preparation-identity.json", "run_meta.json"
    }
    assert not (tmp_path / "artifacts/old-generated.prmtop").exists()


def test_sdr_ion_guard_resume_recovers_existing_settings(tmp_path):
    from batter.orchestrate.run_support import stored_ion_guard

    assert stored_ion_guard(tmp_path) is None
    window = tmp_path / "simulations/G1I/fe/z/z00"
    window.mkdir(parents=True)
    (window / "disang.rest").write_text("&rst iat=1,2 / #Ion_Guard\n")
    assert stored_ion_guard(tmp_path) == "yes"
    window2 = window.parent / "z01"
    window2.mkdir()
    (window2 / "disang.rest").write_text("&rst iat=3,4 / #Lig_TR\n")
    with pytest.raises(ValueError, match="discordant"):
        stored_ion_guard(tmp_path)
    config = tmp_path / "artifacts/config/sim.resolved.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("ion_guard: false\n")
    assert stored_ion_guard(tmp_path) == "no"


@pytest.mark.parametrize("window_path", ["simulations/G1I/fe/z/z00", "simulations/transformations/A~B/fe/x/x01"])
def test_sdr_receptor_com_resume_checks_saved_and_prepared_forces(tmp_path, window_path):
    from batter.orchestrate.run_support import stored_receptor_com_force

    window = tmp_path / window_path
    window.mkdir(parents=True)
    (window / "mdin-template").write_text("production\n&cntrl\n nmropt=0, infe=0,\n/\n")
    assert stored_receptor_com_force(tmp_path) == 0.0
    path = tmp_path / "artifacts/config/sim.resolved.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("rec_com_force: 10.0\n")
    with pytest.raises(ValueError, match="forces disagree"):
        stored_receptor_com_force(tmp_path)
    path.write_text("rec_com_force: 10.0\nproduction_rec_com_force: 0.0\n")
    assert stored_receptor_com_force(tmp_path) == 0.0
