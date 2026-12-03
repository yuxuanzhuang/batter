from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _write_file(path: Path, text: str, executable: bool = False) -> None:
    if path.suffix == ".rst7" and text == "rst\n":
        text = "Stub Amber restart\n    1  0.00000000\n  0.0  0.0  0.0\n"
    path.write_text(text)
    if executable:
        path.chmod(0o755)


def _make_pmemd_stub(path: Path) -> None:
    _write_file(
        path,
        """#!/usr/bin/env bash
if [[ -n "${COMMAND_LOG:-}" ]]; then
  printf '%q ' "$0" "$@" >> "$COMMAND_LOG"
  echo >> "$COMMAND_LOG"
fi
out=""
rst=""
nc=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) shift; out="$1";;
    -r) shift; rst="$1";;
    -x) shift; nc="$1";;
  esac
  shift
done
if [[ -n "${CALL_LOG:-}" && -n "$out" ]]; then
  echo "$out" >> "$CALL_LOG"
fi
if [[ -n "${NUMERIC_FAIL_OUT_ONCE:-}" && "$out" == "$NUMERIC_FAIL_OUT_ONCE" ]]; then
  marker="${NUMERIC_FAIL_MARKER:-numeric_failed_once}"
  if [[ ! -f "$marker" ]]; then
    touch "$marker"
    if [[ -n "$out" ]]; then
      cat > "$out" <<'EOF'
                    FINAL RESULTS

   NSTEP       ENERGY          RMS            GMAX         NAME    NUMBER
    2000       1.4327E+09     4.2550E+04     8.3890E+06     C        4656
 1-4 VDW = *************  1-4 EEL =    -1696.6286
 EAMBER  = *************
|  Total wall time:           1    seconds     0.00 hours
EOF
    fi
    [[ -n "$rst" ]] && printf "Stub Amber restart\n    1  0.00000000\n  0.0  0.0  0.0\n" > "$rst"
    [[ -n "$nc" ]] && printf "nc\n" > "$nc"
    exit 0
  fi
fi
if [[ -n "${SHAKE_FAIL_OUT_ONCE:-}" && "$out" == "$SHAKE_FAIL_OUT_ONCE" ]]; then
  marker="${SHAKE_FAIL_MARKER:-shake_failed_once}"
  if [[ ! -f "$marker" ]]; then
    touch "$marker"
    if [[ -n "$out" ]]; then
      cat > "$out" <<'EOF'
     Coordinate resetting cannot be accomplished,
     deviation is too large
  *** Especially for minimization, try ntc=1 (no shake)
EOF
    fi
    printf "Coordinate resetting cannot be accomplished\\n"
    exit "${SHAKE_FAIL_EXIT_STATUS:-1}"
  fi
fi
if [[ -n "${FAIL_OUT:-}" && "$out" == "$FAIL_OUT" ]]; then
  printf "segmentation fault\\n"
  fail_status=${FAIL_EXIT_STATUS:-0}
else
  fail_status=0
fi
if [[ -n "$out" ]]; then
  if [[ "$out" == mini* ]]; then
    if [[ -n "${NORMAL_SHAKE_BANNER_OUT:-}" && "$out" == "$NORMAL_SHAKE_BANNER_OUT" ]]; then
      cat > "$out" <<'EOF'
SHAKE:
     ntc     =       2, jfastw  =       0

                    FINAL RESULTS

 EAMBER = -2000.0000
|     Shake             2.80   34.07
|  Total wall time:           1    seconds     0.00 hours
EOF
    else
      printf " EAMBER = -2000.0000\\n" > "$out"
    fi
  else
    printf "ok\\n" > "$out"
  fi
fi
[[ -n "$rst" ]] && printf "Stub Amber restart\\n    1  0.00000000\\n  0.0  0.0  0.0\\n" > "$rst"
[[ -n "$nc" ]] && printf "nc\\n" > "$nc"
exit "$fail_status"
""",
        executable=True,
    )


def _make_cpptraj_stub(path: Path) -> None:
    _write_file(
        path,
        """#!/usr/bin/env bash
targets=()
while IFS= read -r line; do
  if [[ "$line" == trajout* ]]; then
    set -- $line
    if [[ " $* " == *" multi "* ]]; then
      targets+=("$2.1" "$2.2")
    else
      targets+=("$2")
    fi
  fi
done
for target in "${targets[@]}"; do
  printf "pdb\\n" > "$target"
done
""",
        executable=True,
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _common_env(work: Path) -> dict[str, str]:
    env = os.environ.copy()
    pmemd_stub = work / "pmemd-stub.sh"
    cpptraj_stub = work / "cpptraj"
    _make_pmemd_stub(pmemd_stub)
    _make_cpptraj_stub(cpptraj_stub)

    env["PMEMD_EXEC"] = str(pmemd_stub)
    env["PMEMD_DPFP_EXEC"] = str(pmemd_stub)
    env["PMEMD_CPU_EXEC"] = str(pmemd_stub)
    env["PMEMD_CPU_MPI_EXEC"] = str(pmemd_stub)
    env["CPPTRAJ_EXEC"] = str(cpptraj_stub)
    env["CALL_LOG"] = str(work / "call.log")
    env["COMMAND_LOG"] = str(work / "command.log")
    env["PATH"] = f"{work}:{env.get('PATH', '')}"
    env["SLURM_JOB_CPUS_PER_NODE"] = "1"
    return env


def _read_calls(work: Path) -> list[str]:
    call_log = work / "call.log"
    if not call_log.exists():
        return []
    return [line.strip() for line in call_log.read_text().splitlines() if line.strip()]


def _read_commands(work: Path) -> list[str]:
    command_log = work / "command.log"
    if not command_log.exists():
        return []
    return [line.strip() for line in command_log.read_text().splitlines() if line.strip()]


def _setup_run_local_only_eq(work: Path) -> tuple[dict[str, str], list[str]]:
    repo_root = _repo_root()
    script = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "run-local.bash"
    check_run = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "check_run.bash"

    script_text = script.read_text().replace("NWINDOWS", "1").replace("COMPONENT", "z")
    _write_file(work / "run-local.bash", script_text)
    _write_file(work / "check_run.bash", check_run.read_text())

    for name in [
        "full.hmr.prmtop",
        "full_merged.prmtop",
        "full.inpcrd",
        "mini.in",
        "eqnpt0.in",
        "eqnpt.in",
        "eqnpt_eq.in",
    ]:
        _write_file(work / name, "x\n")

    env = _common_env(work)
    env["ONLY_EQ"] = "1"
    cmd = ["bash", "-lc", f"PATH={work}:$PATH; source run-local.bash"]
    return env, cmd


def _setup_run_local_fep_only_eq(work: Path) -> tuple[dict[str, str], list[str]]:
    repo_root = _repo_root()
    script = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "run-local.bash"
    check_run = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "check_run.bash"

    work.mkdir()
    script_text = (
        script.read_text()
        .replace("NWINDOWS", "2")
        .replace("COMPONENT", "z")
        .replace("LAMBDA_EQ_LIST", "0.0 1.0")
        .replace("LAMBDA_SET_LIST", "0.0 1.0")
    )
    _write_file(work / "run-local.bash", script_text)
    _write_file(work / "check_run.bash", check_run.read_text())

    for name in [
        "full.hmr.prmtop",
        "full_merged.prmtop",
        "full.inpcrd",
        "eqnpt0.in",
        "eqnpt.in",
        "eqnpt_eq.in",
        "eq.in",
    ]:
        _write_file(work / name, "x\n")
    _write_file(
        work / "mini.in",
        "&cntrl\n"
        "  ntf = 1,\n"
        "  ntc = 2,\n"
        "/\n",
    )
    for name in [
        "mini.rst7",
        "mini2.rst7",
        "eqnpt_pre.rst7",
        "eqnpt00.rst7",
        "eqnpt01.rst7",
        "eqnpt02.rst7",
        "eqnpt03.rst7",
        "eqnpt04.rst7",
        "eqnpt_eq.rst7",
    ]:
        _write_file(work / name, "rst\n")
    for index in range(2):
        window = work.parent / f"z{index:02d}"
        window.mkdir()
        _write_file(window / "eq.rst7", "rst\n")

    env = _common_env(work)
    env["ONLY_EQ"] = "1"
    cmd = ["bash", "-lc", f"PATH={work}:$PATH; source run-local.bash"]
    return env, cmd


def _setup_run_local_rbfe_only_eq(work: Path) -> tuple[dict[str, str], list[str]]:
    repo_root = _repo_root()
    script = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "run-local-rbfe.bash"
    check_run = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "check_run.bash"

    script_text = (
        script.read_text()
        .replace("LAMBDA_EQ_LIST", "0.0000")
        .replace("LAMBDA_SET_LIST", "0.0000")
        .replace("NWINDOWS", "0")
        .replace("COMPONENT", "x")
    )
    _write_file(work / "run-local.bash", script_text)
    _write_file(work / "check_run.bash", check_run.read_text())

    for name in [
        "full.hmr.prmtop",
        "full_merged.prmtop",
        "full.prmtop",
        "full.inpcrd",
        "mini.in",
        "eq.in",
    ]:
        _write_file(work / name, "x\n")

    env = _common_env(work)
    env["ONLY_EQ"] = "1"
    cmd = ["bash", "run-local.bash"]
    return env, cmd


def _setup_run_equil_only_eq(work: Path) -> tuple[dict[str, str], list[str]]:
    repo_root = _repo_root()
    script = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "run-equil.bash"
    check_run = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "check_run.bash"

    _write_file(work / "run-equil.bash", script.read_text())
    _write_file(work / "check_run.bash", check_run.read_text())

    for name in [
        "full.hmr.prmtop",
        "full_merged.prmtop",
        "full.inpcrd",
        "mini.in",
        "eqnvt.in",
        "eqnpt0.in",
        "eqnpt.in",
        "eqnpt_eq.in",
        "eqnpt_disappear.in",
        "eqnpt_appear.in",
    ]:
        _write_file(work / name, "x\n")

    _write_file(
        work / "mdin-template",
        "! total_steps=0\n"
        "nstlim = 10,\n"
        "dt = 0.001,\n",
    )
    _write_file(
        work / "check_penetration.py",
        "from pathlib import Path\n"
        "Path('RING_PENETRATION').unlink(missing_ok=True)\n",
    )

    env = _common_env(work)
    env["ONLY_EQ"] = "1"
    cmd = ["bash", "run-equil.bash"]
    return env, cmd


def _rst_with_time(time_ps: float) -> str:
    return f"restart\n    1  {time_ps:.8f}\n  0.0  0.0  0.0\n"


def _setup_run_equil_production(work: Path) -> tuple[dict[str, str], list[str]]:
    env, cmd = _setup_run_equil_only_eq(work)
    env.pop("ONLY_EQ", None)

    _write_file(
        work / "mdin-template",
        "! total_steps=2500\n"
        "nstlim = 500,\n"
        "ntwr = 100,\n"
        "dt = 0.004,\n",
    )

    for name in [
        "mini.rst7",
        "mini2.rst7",
        "eqnvt.rst7",
        "eqnpt_pre.rst7",
        "eqnpt00.rst7",
        "eqnpt01.rst7",
        "eqnpt02.rst7",
        "eqnpt03.rst7",
        "eqnpt04.rst7",
        "eqnpt_eq.rst7",
        "eqnpt_disappear.rst7",
    ]:
        _write_file(work / name, "rst\n")
    _write_file(work / "eqnpt_appear.rst7", _rst_with_time(664.0))

    return env, cmd


def test_run_local_only_eq_skips_existing_steps(tmp_path: Path) -> None:
    env, cmd = _setup_run_local_only_eq(tmp_path)
    for name in ["mini.rst7", "mini2.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")

    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)

    calls = _read_calls(tmp_path)
    assert "mini.out" not in calls
    assert "mini2.out" not in calls
    assert "eqnpt_pre.out" not in calls
    assert "eqnpt00.out" not in calls
    assert "eqnpt01.out" in calls
    assert "eqnpt_eq.out" in calls
    assert (tmp_path / "EQ_FINISHED").exists()


def test_run_local_only_eq_reruns_existing_steps_after_failure_when_enabled(tmp_path: Path) -> None:
    env, cmd = _setup_run_local_only_eq(tmp_path)
    env["RERUN_EQ_STEPS_AFTER_FAILURE"] = "1"
    for name in ["mini.rst7", "mini2.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")
    _write_file(tmp_path / "ATTEMPT_FAILED", "FAILED\n")

    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)

    calls = _read_calls(tmp_path)
    assert "mini.out" in calls
    assert "mini2.out" in calls
    assert (tmp_path / "mini2.rst7").exists()
    assert "eqnpt_pre.out" in calls
    assert "eqnpt00.out" in calls


def test_run_local_only_eq_explicit_rerun_flag_reruns_without_marker(tmp_path: Path) -> None:
    env, cmd = _setup_run_local_only_eq(tmp_path)
    env["RERUN_EQ_STEPS_AFTER_FAILURE"] = "1"
    for name in ["mini.rst7", "mini2.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")

    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)

    calls = _read_calls(tmp_path)
    assert "mini.out" in calls
    assert "mini2.out" in calls
    assert (tmp_path / "mini2.rst7").exists()
    assert "eqnpt_pre.out" in calls
    assert "eqnpt00.out" in calls


def test_run_local_only_eq_auto_preserves_existing_steps_on_wrapper_retry(tmp_path: Path) -> None:
    env, cmd = _setup_run_local_only_eq(tmp_path)
    env["RETRY_COUNT"] = "2"
    for name in ["mini.rst7", "mini2.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert (
        "Retry attempt 2 detected during equilibration-only run; preserving completed equilibration stages"
        in result.stdout
    )
    assert "mini.out" not in calls
    assert "mini2.out" not in calls
    assert "eqnpt_pre.out" not in calls
    assert "eqnpt00.out" not in calls
    assert "eqnpt01.out" in calls


def test_run_local_only_eq_prior_failure_before_pre_equil_reruns_minimization(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_local_only_eq(tmp_path)
    env["RETRY_COUNT"] = "2"
    stale_restart = "Stale restart from prior attempt\n    1  0.00000000\n  9.0  9.0  9.0\n"
    for name in ["mini.rst7", "mini2.rst7"]:
        _write_file(tmp_path / name, stale_restart)
    _write_file(tmp_path / "ATTEMPT_FAILED", "FAILED\n")

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "rerunning minimization instead of reusing mini.rst7/mini2.rst7" in result.stdout
    assert "mini.out" in calls
    assert "mini2.out" in calls
    assert "eqnpt_pre.out" in calls
    assert not (tmp_path / "ATTEMPT_FAILED").exists()
    assert (tmp_path / "mini.rst7").read_text() != stale_restart
    assert (tmp_path / "mini2.rst7").exists()


def test_run_equil_skips_existing_steps(tmp_path: Path) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    for name in ["mini.rst7", "mini2.rst7", "eqnvt.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")

    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)

    calls = _read_calls(tmp_path)
    assert "mini.out" not in calls
    assert "mini2.out" not in calls
    assert "eqnvt.out" not in calls
    assert "eqnpt_pre.out" not in calls
    assert "eqnpt00.out" not in calls
    assert "eqnpt01.out" in calls
    assert "eqnpt_appear.out" in calls


def test_run_equil_dd_skips_sdr_alchemical_handoff(tmp_path: Path) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["BATTER_RUN_ALCHEMICAL_HANDOFF"] = "0"
    for name in [
        "mini.rst7",
        "mini2.rst7",
        "eqnvt.rst7",
        "eqnpt_pre.rst7",
        "eqnpt00.rst7",
        "eqnpt01.rst7",
        "eqnpt02.rst7",
        "eqnpt03.rst7",
        "eqnpt04.rst7",
        "eqnpt_eq.rst7",
    ]:
        _write_file(tmp_path / name, "rst\n")

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "eqnpt_disappear.out" not in calls
    assert "eqnpt_appear.out" not in calls
    assert (tmp_path / "eqnpt_appear.rst7").read_bytes() == (
        tmp_path / "eqnpt_eq.rst7"
    ).read_bytes()
    assert "DD protocol: skipped the SDR alchemical handoff" in result.stdout


def test_run_equil_reruns_existing_steps_after_failure_when_enabled(tmp_path: Path) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["RERUN_EQ_STEPS_AFTER_FAILURE"] = "1"
    for name in ["mini.rst7", "mini2.rst7", "eqnvt.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")
    _write_file(tmp_path / "ATTEMPT_FAILED", "FAILED\n")

    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)

    calls = _read_calls(tmp_path)
    assert "mini.out" in calls
    assert "mini2.out" in calls
    assert (tmp_path / "mini2.rst7").exists()
    assert "eqnpt_pre.out" in calls
    assert "eqnpt00.out" in calls


def test_run_equil_explicit_rerun_flag_reruns_without_marker(tmp_path: Path) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["RERUN_EQ_STEPS_AFTER_FAILURE"] = "1"
    for name in ["mini.rst7", "mini2.rst7", "eqnvt.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")

    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)

    calls = _read_calls(tmp_path)
    assert "mini.out" in calls
    assert "mini2.out" in calls
    assert (tmp_path / "mini2.rst7").exists()
    assert "eqnpt_pre.out" in calls
    assert "eqnpt00.out" in calls


def test_run_equil_retries_minimization_without_shake_after_shake_error(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["SHAKE_FAIL_OUT_ONCE"] = "mini.out"
    env["SHAKE_FAIL_MARKER"] = str(tmp_path / ".shake_failed_once")
    _write_file(
        tmp_path / "mini.in",
        "&cntrl\n"
        "  ntf = 2,\n"
        "  ntc = 2,\n"
        "/\n",
    )

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    mini2_command = next(command for command in _read_commands(tmp_path) if "-o mini2.out" in command)
    fallback_text = (tmp_path / "mini_noshake.in").read_text()
    assert calls.count("mini.out") == 2
    assert "-i mini_noshake.in" in mini2_command
    assert "-p full_merged.prmtop" in mini2_command
    assert "retrying with ntf=1, ntc=1" in result.stdout
    assert "  ntf = 1," in fallback_text
    assert "  ntc = 1," in fallback_text


def test_run_local_only_eq_retries_minimization_without_shake_after_shake_error(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_local_only_eq(tmp_path)
    env["SHAKE_FAIL_OUT_ONCE"] = "mini.out"
    env["SHAKE_FAIL_MARKER"] = str(tmp_path / ".shake_failed_once")
    _write_file(
        tmp_path / "mini.in",
        "&cntrl\n"
        "  ntf = 2,\n"
        "  ntc = 2,\n"
        "/\n",
    )

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    mini2_command = next(command for command in _read_commands(tmp_path) if "-o mini2.out" in command)
    fallback_text = (tmp_path / "mini_noshake.in").read_text()
    assert calls.count("mini.out") == 2
    assert "-i mini_noshake.in" in mini2_command
    assert "-p full_merged.prmtop" in mini2_command
    assert "retrying with ntf=1, ntc=1" in result.stdout
    assert "  ntf = 1," in fallback_text
    assert "  ntc = 1," in fallback_text


def test_run_local_fep_minimization_retries_without_shake_after_numeric_failure(
    tmp_path: Path,
) -> None:
    work = tmp_path / "z-1"
    env, cmd = _setup_run_local_fep_only_eq(work)
    env["NUMERIC_FAIL_OUT_ONCE"] = "mini.in.out"
    env["NUMERIC_FAIL_MARKER"] = str(work / ".numeric_failed_once")

    result = subprocess.run(
        cmd,
        cwd=work,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(work)
    fallback_text = (work / "mini_noshake.in").read_text()
    assert calls.count("mini.in.out") == 2
    assert "FEP minimization with ntc=2 had a numeric failure; retrying with ntc=1" in result.stdout
    assert "  ntf = 1," in fallback_text
    assert "  ntc = 1," in fallback_text
    assert list((work / "WRONG_FAIL").glob("*/mini.in.out"))
    assert "EAMBER = -2000.0000" in (work / "mini.in.out").read_text()
    assert (work / "EQ_FINISHED").exists()


def test_run_local_rbfe_only_eq_retries_seed_minimization_without_shake_after_shake_error(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_local_rbfe_only_eq(tmp_path)
    env["SHAKE_FAIL_OUT_ONCE"] = "mini.in.out"
    env["SHAKE_FAIL_MARKER"] = str(tmp_path / ".shake_failed_once")
    _write_file(
        tmp_path / "mini.in",
        "&cntrl\n"
        "  ntf = 1,\n"
        "  ntc = 2,\n"
        "/\n",
    )

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    fallback_text = (tmp_path / "mini_noshake.in").read_text()
    assert calls.count("mini.in.out") == 2
    assert "RBFE minimization with ntc=2 failed; retrying with ntc=1" in result.stdout
    assert "  ntf = 1," in fallback_text
    assert "  ntc = 1," in fallback_text
    assert (tmp_path / "EQ_FINISHED").exists()


def test_normal_shake_banner_does_not_trigger_noshake_fallback(
    tmp_path: Path,
) -> None:
    cases = [
        ("run_local", _setup_run_local_only_eq, "mini.out", "EQ_FINISHED"),
        ("run_equil", _setup_run_equil_only_eq, "mini.out", "eqnpt_appear.rst7"),
        (
            "run_local_rbfe",
            _setup_run_local_rbfe_only_eq,
            "mini.in.out",
            "EQ_FINISHED",
        ),
    ]

    for name, setup, minimization_out, completion_artifact in cases:
        work = tmp_path / name
        work.mkdir()
        env, cmd = setup(work)
        env["NORMAL_SHAKE_BANNER_OUT"] = minimization_out

        result = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

        calls = _read_calls(work)
        assert calls.count(minimization_out) == 1, name
        assert not (work / "mini_noshake.in").exists(), name
        assert "retrying with ntf=1, ntc=1" not in result.stdout, name
        assert "retrying with ntc=1" not in result.stdout, name
        assert not (work / "WRONG_FAIL").exists(), name
        assert (work / completion_artifact).exists(), name


def test_nonconstraint_minimization_failure_does_not_change_constraints(
    tmp_path: Path,
) -> None:
    cases = [
        ("run_local", _setup_run_local_only_eq, "mini.out"),
        ("run_equil", _setup_run_equil_only_eq, "mini.out"),
        ("run_local_rbfe", _setup_run_local_rbfe_only_eq, "mini.in.out"),
    ]

    for name, setup, minimization_out in cases:
        work = tmp_path / name
        work.mkdir()
        env, cmd = setup(work)
        env["FAIL_OUT"] = minimization_out
        env["FAIL_EXIT_STATUS"] = "7"

        result = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

        calls = _read_calls(work)
        assert result.returncode != 0, name
        assert calls.count(minimization_out) == 1, name
        assert not (work / "mini_noshake.in").exists(), name
        assert "retrying with ntf=1, ntc=1" not in result.stdout, name
        assert "retrying with ntc=1" not in result.stdout, name
        assert (work / "ATTEMPT_FAILED").exists(), name


def test_run_equil_auto_preserves_existing_steps_on_wrapper_retry(tmp_path: Path) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["RETRY_COUNT"] = "2"
    for name in ["mini.rst7", "mini2.rst7", "eqnvt.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "Retry attempt 2 detected; preserving completed equilibration stages" in result.stdout
    assert "mini.out" not in calls
    assert "mini2.out" not in calls
    assert "eqnpt_pre.out" not in calls
    assert "eqnpt00.out" not in calls
    assert "eqnpt01.out" in calls


def test_run_equil_prior_failure_before_pre_equil_reruns_minimization(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["RETRY_COUNT"] = "2"
    stale_restart = "Stale restart from prior attempt\n    1  0.00000000\n  9.0  9.0  9.0\n"
    for name in ["mini.rst7", "mini2.rst7", "eqnvt.rst7"]:
        _write_file(tmp_path / name, stale_restart)
    _write_file(tmp_path / "ATTEMPT_FAILED", "FAILED\n")

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "rerunning minimization instead of reusing mini.rst7/mini2.rst7" in result.stdout
    assert "mini.out" in calls
    assert "mini2.out" in calls
    assert "eqnpt_pre.out" in calls
    assert not (tmp_path / "ATTEMPT_FAILED").exists()
    assert (tmp_path / "mini.rst7").read_text() != stale_restart
    assert (tmp_path / "mini2.rst7").exists()


def test_run_equil_prior_failure_with_complete_md_marks_finished_without_rerun(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_production(tmp_path)
    env["RETRY_COUNT"] = "2"
    _write_file(tmp_path / "ATTEMPT_FAILED", "FAILED\n")
    _write_file(
        tmp_path / "md-01.out",
        "CONTROL DATA FOR THE RUN\n"
        "|  Final Performance Info:\n"
        " NSTEP =    2500   TIME(PS) =     674.000  TEMP(K) =   298.0\n",
    )
    _write_file(tmp_path / "md-01.nc", "nc\n")
    _write_file(tmp_path / "md-01.rst7", _rst_with_time(674.0))

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "Prior failure marker found; preserving completed equilibration stages" in result.stdout
    assert calls == []
    assert (tmp_path / "FINISHED").exists()
    assert (tmp_path / "output.pdb").exists()
    assert (tmp_path / "md-01.nc").exists()
    assert not (tmp_path / "md-01.rst7").exists()
    assert not (tmp_path / "ATTEMPT_FAILED").exists()


def test_run_equil_keeps_explicit_restart_from_incomplete_segment(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_production(tmp_path)
    _write_file(
        tmp_path / "md-01.out",
        "CONTROL DATA FOR THE RUN\n"
        " NSTEP =    10000   TIME(PS) =     668.000  TEMP(K) =   298.0\n",
    )
    _write_file(tmp_path / "md-01.rst7", _rst_with_time(668.0))

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "Running segment 2 -> md-02.out" in result.stdout
    assert "restart_in=md-01.rst7" in result.stdout
    assert "md-02.out" in calls
    assert (tmp_path / "md-01.rst7").exists()
    assert (tmp_path / "md-02.rst7").exists()
    assert not (tmp_path / "WRONG_FAIL").exists()


def test_run_equil_archives_zero_frame_md_trajectory_before_resume(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_production(tmp_path)
    _write_file(
        tmp_path / "ncdump",
        """#!/usr/bin/env bash
target="${@: -1}"
case "$(basename "$target")" in
  md-01.nc) frames=0 ;;
  *) exit 1 ;;
esac
cat <<EOF
netcdf trajectory {
dimensions:
    frame = UNLIMITED ; // (${frames} currently)
}
EOF
""",
        executable=True,
    )
    _write_file(
        tmp_path / "md-01.out",
        "CONTROL DATA FOR THE RUN\n"
        "--------------------------------------------------------------------------------\n"
        "   4.  RESULTS\n"
        "--------------------------------------------------------------------------------\n",
    )
    _write_file(tmp_path / "md-01.nc", "nc\n")
    _write_file(tmp_path / "md-01.rst7", _rst_with_time(668.0))

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Archived zero-frame MD trajectory md-01.nc" in result.stdout
    assert "Running segment 1 -> md-01.out" in result.stdout
    assert "restart_in=eqnpt_appear.rst7" in result.stdout
    assert "md-01.out" in _read_calls(tmp_path)
    assert (tmp_path / "md-01.nc").exists()
    assert (tmp_path / "md-01.rst7").exists()
    assert list((tmp_path / "WRONG_FAIL").glob("*/md-01.out"))
    assert list((tmp_path / "WRONG_FAIL").glob("*/md-01.nc"))
    assert list((tmp_path / "WRONG_FAIL").glob("*/md-01.rst7"))


def test_run_equil_direct_step_failure_leaves_failed_marker(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["FAIL_OUT"] = "eqnpt_pre.out"
    for name in ["mini.rst7", "mini2.rst7", "eqnvt.rst7"]:
        _write_file(tmp_path / name, "rst\n")

    failed_run = subprocess.run(cmd, cwd=tmp_path, env=env, check=False)
    assert failed_run.returncode != 0
    assert (tmp_path / "ATTEMPT_FAILED").exists()


def test_run_local_only_eq_runs_cpu_minimization2(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_local_only_eq(tmp_path)

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    mini2_command = next(command for command in _read_commands(tmp_path) if "-o mini2.out" in command)
    assert "Running CPU Minimization 2" in result.stdout
    assert calls[:2] == ["mini.out", "mini2.out"]
    assert "-i mini_eq.in" in mini2_command
    assert "-p full_merged.prmtop" in mini2_command
    assert "-c mini.rst7" in mini2_command
    assert "-r mini2.rst7" in mini2_command
    assert "-ref full.inpcrd" in mini2_command
    assert (tmp_path / "mini.rst7").exists()
    assert (tmp_path / "mini2.rst7").exists()


def test_run_equil_runs_cpu_minimization2(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    mini2_command = next(command for command in _read_commands(tmp_path) if "-o mini2.out" in command)
    assert "Running CPU Minimization 2" in result.stdout
    assert calls[:2] == ["mini.out", "mini2.out"]
    assert "-i mini.in" in mini2_command
    assert "-p full_merged.prmtop" in mini2_command
    assert "-c mini.rst7" in mini2_command
    assert "-r mini2.rst7" in mini2_command
    assert "-ref full.inpcrd" in mini2_command
    assert (tmp_path / "mini.rst7").exists()
    assert (tmp_path / "mini2.rst7").exists()


def test_initial_cuda_overflow_is_deferred_to_cpu_minimization2(
    tmp_path: Path,
) -> None:
    cases = [
        ("run_local", _setup_run_local_only_eq),
        ("run_equil", _setup_run_equil_only_eq),
    ]

    for name, setup in cases:
        work = tmp_path / name
        work.mkdir()
        env, cmd = setup(work)
        env["NUMERIC_FAIL_OUT_ONCE"] = "mini.out"
        env["NUMERIC_FAIL_MARKER"] = str(work / ".numeric_failed_once")

        result = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, name + "\n" + result.stdout + result.stderr
        assert "deferring numeric validation to CPU Minimization 2" in result.stdout
        assert _read_calls(work)[:2] == ["mini.out", "mini2.out"]
        assert (work / "mini.rst7").exists()
        assert (work / "mini2.rst7").exists()
        assert not (work / "ATTEMPT_FAILED").exists()
        assert not (work / "WRONG_FAIL").exists()


def test_exported_numeric_recovery_flag_does_not_relax_cpu_minimization2(
    tmp_path: Path,
) -> None:
    cases = [
        ("run_local", _setup_run_local_only_eq),
        ("run_equil", _setup_run_equil_only_eq),
    ]

    for name, setup in cases:
        work = tmp_path / name
        work.mkdir()
        env, cmd = setup(work)
        env["BATTER_ALLOW_NUMERIC_RESTART_RECOVERY"] = "1"
        env["NUMERIC_FAIL_OUT_ONCE"] = "mini2.out"
        env["NUMERIC_FAIL_MARKER"] = str(work / ".numeric_failed_once")

        result = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0, name + "\n" + result.stdout + result.stderr
        assert "Numeric failure detected in mini2.out" in result.stdout
        assert "deferring numeric validation" not in result.stdout
        assert _read_calls(work)[:2] == ["mini.out", "mini2.out"]
        assert (work / "ATTEMPT_FAILED").read_text() == "FAILED\n"


def test_cpu_minimization2_partial_resume_uses_existing_noshake_input(
    tmp_path: Path,
) -> None:
    cases = [
        ("run_local", _setup_run_local_only_eq),
        ("run_equil", _setup_run_equil_only_eq),
    ]

    for name, setup in cases:
        work = tmp_path / name
        work.mkdir()
        env, cmd = setup(work)
        _write_file(work / "mini.rst7", "rst\n")
        _write_file(work / "mini_noshake.in", "&cntrl\n  ntf = 1,\n  ntc = 1,\n/\n")

        subprocess.run(cmd, cwd=work, env=env, check=True)

        calls = _read_calls(work)
        mini2_command = next(
            command for command in _read_commands(work) if "-o mini2.out" in command
        )
        assert "mini.out" not in calls, name
        assert "mini2.out" in calls, name
        assert "-i mini_noshake.in" in mini2_command, name
        assert "-p full_merged.prmtop" in mini2_command, name


def test_cpu_minimization2_failure_marks_attempt_failed(tmp_path: Path) -> None:
    cases = [
        ("run_local", _setup_run_local_only_eq),
        ("run_equil", _setup_run_equil_only_eq),
    ]

    for name, setup in cases:
        work = tmp_path / name
        work.mkdir()
        env, cmd = setup(work)
        env["FAIL_OUT"] = "mini2.out"
        env["FAIL_EXIT_STATUS"] = "7"

        result = subprocess.run(cmd, cwd=work, env=env, check=False)

        assert result.returncode != 0, name
        assert (work / "ATTEMPT_FAILED").exists(), name


def test_run_equil_reruns_nvt_after_direct_failure_when_enabled(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    for name in ["mini.rst7", "mini2.rst7"]:
        _write_file(tmp_path / name, "rst\n")
    _write_file(
        tmp_path / "check_penetration.py",
        "import sys\n"
        "from pathlib import Path\n"
        "marker = Path('RING_PENETRATION')\n"
        "mini2_repaired = Path('mini2_repaired')\n"
        "repaired = Path('RING_PENETRATION_REPAIRED')\n"
        "rst = sys.argv[-1]\n"
        "if '--repair' in sys.argv and rst == 'mini2.rst7':\n"
        "    mini2_repaired.write_text('yes\\n')\n"
        "    repaired.write_text('mini2\\n')\n"
        "    marker.unlink(missing_ok=True)\n"
        "elif rst == 'mini2.rst7' and not mini2_repaired.exists():\n"
        "    marker.write_text('ring\\n')\n"
        "elif rst == 'mini2.rst7':\n"
        "    marker.unlink(missing_ok=True)\n"
        "elif rst == 'eqnvt.rst7':\n"
        "    marker.write_text('ring\\n')\n",
    )

    failed_run = subprocess.run(cmd, cwd=tmp_path, env=env, check=False)
    assert failed_run.returncode != 0
    assert (tmp_path / "ATTEMPT_FAILED").exists()
    assert (tmp_path / "eqnvt.rst7").exists()

    (tmp_path / "call.log").unlink(missing_ok=True)
    _write_file(
        tmp_path / "check_penetration.py",
        "from pathlib import Path\n"
        "Path('RING_PENETRATION').unlink(missing_ok=True)\n",
    )
    env["RERUN_EQ_STEPS_AFTER_FAILURE"] = "1"

    rerun = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "Skipping NVT preparation" not in rerun.stdout
    assert "rerunning minimization/NVT prep instead of reusing mini.rst7/mini2.rst7/eqnvt.rst7" in rerun.stdout
    assert "eqnpt_pre.out" in calls


def test_run_equil_repairs_mini2_ring_penetration_before_nvt(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    for name in ["mini.rst7", "mini2.rst7"]:
        _write_file(tmp_path / name, "rst\n")
    _write_file(
        tmp_path / "check_penetration.py",
        "import sys\n"
        "from pathlib import Path\n"
        "marker = Path('RING_PENETRATION')\n"
        "repair_called = Path('repair_called')\n"
        "repaired = Path('RING_PENETRATION_REPAIRED')\n"
        "if '--repair' in sys.argv:\n"
        "    repair_called.write_text('yes\\n')\n"
        "    repaired.write_text('yes\\n')\n"
        "    marker.unlink(missing_ok=True)\n"
        "elif repair_called.exists():\n"
        "    marker.unlink(missing_ok=True)\n"
        "else:\n"
        "    marker.write_text('ring\\n')\n",
    )

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    calls = _read_calls(tmp_path)
    assert "attempting local repair before NVT" in result.stdout
    assert "repaired before NVT" in result.stdout
    assert (tmp_path / "repair_called").exists()
    assert not (tmp_path / "RING_PENETRATION").exists()
    assert not (tmp_path / "ATTEMPT_FAILED").exists()
    assert "eqnvt.out" in calls
    assert "eqnpt_pre.out" in calls


def test_run_equil_penetration_checker_import_failure_is_fatal(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    for name in ["mini.rst7", "mini2.rst7"]:
        _write_file(tmp_path / name, "rst\n")
    _write_file(
        tmp_path / "check_penetration.py",
        "raise ModuleNotFoundError(\"No module named 'batter'\")\n",
    )

    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Ring penetration check could not run" in result.stdout
    assert "No module named 'batter'" in result.stderr
    assert (tmp_path / "ATTEMPT_FAILED").exists()
    assert not (tmp_path / "eqnvt.rst7").exists()


def test_consume_prior_failure_marker_preserves_terminal_failed(tmp_path: Path) -> None:
    repo_root = _repo_root()
    check_run = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "check_run.bash"
    _write_file(tmp_path / "check_run.bash", check_run.read_text())
    _write_file(tmp_path / "ATTEMPT_FAILED", "FAILED\n")
    _write_file(tmp_path / "FAILED", "FAILED\n")

    script = """#!/usr/bin/env bash
set -euo pipefail
source check_run.bash
prior_failed=$(consume_prior_failure_marker)
printf '%s\n' "$prior_failed"
[[ -f ATTEMPT_FAILED ]] && echo "attempt_exists"
[[ -f FAILED ]] && echo "failed_exists"
"""
    _write_file(tmp_path / "probe.sh", script, executable=True)

    result = subprocess.run(
        ["bash", "probe.sh"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    stdout_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert stdout_lines == ["1", "failed_exists"]
    assert not (tmp_path / "ATTEMPT_FAILED").exists()
    assert (tmp_path / "FAILED").exists()


def test_require_nonempty_file_or_attempt_fail_writes_attempt_marker(tmp_path: Path) -> None:
    repo_root = _repo_root()
    check_run = repo_root / "batter" / "_internal" / "templates" / "run_files_orig" / "check_run.bash"
    _write_file(tmp_path / "check_run.bash", check_run.read_text())

    script = """#!/usr/bin/env bash
set -euo pipefail
source check_run.bash
require_nonempty_file_or_attempt_fail "missing.rst7" "[ERROR] missing restart"
"""
    _write_file(tmp_path / "probe.sh", script, executable=True)

    result = subprocess.run(
        ["bash", "probe.sh"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "[ERROR] missing restart" in result.stdout
    assert (tmp_path / "ATTEMPT_FAILED").exists()


def test_run_equil_explicit_rerun_flag_preserves_terminal_failed_marker(
    tmp_path: Path,
) -> None:
    env, cmd = _setup_run_equil_only_eq(tmp_path)
    env["RERUN_EQ_STEPS_AFTER_FAILURE"] = "1"
    for name in ["mini.rst7", "mini2.rst7", "eqnvt.rst7", "eqnpt_pre.rst7", "eqnpt00.rst7"]:
        _write_file(tmp_path / name, "rst\n")
    _write_file(tmp_path / "FAILED", "FAILED\n")

    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)

    calls = _read_calls(tmp_path)
    assert "mini.out" in calls
    assert "mini2.out" in calls
    assert (tmp_path / "mini2.rst7").exists()
    assert (tmp_path / "FAILED").exists()


def test_opt_in_staged_equilibration_from_yaml_through_runner(tmp_path):
    import json
    import sys
    from types import SimpleNamespace

    import numpy as np
    from batter.config import load_run_config
    from batter._internal.ops import amber, runfiles, sim_files
    from batter._internal.parmed_compat import import_parmed

    env, _ = _setup_run_equil_only_eq(tmp_path)
    (tmp_path / "lig.sdf").write_text("input\n")
    run = tmp_path / "run.yaml"
    run.write_text(
        "protocol: md\nrun: {output_folder: work}\n"
        "create: {system_name: example, ligand_paths: {LIG: lig.sdf}}\n"
        "fe_sim: {equilibration_profile: az_mdrun, eq_steps: 0, dt: 0.004}\n"
    )
    sim = load_run_config(run).resolved_sim_config()
    parm = import_parmed().Structure()
    residues = [("ALA", "N", 7), ("ALA", "CA", 6), ("ALA", "C", 6),
                ("LIG", "C1", 6), ("LIG", "H1", 1), ("WAT", "O", 8), ("Na+", "Na+", 11)]
    for i, (resname, name, z) in enumerate(residues):
        mass = float(z * 2)
        atom = sim_files.pmd.Atom(name=name, type=name, atomic_number=z, mass=mass)
        atom_type = sim_files.pmd.AtomType(name, i + 1, mass, z)
        atom_type.set_lj_params(.1, 1.5)
        atom.atom_type = atom_type
        parm.add_atom(atom, resname, 1 + ["ALA", "LIG", "WAT", "Na+"].index(resname))
    # Connect the real molecular groups so ParmEd retains their atom ordering.
    for a, b in ((0, 1), (1, 2), (3, 4)):
        bond_type = sim_files.pmd.BondType(100., 1.)
        parm.bond_types.append(bond_type)
        parm.bonds.append(sim_files.pmd.Bond(parm.atoms[a], parm.atoms[b], type=bond_type))
    parm.coordinates = np.arange(len(parm.atoms) * 3).reshape(-1, 3) / 3.
    parm.box = [60., 60., 60., 90., 90., 90.]
    parm.save(str(tmp_path / "full_merged.prmtop"), overwrite=True)
    parm.save(str(tmp_path / "full.inpcrd"), overwrite=True)
    ctx = SimpleNamespace(working_dir=tmp_path, build_dir=tmp_path, ligand="LIG", residue_name="LIG",
                          sim=sim, amber_dir=tmp_path / "templates", param_dir_dict={},
                          extra={}, system_root=tmp_path, comp="q", win=-1)
    amber.write_amber_templates(ctx.amber_dir, sim, membrane=False, production=False)
    (tmp_path / "disang.rest").write_text("# protein ligand restraint anchors here L1 L2 L3\n")
    sim_files.write_sim_files(ctx, infe=False)
    runfiles.write_equil_run_files(ctx, "equil")
    plan = json.loads((tmp_path / "equilibration-profile.json").read_text())
    assert plan["atoms"]["solute_heavy"] == [1, 2, 3, 4]
    assert plan["atoms"]["ca"] == [2] and plan["atoms"]["ligand_heavy"] == [4]
    assert [s["steps"] for s in plan["stages"]] == [0, 50000, 100000, 250000, 250000]
    assert [s["amber_weight"] for s in plan["stages"]] == [5., 5., 2.5, 1., .25]
    assert "ATOM 2 2" in (tmp_path / "profile-4.in").read_text()
    downstream = (tmp_path / "mdin-template").read_text()
    assert "profile-" not in downstream
    assert "ntr = 0," in downstream and "restraintmask" not in downstream
    assert "default_run_alchemical_handoff=0" in (tmp_path / "run-local.bash").read_text()
    # The runner is exercised with real velocity/box/time restart records.
    (tmp_path / "check_penetration.py").write_text("pass\n")
    elapsed = 0
    for stage in plan["stages"][1:]:
        elapsed += stage["duration_ps"]
        record = sim_files.pmd.amber.Rst7(natom=len(parm.atoms))
        record.time = elapsed
        record.coordinates = parm.coordinates
        record.vels = np.ones_like(parm.coordinates)
        record.box = parm.box
        record.write(str(tmp_path / f"expected-{stage['stage']}.rst"))
    engine = tmp_path / "pmemd-stub.sh"
    script = engine.read_text()
    script = script.replace('exit "$fail_status"', '''
if [[ "$out" == profile-*.out ]]; then
    tag=${out#profile-}
    cp "expected-${tag%.out}.rst" "$rst"
elif [[ "$out" == mini*.out ]]; then
    cat >> "$out" <<'MINIMUM'
 FINAL RESULTS
 NSTEP ENERGY RMS GMAX NAME NUMBER
 250  2.00E+02  2.3900E-01   1.0000E+00  C 3
MINIMUM
    cp full.inpcrd "$rst"
fi
exit "$fail_status"
''')
    engine.write_text(script)
    env["PATH"] = f"{Path(sys.executable).parent}:{env['PATH']}"
    command = ["bash", "run-local.bash"]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _read_calls(tmp_path) == ["mini.out", "mini2.out", *(f"profile-{i}.out" for i in range(1,5))]
    assert (tmp_path / "eqnpt_appear.rst7").read_bytes() == (tmp_path / "profile-4.rst7").read_bytes()
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_read_calls(tmp_path)) == 6
    # A truncated but otherwise readable endpoint must rerun.
    (tmp_path / "profile-4.rst7").write_bytes((tmp_path / "profile-2.rst7").read_bytes())
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _read_calls(tmp_path)[6:] == ["profile-4.out"]
    (tmp_path / "profile-3.in").write_text("changed")
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode and "sealed profile" in result.stderr
