from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .assert_abort import assert_aborts


def _mpiexec() -> str:
    sibling = Path(sys.executable).with_name("mpiexec")
    if sibling.exists():
        return str(sibling)
    return shutil.which("mpiexec") or "mpiexec"


def case_command(mode, case, ranks):
    command = [sys.executable, str(Path(__file__).with_name("steering_case.py")), mode, case]
    if ranks > 1:
        command = [_mpiexec(), "-n", str(ranks), *command]
    return command


@pytest.mark.parametrize("mode", ["live", "replay"])
@pytest.mark.parametrize("case,message", [
    ("parameter_type", "does not match declared kind real"),
    ("immutable", "is immutable at AFTER_COARSE_STEP"),
    ("missing_parameter", "steering target is not in this simulation"),
    ("interval_zero", "diagnostic interval must be positive"),
    ("interval_type", "diagnostic interval must be an integer"),
    ("interval_target", "is not a configured diagnostic"),
    ("interval_parameter", "diagnostic interval must be positive"),
])
def test_live_and_replay_share_validation(tmp_path, mode, case, message):
    assert_aborts(case_command(mode, case, 1), message, cwd=tmp_path)


@pytest.mark.parametrize("case,message", [
    ("safe_point", "steering safe point is not scheduled"),
    ("request_safe_point", "steering safe point is not scheduled"),
    ("old_value", "old value does not match replayed state"),
    ("broken_chain", "old value does not match replayed state"),
    ("order", "inconsistent step/time ordering"),
    ("same_step_time", "inconsistent step/time ordering"),
    ("future", "steering event is after the checkpoint"),
])
def test_replay_rejects_inconsistent_history(tmp_path, case, message):
    assert_aborts(case_command("replay", case, 1), message, cwd=tmp_path)


def test_mpi_rejects_bad_history_before_field_reads(tmp_path):
    assert_aborts(case_command("replay", "parameter_type", 2),
                  "does not match declared kind real", cwd=tmp_path)


@pytest.mark.parametrize("ranks", [1, 2])
def test_replay_restores_parameters_without_reissuing_requests(tmp_path, ranks):
    result = subprocess.run(case_command("success", "equivalence", ranks),
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "steering restart equivalence passed" in result.stdout
