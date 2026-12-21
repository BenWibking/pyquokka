from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from .assert_abort import assert_aborts, assert_raises_fatal, mpi_launcher


def case_command(mode, case):
    return [sys.executable, str(Path(__file__).with_name("steering_case.py")), mode, case]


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
    assert_raises_fatal(case_command(mode, case), message, cwd=tmp_path)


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
    assert_raises_fatal(case_command("replay", case), message, cwd=tmp_path)


def test_mpi_rejects_bad_history_before_field_reads(tmp_path):
    assert_aborts(case_command("replay", "parameter_type"),
                  "does not match declared kind real", cwd=tmp_path, launcher=mpi_launcher(2))


@pytest.mark.parametrize("ranks", [1, 2])
def test_replay_restores_parameters_without_reissuing_requests(tmp_path, ranks):
    command = [*mpi_launcher(ranks), *case_command("success", "equivalence")]
    result = subprocess.run(command,
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "steering restart equivalence passed" in result.stdout
