from __future__ import annotations

import sys
from pathlib import Path

import pytest

from .assert_abort import assert_aborts, mpi_launcher


def run_failure_case(
    tmp_path: Path,
    case: str,
    message: str,
    *,
    ranks: int = 1,
    extra_args: tuple[str, ...] = (),
):
    command = [
        sys.executable,
        str(Path(__file__).with_name("fatal_case.py")),
        case,
        *extra_args,
    ]
    assert_aborts(command, message, cwd=tmp_path, launcher=mpi_launcher(ranks))


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("case,message", [
    ("initialization", "injected initialization failure"),
    ("tagging", "injected tagging failure"),
    ("steering", "injected steering failure"),
    ("diagnostic_io", "could not write diagnostic output"),
    ("checkpoint_io", "could not create checkpoint directory"),
    ("restart_metadata", "checkpoint contains unknown diagnostic state"),
])
def test_runtime_aborts(tmp_path: Path, case: str, message: str, ranks: int):
    run_failure_case(tmp_path, case, message, ranks=ranks)


@pytest.mark.parametrize("ranks", [1, 2])
def test_borrowed_amrex_aborts(tmp_path: Path, ranks: int):
    run_failure_case(tmp_path, "borrowed", "injected steering failure", ranks=ranks)


def test_abort_capture_without_launcher_output(tmp_path):
    # Simulate a launcher that loses both output streams during teardown.
    launcher = ["sh", "-c", 'exec "$@" >/dev/null 2>&1', "silent-launcher"]
    abort = 'import sys; sys.exit("amrex::Abort::1::injected failure")'
    case = [sys.executable, "-c", abort]
    assert_aborts(case, "injected failure", cwd=tmp_path, launcher=launcher)
    with pytest.raises(AssertionError, match="injected failure"):
        assert_aborts(case, "wrong failure", cwd=tmp_path, launcher=launcher)
    returned = [sys.executable, "-c", 'print("FATAL_CASE_RETURNED", flush=True); ' + abort]
    with pytest.raises(AssertionError, match="FATAL_CASE_RETURNED"):
        assert_aborts(returned, "injected failure", cwd=tmp_path, launcher=launcher)
