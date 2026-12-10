from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from .assert_abort import assert_aborts


def _mpiexec() -> str:
    sibling = Path(sys.executable).with_name("mpiexec")
    if sibling.exists():
        return str(sibling)
    return shutil.which("mpiexec") or "mpiexec"


def run_failure_case(tmp_path: Path, case: str, message: str, *, ranks: int = 1):
    command = [sys.executable, str(Path(__file__).with_name("fatal_case.py")), case]
    if ranks > 1:
        command = [_mpiexec(), "-n", str(ranks), *command]
    assert_aborts(command, message, cwd=tmp_path)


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
