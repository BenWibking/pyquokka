# ABOUTME: Fatal runtime errors raise FatalRuntimeError on single-rank runs
# ABOUTME: and abort the MPI job on larger ones (ADR 0006).
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from mpi4py import MPI

from pyquokka.errors import FatalRuntimeError, LeaseExpiredError, PyQuokkaError

from .assert_abort import assert_aborts, assert_raises_fatal, mpi_launcher
from .fatal_case import run_case
from .helpers import make_simulation

single_rank = pytest.mark.skipif(
    MPI.COMM_WORLD.size != 1, reason="fatal errors are raised only on one rank"
)


def run_failure_case(
    tmp_path: Path,
    case: str,
    message: str,
    *,
    ranks: int = 1,
    extra_args: tuple[str, ...] = (),
):
    """Run a failing case in its own process and check how it died."""
    command = [
        sys.executable,
        str(Path(__file__).with_name("fatal_case.py")),
        case,
        *extra_args,
    ]
    if ranks == 1:
        assert_raises_fatal(command, message, cwd=tmp_path)
    else:
        assert_aborts(command, message, cwd=tmp_path, launcher=mpi_launcher(ranks))


@single_rank
@pytest.mark.parametrize("case,message,cause", [
    ("initialization", "injected initialization failure", RuntimeError),
    ("tagging", "injected tagging failure", RuntimeError),
    ("steering", "injected steering failure", RuntimeError),
    ("coordinate_tag_reads_array", "block.array is unavailable", AttributeError),
    ("bad_tag_shape", "refinement block mask has an invalid shape", None),
    ("checkpoint_io", "could not create checkpoint directory", None),
    ("checkpoint_collision", "checkpoint already exists", None),
    ("restart_metadata", "checkpoint contains unknown diagnostic state", None),
])
def test_single_rank_fatal_error_is_catchable(tmp_path: Path, case: str,
                                              message: str, cause):
    with pytest.raises(FatalRuntimeError, match=re.escape(message)) as caught:
        run_case(case, tmp_path / "failed")
    assert isinstance(caught.value, PyQuokkaError)
    if cause is None:
        assert caught.value.__cause__ is None
    else:
        # The callback's own exception is chained, not flattened into text.
        assert type(caught.value.__cause__) is cause
        assert message in str(caught.value.__cause__)
        assert "Traceback" not in str(caught.value)

    # The failed run released AMReX, so the process can run again.
    result = make_simulation(tmp_path / "next").run(stop_time=0.02)
    assert result.final_time == pytest.approx(0.02)


@single_rank
def test_failed_callback_expires_its_lease(tmp_path: Path):
    simulation = make_simulation(tmp_path)
    leaked = []

    def initialize(ctx):
        leaked.extend(ctx.blocks())
        raise ValueError("injected lease failure")

    field, _ = simulation._initial_conditions[0]
    simulation._initial_conditions[0] = (field, initialize)
    with pytest.raises(FatalRuntimeError) as caught:
        simulation.run(stop_time=0.02)
    assert isinstance(caught.value.__cause__, ValueError)
    assert leaked
    with pytest.raises(LeaseExpiredError):
        leaked[0].array


@single_rank
def test_raising_is_opt_in_for_native_environments():
    from pyquokka._backend import native_backend

    backend = native_backend(1)
    default = backend.RuntimeEnvironment(32)
    try:
        assert not default.raises_fatal_errors
    finally:
        default.close()
    raising = backend.RuntimeEnvironment(32, raise_fatal_errors=True)
    try:
        assert raising.raises_fatal_errors
    finally:
        raising.close()
    with pytest.raises(FatalRuntimeError, match="maximum grid size"):
        backend.RuntimeEnvironment(0, raise_fatal_errors=True)
    # The rejected environment released AMReX rather than leaking it.
    owner = backend.RuntimeEnvironment(32)
    try:
        assert owner.owns_runtime
    finally:
        owner.close()


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("case,message", [
    ("initialization", "injected initialization failure"),
    ("tagging", "injected tagging failure"),
    ("steering", "injected steering failure"),
    ("diagnostic_io", "could not write diagnostic output"),
    ("checkpoint_io", "could not create checkpoint directory"),
    ("restart_metadata", "checkpoint contains unknown diagnostic state"),
])
def test_uncaught_fatal_error_ends_the_job(tmp_path: Path, case: str,
                                           message: str, ranks: int):
    run_failure_case(tmp_path, case, message, ranks=ranks)


@pytest.mark.parametrize("ranks", [1, 2])
def test_borrowed_amrex_follows_the_rank_rule(tmp_path: Path, ranks: int):
    # The borrowed environment had AMReX exception mode on; PyQuokka's own
    # policy applies for the lifetime of the run either way.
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
