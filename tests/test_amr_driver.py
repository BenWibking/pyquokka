from __future__ import annotations

import pytest

from mpi4py import MPI  # Initialize MPI before AMReX so AMReX does not own it.

from pyquokka._backend import native_backend
from pyquokka.amr_driver import make_amr_core

from .helpers import make_simulation


@pytest.fixture(scope="module", autouse=True)
def initialized_amrex():
    environment = native_backend(1).RuntimeEnvironment(32)
    try:
        yield
    finally:
        environment.close()


@pytest.mark.amrex
def test_native_amrcore_callbacks_allocate_and_initialize_both_levels(tmp_path) -> None:
    simulation = make_simulation(tmp_path)
    compiled = simulation.compile()
    core = make_amr_core(compiled)
    assert type(core).__module__ == compiled.backend.__name__
    assert type(core._native_hierarchy).__module__ == compiled.backend.__name__
    assert not hasattr(core, "state_old")
    assert not hasattr(core, "state_new")
    core.init_from_scratch(0.0)
    try:
        assert core.finest_level == 1
        assert core.fine_coarse_bounds is not None
        assert 0 <= core.fine_coarse_bounds[0] < core.fine_coarse_bounds[1] <= 64
        assert core.level_min(0) > 0.89
        assert core.level_max(0) < 1.11
        assert core.level_min(1) > 0.89
        assert core.level_max(1) < 1.11
    finally:
        core.clear()
