from __future__ import annotations

import numpy as np
import pytest

from mpi4py import MPI  # Initialize MPI before AMReX so AMReX does not own it.
import amrex.space1d as amr

from pyquokka import _native
from pyquokka.amr_driver import conservative_interpolate_1d, make_amr_core

from .helpers import make_simulation


@pytest.fixture(scope="module", autouse=True)
def initialized_amrex():
    already_initialized = amr.initialized()
    if not already_initialized:
        amr.initialize(
            [
                "amrex.verbose=0",
                "tiny_profiler.enabled=0",
                "amrex.throw_exception=1",
                "amrex.signal_handling=0",
                "amr.max_grid_size=32",
            ]
        )
    yield
    if not already_initialized and amr.initialized():
        amr.finalize()


@pytest.mark.amrex
def test_cross_extension_multifab_reference_is_zero_copy() -> None:
    box = amr.Box(amr.IntVect(0), amr.IntVect(7))
    boxes = amr.BoxArray(box)
    mapping = amr.DistributionMapping(boxes)
    multifab = amr.MultiFab(boxes, mapping, 1, 1)
    multifab.set_val(0.0)
    returned = _native.round_trip_multifab(multifab, 17.0)
    assert returned is multifab
    assert multifab.min(0) == 17.0
    assert multifab.max(0) == 17.0


@pytest.mark.amrex
def test_native_amrcore_callbacks_allocate_and_initialize_both_levels(tmp_path) -> None:
    simulation = make_simulation(tmp_path)
    compiled = simulation.compile()
    core = make_amr_core(simulation, compiled)
    assert type(core).__module__ == "pyquokka._native"
    assert type(core._native_hierarchy).__module__ == "pyquokka._native"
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


def test_conservative_interpolation_preserves_cell_average_integral() -> None:
    coarse = np.array([1.0, 2.0, 4.0])
    fine = conservative_interpolate_1d(coarse, ratio=2)
    assert fine.tolist() == [1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    assert fine.sum() / 2.0 == coarse.sum()
