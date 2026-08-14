from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from .errors import LeaseExpiredError


class _LeaseGeneration:
    def __init__(self) -> None:
        self.active = True

    def check(self) -> None:
        if not self.active:
            raise LeaseExpiredError("this pyAMReX callback lease has expired")

    def invalidate(self) -> None:
        self.active = False


@dataclass
class AMReXBlock:
    _array: np.ndarray
    _centers: np.ndarray
    valid_box: tuple[int, int]
    _generation: _LeaseGeneration

    @property
    def array(self) -> np.ndarray:
        self._generation.check()
        return self._array

    def cell_centers(self, direction: int) -> np.ndarray:
        self._generation.check()
        if direction != 0:
            raise IndexError("the prototype is one-dimensional")
        return self._centers


class AMReXInitializationContext:
    def __init__(
        self, *, level: int, time: float, geometry: Any, blocks: list[AMReXBlock]
    ) -> None:
        self.level = level
        self.time = time
        self.geometry = geometry
        self.xp = np
        self._blocks = blocks
        self._generation = blocks[0]._generation if blocks else _LeaseGeneration()

    def blocks(self, include_ghosts: bool = False) -> Iterator[AMReXBlock]:
        self._generation.check()
        if include_ghosts:
            raise ValueError("initialization leases expose valid cells only")
        yield from self._blocks

    def invalidate(self) -> None:
        self._generation.invalidate()


class _PolicyContext:
    def __init__(self, centers: np.ndarray) -> None:
        self.xp = np
        self._centers = centers
        self._tags = np.zeros(centers.shape, dtype=np.bool_)
        self._active = True

    def _check(self) -> None:
        if not self._active:
            raise LeaseExpiredError("this TagBoxArray callback lease has expired")

    def cell_centers(self, direction: int) -> np.ndarray:
        self._check()
        if direction != 0:
            raise IndexError("the prototype is one-dimensional")
        return self._centers

    def tag_where(self, mask: np.ndarray) -> None:
        self._check()
        candidate = np.asarray(mask, dtype=np.bool_)
        if candidate.shape != self._tags.shape:
            raise ValueError("refinement mask shape does not match the level")
        self._tags |= candidate

    def invalidate(self) -> None:
        self._active = False


def conservative_interpolate_1d(coarse: np.ndarray, ratio: int = 2) -> np.ndarray:
    """Piecewise-constant conservative interpolation for cell averages."""
    if ratio <= 0:
        raise ValueError("refinement ratio must be positive")
    return np.repeat(np.asarray(coarse, dtype=np.float64), ratio)


def make_amr_core(simulation: Any, compiled: Any):
    """Create the internal Python AmrCore subclass after pyAMReX initialization."""
    import amrex.space1d as amr

    scalar_id = next(iter(compiled.initial_conditions))
    initial_condition = compiled.initial_conditions[scalar_id]
    ghost_cells = next(
        binding.ghost_cells
        for binding in compiled.execution_plan.storage
        if binding.semantic_id == scalar_id
    )

    class _PyQuokkaAmrCore(amr.AmrCore):
        def __init__(self) -> None:
            domain = simulation.domain
            ratios = amr.Vector_IntVect(
                [amr.IntVect(simulation.amr.refinement_ratio)]
                * simulation.amr.max_level
            )
            super().__init__(
                amr.RealBox(domain.lower[0], domain.upper[0]),
                simulation.amr.max_level,
                amr.Vector_int([domain.cells_tuple(1)[0]]),
                0,
                ratios,
                [int(domain.periodic[0])],
            )
            self.state_old: dict[int, Any] = {}
            self.state_new: dict[int, Any] = {}
            self.mesh_epoch = 0

        def _allocate(self, lev: int, time: float, ba: Any, dm: Any) -> None:
            old = amr.MultiFab(ba, dm, 1, ghost_cells)
            old.set_val(np.nan)
            geometry = self.geom(lev)
            generation = _LeaseGeneration()
            blocks: list[AMReXBlock] = []
            dx = (
                simulation.domain.upper[0] - simulation.domain.lower[0]
            ) / (simulation.domain.cells_tuple(1)[0] * (2**lev))
            for iterator in old:
                valid = iterator.tilebox()
                fab = iterator.fabbox()
                valid_lo = int(valid.small_end[0])
                valid_hi = int(valid.big_end[0])
                fab_lo = int(fab.small_end[0])
                start = valid_lo - fab_lo
                stop = start + valid_hi - valid_lo + 1
                raw = old.array(iterator).to_numpy(copy=False)
                view = raw[start:stop, 0, 0, 0]
                centers = simulation.domain.lower[0] + (
                    np.arange(valid_lo, valid_hi + 1, dtype=np.float64) + 0.5
                ) * dx
                blocks.append(
                    AMReXBlock(view, centers, (valid_lo, valid_hi), generation)
                )
            context = AMReXInitializationContext(
                level=lev, time=time, geometry=geometry, blocks=blocks
            )
            try:
                initial_condition(context)
            finally:
                context.invalidate()
            if old.contains_nan(0, 1, 0):
                raise ValueError(f"level {lev} initial condition left NaNs")
            old.fill_boundary(geometry.periodicity())
            self.state_old[lev] = old
            self.state_new[lev] = old.copy()

        def make_new_level_from_scratch(
            self, lev: int, time: float, ba: Any, dm: Any
        ) -> None:
            self._allocate(lev, time, ba, dm)

        def make_new_level_from_coarse(
            self, lev: int, time: float, ba: Any, dm: Any
        ) -> None:
            # Runtime regridding is outside the MVP.  This callback is still a
            # valid conservative level-creation seam for the initial time.
            if time != 0.0:
                raise RuntimeError("post-initialization level creation is deferred")
            self._allocate(lev, time, ba, dm)

        def remake_level(self, lev: int, time: float, ba: Any, dm: Any) -> None:
            raise RuntimeError("runtime regridding is disabled in the MVP")

        def clear_level(self, lev: int) -> None:
            for states in (self.state_old, self.state_new):
                state = states.pop(lev, None)
                if state is not None:
                    state.clear()

        def error_est(
            self, lev: int, tags: Any, time: float, ngrow: int
        ) -> None:
            policy = compiled.refinement_policy
            if policy is None:
                return
            cells = simulation.domain.cells_tuple(1)[0] * (2**lev)
            dx = (
                simulation.domain.upper[0] - simulation.domain.lower[0]
            ) / cells
            centers = simulation.domain.lower[0] + (
                np.arange(cells, dtype=np.float64) + 0.5
            ) * dx
            context = _PolicyContext(centers)
            try:
                policy(context)
                mask = context._tags.copy()
            finally:
                context.invalidate()
            tags.set_val(amr.TagBox.CLEAR)
            padded = np.concatenate(([False], mask, [False]))
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            for left, right in edges.reshape(-1, 2):
                region = amr.Box(amr.IntVect(int(left)), amr.IntVect(int(right - 1)))
                tags.set_val(amr.TagBox.SET, region, 0)

    return _PyQuokkaAmrCore()

