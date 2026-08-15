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
    """Create the C++ AmrCore driver after pyAMReX initialization."""
    from . import _native

    return _native.NativeAmrCore(simulation, compiled)
