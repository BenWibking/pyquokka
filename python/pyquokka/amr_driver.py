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
            raise LeaseExpiredError("this AMReX callback lease has expired")

    def invalidate(self) -> None:
        self.active = False


@dataclass
class AMReXBlock:
    _array: np.ndarray
    _centers: tuple[np.ndarray, ...]
    valid_box: tuple[tuple[int, ...], tuple[int, ...]]
    _generation: _LeaseGeneration

    @property
    def array(self) -> np.ndarray:
        self._generation.check()
        return self._array

    def cell_centers(self, direction: int) -> np.ndarray:
        self._generation.check()
        if direction < 0 or direction >= len(self._centers):
            raise IndexError("cell-center direction is outside the dimension")
        shape = [1] * self._array.ndim
        shape[direction] = self._centers[direction].size
        return self._centers[direction].reshape(shape)


class AMReXInitializationContext:
    def __init__(
        self, *, level: int, time: float, blocks: list[AMReXBlock]
    ) -> None:
        self.level = level
        self.time = time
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


@dataclass
class AMReXTaggingBlock:
    _array: np.ndarray | None
    _centers: tuple[np.ndarray, ...]
    valid_box: tuple[tuple[int, ...], tuple[int, ...]]
    _generation: _LeaseGeneration

    def __post_init__(self) -> None:
        shape = tuple(center.size for center in self._centers)
        self._tags = np.zeros(shape, dtype=np.bool_)

    @property
    def array(self) -> np.ndarray:
        self._generation.check()
        if self._array is None:
            raise AttributeError(
                "block.array is unavailable unless refinement_policy binds a field"
            )
        view = self._array.view()
        view.flags.writeable = False
        return view

    def cell_centers(self, direction: int) -> np.ndarray:
        self._generation.check()
        if direction < 0 or direction >= len(self._centers):
            raise IndexError("cell-center direction is outside the dimension")
        shape = [1] * self._tags.ndim
        shape[direction] = self._centers[direction].size
        return self._centers[direction].reshape(shape)

    def tag_where(self, mask: np.ndarray) -> None:
        self._generation.check()
        candidate = np.asarray(mask, dtype=np.bool_)
        if candidate.shape != self._tags.shape:
            raise ValueError("refinement mask shape does not match the block")
        self._tags |= candidate


class AMReXTaggingContext:
    def __init__(self, *, level: int, blocks: list[AMReXTaggingBlock]) -> None:
        self.level = level
        self.xp = np
        self._blocks = blocks
        self._generation = blocks[0]._generation if blocks else _LeaseGeneration()

    def blocks(self) -> Iterator[AMReXTaggingBlock]:
        self._generation.check()
        yield from self._blocks

    def invalidate(self) -> None:
        self._generation.invalidate()


def make_amr_core(compiled: Any):
    """Create the C++ AmrCore driver after RuntimeEnvironment initialization."""
    return compiled.backend.NativeAmrCore(compiled)
