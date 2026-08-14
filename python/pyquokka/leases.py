from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .errors import LeaseExpiredError


class _Generation:
    def __init__(self) -> None:
        self.active = True

    def check(self) -> None:
        if not self.active:
            raise LeaseExpiredError("this callback-scoped data lease has expired")

    def invalidate(self) -> None:
        self.active = False


@dataclass
class Block:
    _data: np.ndarray
    _centers: tuple[np.ndarray, ...]
    valid_box: tuple[int, int]
    _generation: _Generation

    @property
    def array(self) -> np.ndarray:
        self._generation.check()
        return self._data

    def cell_centers(self, direction: int) -> np.ndarray:
        self._generation.check()
        return self._centers[direction]


class InitializationContext:
    def __init__(
        self,
        *,
        level: int,
        time: float,
        array: np.ndarray,
        centers: tuple[np.ndarray, ...],
        geometry: object,
    ) -> None:
        self.level = level
        self.time = time
        self.geometry = geometry
        self.xp = np
        self._generation = _Generation()
        self._block = Block(
            _data=array,
            _centers=centers,
            valid_box=(0, array.size - 1),
            _generation=self._generation,
        )

    def blocks(self, include_ghosts: bool = False) -> Iterator[Block]:
        self._generation.check()
        if include_ghosts:
            raise ValueError("initialization leases expose valid cells only")
        yield self._block

    def invalidate(self) -> None:
        self._generation.invalidate()


class TaggingContext:
    def __init__(self, *, level: int, centers: tuple[np.ndarray, ...]) -> None:
        self.level = level
        self.xp = np
        self._generation = _Generation()
        self._centers = centers
        self._tags = np.zeros_like(centers[0], dtype=np.bool_)

    def cell_centers(self, direction: int) -> np.ndarray:
        self._generation.check()
        return self._centers[direction]

    def tag_where(self, mask: np.ndarray) -> None:
        self._generation.check()
        candidate = np.asarray(mask, dtype=np.bool_)
        if candidate.shape != self._tags.shape:
            raise ValueError("refinement mask shape does not match the valid cells")
        self._tags |= candidate

    @property
    def tags(self) -> np.ndarray:
        self._generation.check()
        return self._tags

    def invalidate(self) -> None:
        self._generation.invalidate()

