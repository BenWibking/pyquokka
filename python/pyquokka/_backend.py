"""Select a single AMReX runtime per process, without loading it on import."""

from __future__ import annotations

import os
from importlib import import_module
from importlib.util import find_spec
from threading import Lock
from types import ModuleType

from .errors import ContractError

_active: ModuleType | None = None
_lock = Lock()


def available_dimensions() -> tuple[int, ...]:
    """Return installed spatial dimensions without initializing a backend."""
    return tuple(
        dim for dim in (1, 2) if find_spec(f"{__package__}._native_{dim}d") is not None
    )


def native_backend(dimension: int | None = None) -> ModuleType:
    """Select on first use. Never swap out live C++ types or AMReX state."""
    global _active
    with _lock:
        if _active is not None:
            if dimension is not None and dimension != _active.spacedim:
                raise ContractError(
                    f"This process already uses the {_active.spacedim}D backend; "
                    f"use a separate process for {dimension}D"
                )
            return _active

        installed = available_dimensions()
        if not installed:
            raise ContractError(
                "No PyQuokka backend installed; run `make` in the Nix shell"
            )
        if dimension is None:
            # Catalog/identity queries with no simulation default to the first build.
            default = os.environ.get("PYQUOKKA_SPACEDIM", str(installed[0]))
            if default not in ("1", "2"):
                raise ContractError("PYQUOKKA_SPACEDIM must be 1 or 2")
            dimension = int(default)
        if dimension not in installed:
            choices = ", ".join(f"{dim}D" for dim in installed)
            raise ContractError(
                f"No {dimension}D PyQuokka backend installed (available: {choices}); "
                "run `make` for both dimensions"
            )
        _active = import_module(f"._native_{dimension}d", __package__)
        return _active
