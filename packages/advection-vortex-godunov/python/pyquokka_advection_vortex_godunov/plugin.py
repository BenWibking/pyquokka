from __future__ import annotations

from pathlib import Path

from pyquokka.plugins import PluginDistribution
import pyquokka_advection_vortex_godunov


def descriptor() -> PluginDistribution:
    directories = [
        Path(root) / "_native"
        for root in pyquokka_advection_vortex_godunov.__path__
    ]
    candidates = sorted(
        candidate
        for directory in directories
        for candidate in directory.glob("libpyquokka_advection_vortex_godunov.*")
    )
    if len(candidates) != 1:
        raise RuntimeError(f"expected one native vortex DSO in {directories}")
    return PluginDistribution(
        "pyquokka-advection-vortex-godunov", candidates[0]
    )
