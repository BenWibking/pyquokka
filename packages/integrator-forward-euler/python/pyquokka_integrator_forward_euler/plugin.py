from __future__ import annotations

from pathlib import Path

from pyquokka.plugins import PluginDistribution
import pyquokka_integrator_forward_euler


def descriptor() -> PluginDistribution:
    directories = [
        Path(root) / "_native" for root in pyquokka_integrator_forward_euler.__path__
    ]
    candidates = sorted(
        candidate
        for directory in directories
        for candidate in directory.glob("libpyquokka_integrator_forward_euler.*")
    )
    if len(candidates) != 1:
        raise RuntimeError(f"expected one native integrator DSO in {directories}")
    return PluginDistribution("pyquokka-integrator-forward-euler", candidates[0])
