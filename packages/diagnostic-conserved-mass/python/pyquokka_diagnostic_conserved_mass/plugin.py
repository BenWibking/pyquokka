from __future__ import annotations

from pathlib import Path

from pyquokka.plugins import PluginDistribution
import pyquokka_diagnostic_conserved_mass


def descriptor() -> PluginDistribution:
    directories = [
        Path(root) / "_native" for root in pyquokka_diagnostic_conserved_mass.__path__
    ]
    candidates = sorted(
        candidate
        for directory in directories
        for candidate in directory.glob("libpyquokka_diagnostic_conserved_mass.*")
    )
    if len(candidates) != 1:
        raise RuntimeError(f"expected one native diagnostic DSO in {directories}")
    return PluginDistribution("pyquokka-diagnostic-conserved-mass", candidates[0])
