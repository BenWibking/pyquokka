# ABOUTME: Keeps MPI alive across tests that repeatedly initialize and finalize AMReX.
# ABOUTME: Production code leaves MPI ownership to AMReX or the embedding application.
from mpi4py import MPI  # noqa: F401

import os

import pytest
from hypothesis import settings

# Per-commit runs stay fast; HYPOTHESIS_PROFILE=thorough searches much longer.
settings.register_profile("default", max_examples=100, deadline=None)
settings.register_profile("thorough", max_examples=5000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--dimension",
        action="store",
        type=int,
        choices=(1, 2),
        default=None,
        help="Select the AMReX backend dimension for this pytest process.",
    )


def pytest_configure(config: pytest.Config) -> None:
    dimension = config.getoption("--dimension")
    if dimension is not None:
        from pyquokka._backend import native_backend

        native_backend(dimension)
