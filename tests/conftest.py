# ABOUTME: Keeps MPI alive across tests that repeatedly initialize and finalize AMReX.
# ABOUTME: Production code leaves MPI ownership to AMReX or the embedding application.
from mpi4py import MPI  # noqa: F401

import os

from hypothesis import settings

# Per-commit runs stay fast; HYPOTHESIS_PROFILE=thorough searches much longer.
settings.register_profile("default", max_examples=100, deadline=None)
settings.register_profile("thorough", max_examples=5000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
