# ABOUTME: Keeps MPI alive across tests that repeatedly initialize and finalize AMReX.
# ABOUTME: Production code leaves MPI ownership to AMReX or the embedding application.
from mpi4py import MPI  # noqa: F401
