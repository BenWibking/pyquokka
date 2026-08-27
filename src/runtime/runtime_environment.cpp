// ABOUTME: Implements native AMReX initialization and deterministic teardown.
#include "runtime_environment.hpp"

#include <AMReX.H>
#include <mpi.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace pyquokka::runtime {

RuntimeEnvironment::RuntimeEnvironment(int max_grid_size) {
  if (max_grid_size <= 0) {
    throw std::invalid_argument("AMR maximum grid size must be positive");
  }
  if (amrex::Initialized()) {
    return;
  }
  // amrex::Finalize shuts down MPI when AMReX started MPI itself, and MPI
  // cannot be revived after MPI_Finalize. Start MPI here so repeated
  // in-process runs keep a live communicator; AMReX then never owns it.
  int mpi_initialized = 0;
  MPI_Initialized(&mpi_initialized);
  if (mpi_initialized == 0) {
    int argc = 0;
    char **argv = nullptr;
    MPI_Init(&argc, &argv);
  }
  std::vector<std::string> arguments{
      "pyquokka",
      "amrex.verbose=0",
      "tiny_profiler.enabled=0",
      "amrex.throw_exception=1",
      "amrex.signal_handling=0",
      "amr.max_grid_size=" + std::to_string(max_grid_size),
      "amr.blocking_factor=1",
      "amr.n_error_buf=0",
  };
  std::vector<char *> pointers;
  pointers.reserve(arguments.size() + 1);
  for (auto &argument : arguments) {
    pointers.push_back(argument.data());
  }
  pointers.push_back(nullptr);
  int argc = static_cast<int>(arguments.size());
  char **argv = pointers.data();
  amrex::Initialize(argc, argv);
  owns_runtime_ = true;
}

RuntimeEnvironment::~RuntimeEnvironment() { close(); }

void RuntimeEnvironment::close() {
  if (owns_runtime_ && amrex::Initialized()) {
    amrex::Finalize();
  }
  owns_runtime_ = false;
}

bool RuntimeEnvironment::owns_runtime() const noexcept { return owns_runtime_; }

} // namespace pyquokka::runtime
