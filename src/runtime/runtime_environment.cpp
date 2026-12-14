// ABOUTME: Implements native AMReX initialization and deterministic teardown.
#include "runtime_environment.hpp"

#include <AMReX.H>

#include <string>
#include <vector>

namespace pyquokka::runtime {

RuntimeEnvironment::RuntimeEnvironment(int max_grid_size,
                                       bool enable_profiler) {
  if (amrex::Initialized()) {
    saved_throw_exception_ = amrex::system::throw_exception;
    saved_error_handler_ = amrex::system::error_handler;
    amrex::system::throw_exception = false;
    amrex::SetErrorHandler(nullptr);
    active_ = true;
    if (max_grid_size <= 0) {
      amrex::Abort("AMR maximum grid size must be positive");
    }
    return;
  }
  amrex::system::throw_exception = false;
  amrex::SetErrorHandler(nullptr);
  if (max_grid_size <= 0) {
    amrex::Abort("AMR maximum grid size must be positive");
  }
  std::vector<std::string> arguments{
      "pyquokka",
      "amrex.verbose=0",
      enable_profiler ? "tiny_profiler.enabled=1" : "tiny_profiler.enabled=0",
      enable_profiler ? "tiny_profiler.v=1" : "tiny_profiler.v=0",
      "amrex.throw_exception=0",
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
  amrex::system::throw_exception = false;
  amrex::SetErrorHandler(nullptr);
  owns_runtime_ = true;
  active_ = true;
}

RuntimeEnvironment::~RuntimeEnvironment() { close(); }

void RuntimeEnvironment::close() {
  if (!active_) {
    return;
  }
  if (amrex::Initialized()) {
    if (owns_runtime_) {
      amrex::Finalize();
    } else {
      amrex::system::throw_exception = saved_throw_exception_;
      amrex::SetErrorHandler(saved_error_handler_);
    }
  }
  owns_runtime_ = false;
  active_ = false;
}

bool RuntimeEnvironment::owns_runtime() const noexcept { return owns_runtime_; }

} // namespace pyquokka::runtime
