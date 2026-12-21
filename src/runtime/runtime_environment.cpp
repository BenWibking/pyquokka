// ABOUTME: Implements native AMReX initialization and deterministic teardown.
#include "runtime_environment.hpp"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <string>
#include <vector>

namespace pyquokka::runtime {

namespace {

[[noreturn]] void raise_fatal_error(char const *message) {
  throw FatalError(message != nullptr ? message : "fatal AMReX error");
}

} // namespace

RuntimeEnvironment::RuntimeEnvironment(int max_grid_size, bool enable_profiler,
                                       FatalErrorPolicy fatal_errors) {
  if (amrex::Initialized()) {
    saved_throw_exception_ = amrex::system::throw_exception;
    saved_error_handler_ = amrex::system::error_handler;
  } else {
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
    owns_runtime_ = true;
  }
  active_ = true;
  apply_fatal_error_policy(fatal_errors);
  if (max_grid_size <= 0) {
    // A throwing constructor skips the destructor, so release the runtime
    // state here before the error leaves.
    try {
      amrex::Abort("AMR maximum grid size must be positive");
    } catch (...) {
      close();
      throw;
    }
  }
}

void RuntimeEnvironment::apply_fatal_error_policy(
    FatalErrorPolicy fatal_errors) {
  // The rank count is known only once AMReX is initialized.
  raises_ = fatal_errors == FatalErrorPolicy::RaiseWhenSerial &&
            amrex::ParallelDescriptor::NProcs() == 1;
  amrex::system::throw_exception = false;
  // AMReX consults the error handler before any other fatal-error path.
  amrex::SetErrorHandler(raises_ ? &raise_fatal_error : nullptr);
}

RuntimeEnvironment::~RuntimeEnvironment() { close(); }

void RuntimeEnvironment::close() {
  if (!active_) {
    return;
  }
  if (amrex::Initialized()) {
    if (owns_runtime_) {
      amrex::Finalize();
      amrex::SetErrorHandler(nullptr);
    } else {
      amrex::system::throw_exception = saved_throw_exception_;
      amrex::SetErrorHandler(saved_error_handler_);
    }
  }
  owns_runtime_ = false;
  active_ = false;
  raises_ = false;
}

bool RuntimeEnvironment::owns_runtime() const noexcept { return owns_runtime_; }

bool RuntimeEnvironment::raises_fatal_errors() const noexcept {
  return raises_;
}

} // namespace pyquokka::runtime
