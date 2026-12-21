// ABOUTME: Declares RAII ownership for process-wide AMReX runtime state.
#pragma once

#include <AMReX.H>

#include <stdexcept>

namespace pyquokka::runtime {

// How amrex::Abort(), amrex::Error() and failed AMReX assertions end a run
// while a RuntimeEnvironment is active (ADR 0006).
enum class FatalErrorPolicy {
  // Print the message and abort the process and the MPI job. The default, and
  // the only behavior on jobs with more than one rank.
  Abort,
  // Throw FatalError on a single-rank job; abort on any other job. An
  // exception on one rank of a larger job would leave the others blocked in
  // their next collective.
  RaiseWhenSerial,
};

// A fatal runtime error reported as an exception. The run that threw it must
// be torn down: hierarchy and session state are unspecified afterwards.
class FatalError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class RuntimeEnvironment {
public:
  explicit RuntimeEnvironment(
      int max_grid_size, bool enable_profiler = false,
      FatalErrorPolicy fatal_errors = FatalErrorPolicy::Abort);
  RuntimeEnvironment(RuntimeEnvironment const &) = delete;
  RuntimeEnvironment &operator=(RuntimeEnvironment const &) = delete;
  ~RuntimeEnvironment();

  void close();
  [[nodiscard]] bool owns_runtime() const noexcept;
  // True when fatal errors throw FatalError instead of aborting.
  [[nodiscard]] bool raises_fatal_errors() const noexcept;

private:
  void apply_fatal_error_policy(FatalErrorPolicy fatal_errors);

  bool owns_runtime_ = false;
  bool active_ = false;
  bool raises_ = false;
  bool saved_throw_exception_ = false;
  amrex::ErrorHandler saved_error_handler_ = nullptr;
};

} // namespace pyquokka::runtime
