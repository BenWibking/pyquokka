// ABOUTME: Declares RAII ownership for process-wide AMReX runtime state.
#pragma once

#include <AMReX.H>

namespace pyquokka::runtime {

class RuntimeEnvironment {
public:
  explicit RuntimeEnvironment(int max_grid_size, bool enable_profiler = false);
  RuntimeEnvironment(RuntimeEnvironment const &) = delete;
  RuntimeEnvironment &operator=(RuntimeEnvironment const &) = delete;
  ~RuntimeEnvironment();

  void close();
  [[nodiscard]] bool owns_runtime() const noexcept;

private:
  bool owns_runtime_ = false;
  bool active_ = false;
  bool saved_throw_exception_ = false;
  amrex::ErrorHandler saved_error_handler_ = nullptr;
};

} // namespace pyquokka::runtime
