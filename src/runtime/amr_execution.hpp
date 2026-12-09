// ABOUTME: Declares Python-agnostic AMReX execution primitives used by the
// runtime. ABOUTME: Compiled-component dispatch and AMR data motion live here.
#pragma once

#include <AMReX.H>

#include "graph.hpp"

#include <AMReX_FluxRegister.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <pyquokka/source/v1/types.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace pyquokka::runtime {

template <typename Api> Api const &component_api(std::uintptr_t address) {
  if (address == 0) {
    amrex::Abort("compiled component has no invocation table");
  }
  auto const &api = *reinterpret_cast<Api const *>(address);
  return api;
}

void validate_diagnostic_api(std::uintptr_t address);
[[nodiscard]] std::size_t diagnostic_state_size(std::uintptr_t address);
void initialize_diagnostic_state(std::uintptr_t address,
                                 pyquokka_runtime_parameters_v1 parameters,
                                 std::span<std::byte> state);

void invoke_operator(compiler::InvocationBinding const &invocation,
                     amrex::MultiFab const &old_state,
                     amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> face_flux,
                     amrex::MultiFab &cell_source,
                     pyquokka_task_context_v1 context,
                     pyquokka_runtime_parameters_v1 parameters);

void apply_stage_update(
    amrex::MultiFab const &step_start, amrex::MultiFab const &stage_input,
    amrex::MultiFab &stage_output,
    amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> face_flux,
    amrex::MultiFab const &cell_source, amrex::Geometry const &geometry,
    amrex::Real dt, amrex::Real start_weight, amrex::Real input_weight,
    amrex::Real rhs_weight);

inline void apply_stage_update(
    amrex::MultiFab const &old_state, amrex::MultiFab &next_state,
    amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> face_flux,
    amrex::MultiFab const &cell_source, amrex::Geometry const &geometry,
    amrex::Real dt) {
  apply_stage_update(old_state, old_state, next_state, face_flux, cell_source,
                     geometry, dt, 0.0, 1.0, 1.0);
}

amrex::Real operator_timestep(compiler::InvocationBinding const &invocation,
                              amrex::MultiFab const &state,
                              pyquokka_task_context_v1 context,
                              pyquokka_runtime_parameters_v1 parameters);

void fill_patch_two_levels(amrex::MultiFab &fine_state, amrex::Real time,
                           amrex::MultiFab &coarse_old,
                           amrex::Real coarse_old_time,
                           amrex::MultiFab &coarse_new,
                           amrex::Real coarse_new_time, amrex::Real fine_time,
                           amrex::Geometry const &coarse_geometry,
                           amrex::Geometry const &fine_geometry,
                           int refinement_ratio);

void average_down(amrex::MultiFab const &fine_state,
                  amrex::MultiFab &coarse_state,
                  amrex::Geometry const &fine_geometry,
                  amrex::Geometry const &coarse_geometry, int refinement_ratio);

class SynchronizedHierarchyView;

// Coverage masks are owned by a single diagnostic batch, so regridding cannot
// leave a persistent mask cache stale. Field aliases remain invocation-local.
class DiagnosticBatch {
public:
  explicit DiagnosticBatch(SynchronizedHierarchyView const &hierarchy);
  SynchronizedHierarchyView const &hierarchy() const { return hierarchy_; }
  amrex::iMultiFab const &mask(int level) const { return *masks_.at(level); }

private:
  SynchronizedHierarchyView const &hierarchy_;
  std::vector<std::unique_ptr<amrex::iMultiFab>> masks_;
};

std::map<std::string, amrex::Real>
evaluate_diagnostic(compiler::InvocationBinding const &invocation,
                    DiagnosticBatch const &batch,
                    pyquokka_runtime_parameters_v1 parameters,
                    std::span<std::byte> diagnostic_state);

class FluxRegister {
public:
  FluxRegister(amrex::MultiFab const &fine_state, int refinement_ratio,
               int fine_level);

  void reset();
  void add_coarse(amrex::MultiFab const &flux, int direction,
                  amrex::Real time_face_area);
  void add_fine(amrex::MultiFab const &flux, int direction,
                amrex::Real time_face_area);
  void reflux(amrex::MultiFab &coarse_state,
              amrex::Geometry const &coarse_geometry);

private:
  amrex::FluxRegister register_;
  int components_ = 0;
};

} // namespace pyquokka::runtime
