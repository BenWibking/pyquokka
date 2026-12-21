// ABOUTME: Declares Python-agnostic AMReX execution primitives used by the runtime.
// ABOUTME: Compiled-component dispatch and AMR data motion use typed C++ components.
#pragma once

#include <AMReX_BCRec.H>
#include <AMReX_Interpolater.H>
#include <AMReX.H>

#include "graph.hpp"
#include "synchronized_hierarchy.hpp"

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <pyquokka/source/v1/plugin.hpp>

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace pyquokka::runtime {

// Contract sentinel auditing: poisons out-of-footprint read ghosts, undeclared
// read components, and output contribution buffers with quiet NaN before
// invoking operator callbacks, then verifies declared outputs are finite and
// undeclared output components were not written. Enabled by default in Debug
// builds (!NDEBUG), or when PYQUOKKA_AUDIT_CONTRACTS=1 or overridden via
// set_contract_auditing().
[[nodiscard]] bool contract_auditing_enabled() noexcept;
void set_contract_auditing(std::optional<bool> override_enabled) noexcept;

class ScopedContractAudit {
public:
  explicit ScopedContractAudit(bool enabled) noexcept;
  ~ScopedContractAudit() noexcept;
  ScopedContractAudit(ScopedContractAudit const &) = delete;
  ScopedContractAudit &operator=(ScopedContractAudit const &) = delete;

private:
  std::optional<bool> previous_;
};

void validate_operator_invocation(plugin::Component const *component,
                                  std::string_view task_id);
void validate_diagnostic_component(plugin::Component const *component);
[[nodiscard]] std::size_t
diagnostic_state_size(plugin::Component const *component);
void initialize_diagnostic_state(plugin::Component const *component,
                                 plugin::RuntimeParameterSpan parameters,
                                 std::span<std::byte> state);

void invoke_operator(compiler::InvocationBinding const &invocation,
                     amrex::MultiFab const &old_state,
                     amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> face_flux,
                     amrex::MultiFab &cell_source,
                     plugin::TaskContext context,
                     plugin::RuntimeParameterSpan parameters);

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
                              plugin::TaskContext context,
                              plugin::RuntimeParameterSpan parameters);

void fill_patch_two_levels(amrex::MultiFab &fine_state, amrex::Real time,
                           amrex::MultiFab &coarse_old,
                           amrex::Real coarse_old_time,
                           amrex::MultiFab &coarse_new,
                           amrex::Real coarse_new_time, amrex::Real fine_time,
                           amrex::Geometry const &coarse_geometry,
                           amrex::Geometry const &fine_geometry,
                           int refinement_ratio,
                           amrex::Interpolater &interpolater,
                           amrex::Vector<amrex::BCRec> const &boundary_conditions);

void average_down(amrex::MultiFab const &fine_state,
                  amrex::MultiFab &coarse_state,
                  amrex::Geometry const &fine_geometry,
                  amrex::Geometry const &coarse_geometry, int refinement_ratio);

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
                    plugin::RuntimeParameterSpan parameters,
                    std::span<std::byte> diagnostic_state);

} // namespace pyquokka::runtime
