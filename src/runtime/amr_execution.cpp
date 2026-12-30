// ABOUTME: Implements Python-agnostic AMReX data motion and direct C++ component dispatch.
// ABOUTME: Hoists binding checks and view vectors outside MFIter loops.
#include "amr_execution.hpp"
#include "boundary_fill.hpp"
#include "runtime_environment.hpp"
#include "synchronized_hierarchy.hpp"

#include <AMReX.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Gpu.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>

namespace {

// Distinctive quiet-NaN payload used by contract auditing so writes of any
// finite value, infinity, or different NaN to an undeclared output slice are
// detected.
constexpr std::uint64_t audit_sentinel_bits = 0x7ff800000000cafeULL;

[[nodiscard]] amrex::Real audit_sentinel_value() noexcept {
  if constexpr (sizeof(amrex::Real) == sizeof(std::uint64_t)) {
    return std::bit_cast<amrex::Real>(audit_sentinel_bits);
  } else {
    return std::numeric_limits<amrex::Real>::quiet_NaN();
  }
}

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
is_audit_sentinel(amrex::Real value) noexcept {
  if constexpr (sizeof(amrex::Real) == sizeof(std::uint64_t)) {
    return std::bit_cast<std::uint64_t>(value) == audit_sentinel_bits;
  } else {
    return std::isnan(value);
  }
}

// -1 = unset (use env / build default), 0 = forced off, 1 = forced on.
std::atomic<int> audit_override{-1};

[[nodiscard]] std::optional<bool> parse_audit_env() noexcept {
  char const *value = std::getenv("PYQUOKKA_AUDIT_CONTRACTS");
  if (value == nullptr) {
    return std::nullopt;
  }
  std::string_view const sv(value);
  if (sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON") {
    return true;
  }
  if (sv == "0" || sv == "false" || sv == "FALSE" || sv == "off" ||
      sv == "OFF") {
    return false;
  }
  return std::nullopt;
}

[[nodiscard]] amrex::IntVect
ghost_intvect(pyquokka::compiler::ResourceBinding const &binding) noexcept {
  if (binding.ghost_axes.size() == AMREX_SPACEDIM) {
    return amrex::IntVect(
        AMREX_D_DECL(binding.ghost_axes[0], binding.ghost_axes[1],
                     binding.ghost_axes[2]));
  }
  return amrex::IntVect(binding.ghost_cells);
}

[[nodiscard]] amrex::MultiFab build_audited_read_state(
    amrex::MultiFab const &state,
    std::vector<pyquokka::compiler::ResourceBinding> const &reads) {
  int max_read_ghost = 0;
  for (auto const &binding : reads) {
    auto const gv = ghost_intvect(binding);
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      max_read_ghost = std::max(max_read_ghost, gv[axis]);
    }
  }
  int const audit_ngrow = std::max(state.nGrow(), max_read_ghost + 1);
  amrex::MultiFab audited(state.boxArray(), state.DistributionMap(),
                          state.nComp(), audit_ngrow);
  audited.setVal(audit_sentinel_value(), 0, state.nComp(), audit_ngrow);
  for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    auto const src = state.const_array(iterator);
    auto const dst = audited.array(iterator);
    for (auto const &binding : reads) {
      auto const region = amrex::grow(valid_box, ghost_intvect(binding));
      int const offset = binding.component_offset;
      int const count = binding.components;
      amrex::ParallelFor(
          region, count,
          [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
            dst(i, j, k, offset + n) = src(i, j, k, offset + n);
          });
    }
  }
  amrex::Gpu::streamSynchronize();
  return audited;
}

[[nodiscard]] bool has_non_finite_in_box(amrex::Array4<amrex::Real const> arr,
                                         amrex::Box const &box, int offset,
                                         int count) {
  amrex::ReduceOps<amrex::ReduceOpMax> reduce_ops;
  amrex::ReduceData<int> reduce_data(reduce_ops);
  reduce_ops.eval(
      box, count, reduce_data,
      [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept
          -> amrex::GpuTuple<int> {
        return {!std::isfinite(arr(i, j, k, offset + n)) ? 1 : 0};
      });
  return amrex::get<0>(reduce_data.value()) != 0;
}

[[nodiscard]] bool has_modified_sentinel_in_box(
    amrex::Array4<amrex::Real const> arr, amrex::Box const &box,
    int component) {
  amrex::ReduceOps<amrex::ReduceOpMax> reduce_ops;
  amrex::ReduceData<int> reduce_data(reduce_ops);
  reduce_ops.eval(
      box, reduce_data,
      [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
          -> amrex::GpuTuple<int> {
        return {!is_audit_sentinel(arr(i, j, k, component)) ? 1 : 0};
      });
  return amrex::get<0>(reduce_data.value()) != 0;
}

void zero_component_in_box(amrex::Array4<amrex::Real> arr,
                           amrex::Box const &box, int component) {
  amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    arr(i, j, k, component) = 0.0;
  });
}

pyquokka::plugin::Component const &
require_component(pyquokka::plugin::Component const *component) {
  if (component == nullptr) {
    amrex::Abort("compiled component has no invocation table");
  }
  return *component;
}

void require_binding(pyquokka::compiler::ResourceBinding const &binding,
                     amrex::MultiFab const &values) {
  if (binding.bundle != "cell_state" && binding.bundle != "face_flux" &&
      binding.bundle != "cell_source") {
    amrex::Abort("unsupported runtime bundle " + binding.bundle);
  }
  if (binding.component_offset < 0 || binding.components <= 0 ||
      binding.component_offset + binding.components > values.nComp()) {
    amrex::Abort("runtime resource slice is outside its bundle");
  }
}

void require_read_bindings(
    std::vector<pyquokka::compiler::ResourceBinding> const &reads,
    amrex::MultiFab const &state) {
  auto const allocated = state.nGrowVect();
  for (auto const &binding : reads) {
    require_binding(binding, state);
    auto const required = ghost_intvect(binding);
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      if (allocated[axis] < required[axis]) {
        amrex::Abort("operator read exceeds allocated ghosts");
      }
    }
  }
}

} // namespace

namespace pyquokka::runtime {

bool contract_auditing_enabled() noexcept {
  int const current = audit_override.load(std::memory_order_relaxed);
  if (current >= 0) {
    return current != 0;
  }
  if (auto const env = parse_audit_env()) {
    return *env;
  }
#ifndef NDEBUG
  return true;
#else
  return false;
#endif
}

void set_contract_auditing(std::optional<bool> override_enabled) noexcept {
  int const encoded = override_enabled ? (*override_enabled ? 1 : 0) : -1;
  audit_override.store(encoded, std::memory_order_relaxed);
}

ScopedContractAudit::ScopedContractAudit(bool enabled) noexcept {
  int const previous = audit_override.exchange(enabled ? 1 : 0,
                                               std::memory_order_relaxed);
  if (previous >= 0) {
    previous_ = (previous != 0);
  }
}

ScopedContractAudit::~ScopedContractAudit() noexcept {
  set_contract_auditing(previous_);
}

void validate_operator_invocation(plugin::Component const *component,
                                  std::string_view task_id) {
  auto const &resolved = require_component(component);
  auto const *task = resolved.find_task(task_id);
  if (task == nullptr || !task->has_timestep() || !task->has_evaluate_rhs()) {
    amrex::Abort("operator registered an incomplete API");
  }
}

void validate_diagnostic_component(plugin::Component const *component) {
  auto const &resolved = require_component(component);
  if (!resolved.has_diagnostic_callback() ||
      resolved.diagnostic_result_names().empty() ||
      (resolved.diagnostic_state_size() != 0 &&
       !resolved.has_diagnostic_initializer())) {
    amrex::Abort("diagnostic registered an incomplete API");
  }
}

std::size_t diagnostic_state_size(plugin::Component const *component) {
  validate_diagnostic_component(component);
  return component->diagnostic_state_size();
}

void initialize_diagnostic_state(plugin::Component const *component,
                                 plugin::RuntimeParameterSpan parameters,
                                 std::span<std::byte> state) {
  validate_diagnostic_component(component);
  try {
    component->initialize_diagnostic_state(parameters, state);
  } catch (FatalError const &) {
    throw;
  } catch (std::exception const &error) {
    amrex::Abort(std::string("diagnostic state initialization failed: ") +
                 error.what());
  } catch (...) {
    amrex::Abort(
        "diagnostic state initialization failed with an unknown exception");
  }
}

amrex::Real operator_timestep(compiler::InvocationBinding const &invocation,
                              amrex::MultiFab const &state,
                              plugin::TaskContext context,
                              plugin::RuntimeParameterSpan parameters) {
  auto const &component = require_component(invocation.component);
  if (context.stage_time.valid() && context.stage_time.level != context.level) {
    amrex::Abort("operator timestep invocation has mismatched stage-time level");
  }
  require_read_bindings(invocation.reads, state);

  bool const audit = contract_auditing_enabled() && !invocation.reads.empty();
  std::optional<amrex::MultiFab> audited_state;
  if (audit) {
    audited_state.emplace(build_audited_read_state(state, invocation.reads));
  }
  amrex::MultiFab const &effective_state = audit ? *audited_state : state;

  amrex::Real constraint = std::numeric_limits<amrex::Real>::infinity();
  std::vector<plugin::NamedCellReadView> reads;
  reads.reserve(invocation.reads.size());
  auto evaluate = [&](amrex::MFIter const *iterator) {
    reads.clear();
    if (iterator != nullptr) {
      auto const valid_box = iterator->validbox();
      for (auto const &binding : invocation.reads) {
        reads.push_back(
            {binding.semantic_type_id,
             pyquokka::RealCellReadView(
                 amrex::grow(valid_box, ghost_intvect(binding)),
                 effective_state.const_array(*iterator,
                                             binding.component_offset),
                 binding.components)});
      }
    }
    amrex::Real candidate;
    try {
      candidate = component.invoke_timestep(reads, context, parameters);
    } catch (FatalError const &) {
      throw;
    } catch (std::exception const &error) {
      amrex::Abort("timestep callback " + invocation.task_id +
                   " failed: " + error.what());
      return;
    } catch (...) {
      amrex::Abort("timestep callback " + invocation.task_id +
                   " failed with an unknown exception");
      return;
    }
    // Positive infinity means this task imposes no constraint. NaNs must not
    // disappear inside std::min or an MPI reduction.
    if (std::isnan(candidate) || candidate <= 0.0) {
      amrex::Abort("task " + invocation.task_id +
                   " produced an invalid timestep on level " +
                   std::to_string(context.level));
    }
    constraint = std::min(constraint, candidate);
  };
  if (invocation.reads.empty()) {
    evaluate(nullptr);
  } else {
    for (amrex::MFIter iterator(effective_state); iterator.isValid();
         ++iterator) {
      evaluate(&iterator);
    }
  }
  amrex::ParallelDescriptor::ReduceRealMin(constraint);
  return constraint;
}

void invoke_operator(compiler::InvocationBinding const &invocation,
                     amrex::MultiFab const &old_state,
                     amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> face_flux,
                     amrex::MultiFab &cell_source, plugin::TaskContext context,
                     plugin::RuntimeParameterSpan parameters) {
  if (old_state.nComp() != cell_source.nComp() ||
      old_state.boxArray() != cell_source.boxArray()) {
    amrex::Abort("incompatible MultiFab operator bindings");
  }
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const *flux = face_flux[direction];
    if (flux == nullptr || old_state.nComp() != flux->nComp() ||
        flux->boxArray() !=
            amrex::convert(old_state.boxArray(),
                           amrex::IntVect::TheDimensionVector(direction))) {
      amrex::Abort("incompatible directional flux binding");
    }
  }
  auto const &component = require_component(invocation.component);
  if (context.stage_time.valid() && context.stage_time.level != context.level) {
    amrex::Abort("operator invocation has mismatched stage-time level");
  }
  require_read_bindings(invocation.reads, old_state);
  for (auto const &binding : invocation.flux_contributions) {
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
      require_binding(binding, *face_flux[direction]);
    }
  }
  for (auto const &binding : invocation.source_contributions) {
    require_binding(binding, cell_source);
  }

  bool const audit = contract_auditing_enabled();
  std::optional<amrex::MultiFab> audited_state;
  std::vector<bool> declared_flux;
  std::vector<bool> declared_source;
  if (audit) {
    audited_state.emplace(build_audited_read_state(old_state, invocation.reads));
    int const ncomp = old_state.nComp();
    declared_flux.assign(static_cast<std::size_t>(ncomp), false);
    declared_source.assign(static_cast<std::size_t>(ncomp), false);
    for (auto const &binding : invocation.flux_contributions) {
      for (int c = binding.component_offset;
           c < binding.component_offset + binding.components; ++c) {
        declared_flux[static_cast<std::size_t>(c)] = true;
      }
    }
    for (auto const &binding : invocation.source_contributions) {
      for (int c = binding.component_offset;
           c < binding.component_offset + binding.components; ++c) {
        declared_source[static_cast<std::size_t>(c)] = true;
      }
    }
    amrex::Real const sentinel = audit_sentinel_value();
    cell_source.setVal(sentinel);
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
      face_flux[direction]->setVal(sentinel);
    }
  }
  amrex::MultiFab const &effective_state = audit ? *audited_state : old_state;

  std::vector<plugin::NamedCellReadView> reads;
  std::vector<plugin::NamedFaceFluxView> flux_contributions;
  std::vector<plugin::NamedCellSourceView> source_contributions;
  reads.reserve(invocation.reads.size());
  flux_contributions.reserve(invocation.flux_contributions.size() *
                             AMREX_SPACEDIM);
  source_contributions.reserve(invocation.source_contributions.size());

  for (amrex::MFIter iterator(effective_state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    reads.clear();
    flux_contributions.clear();
    source_contributions.clear();
    for (auto const &binding : invocation.reads) {
      auto const region = amrex::grow(valid_box, ghost_intvect(binding));
      reads.push_back(
          {binding.semantic_type_id,
           pyquokka::RealCellReadView(
               region,
               effective_state.const_array(iterator, binding.component_offset),
               binding.components)});
    }
    for (auto const &binding : invocation.flux_contributions) {
      for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        auto &flux = *face_flux[direction];
        auto const flux_box = amrex::surroundingNodes(valid_box, direction);
        flux_contributions.push_back(
            {binding.semantic_type_id,
             pyquokka::RealFaceFluxView(
                 flux_box, flux.array(iterator, binding.component_offset),
                 binding.components, direction)});
      }
    }
    for (auto const &binding : invocation.source_contributions) {
      source_contributions.push_back(
          {binding.semantic_type_id,
           pyquokka::RealCellWriteView(
               valid_box, cell_source.array(iterator, binding.component_offset),
               binding.components)});
    }
    int status = 0;
    try {
      status = component.invoke_rhs(reads, flux_contributions,
                                    source_contributions, context, parameters);
    } catch (FatalError const &) {
      throw;
    } catch (std::exception const &error) {
      amrex::Abort("right-hand-side callback " + invocation.task_id +
                   " failed: " + error.what());
      return;
    } catch (...) {
      amrex::Abort("right-hand-side callback " + invocation.task_id +
                   " failed with an unknown exception");
      return;
    }
    if (status != 0) {
      amrex::Abort("task " + invocation.task_id + " failed on level " +
                   std::to_string(context.level) + ", rank " +
                   std::to_string(amrex::ParallelDescriptor::MyProc()) +
                   ", status " + std::to_string(status));
    }

    if (audit) {
      for (auto const &binding : invocation.flux_contributions) {
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
          auto const flux_box = amrex::surroundingNodes(valid_box, direction);
          if (has_non_finite_in_box(face_flux[direction]->const_array(iterator),
                                    flux_box, binding.component_offset,
                                    binding.components)) {
            amrex::Abort(
                "contract audit: task " + invocation.task_id +
                " produced non-finite flux for " + binding.semantic_type_id +
                " (direction " + std::to_string(direction) +
                "; possible unwritten flux or out-of-footprint ghost read)");
          }
        }
      }
      for (auto const &binding : invocation.source_contributions) {
        if (has_non_finite_in_box(cell_source.const_array(iterator), valid_box,
                                  binding.component_offset,
                                  binding.components)) {
          amrex::Abort(
              "contract audit: task " + invocation.task_id +
              " produced non-finite local source for " +
              binding.semantic_type_id +
              " (possible unwritten source or out-of-footprint ghost read)");
        }
      }
      int const ncomp = old_state.nComp();
      for (int c = 0; c < ncomp; ++c) {
        if (!declared_flux[static_cast<std::size_t>(c)]) {
          for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
            auto const flux_box = amrex::surroundingNodes(valid_box, direction);
            if (has_modified_sentinel_in_box(
                    face_flux[direction]->const_array(iterator), flux_box, c)) {
              amrex::Abort("contract audit: task " + invocation.task_id +
                           " wrote undeclared flux component " +
                           std::to_string(c) + " (direction " +
                           std::to_string(direction) + ")");
            }
            zero_component_in_box(face_flux[direction]->array(iterator),
                                  flux_box, c);
          }
        }
        if (!declared_source[static_cast<std::size_t>(c)]) {
          if (has_modified_sentinel_in_box(cell_source.const_array(iterator),
                                           valid_box, c)) {
            amrex::Abort("contract audit: task " + invocation.task_id +
                         " wrote undeclared local source component " +
                         std::to_string(c));
          }
          zero_component_in_box(cell_source.array(iterator), valid_box, c);
        }
      }
      amrex::Gpu::streamSynchronize();
    }
  }
}

void apply_stage_update(
    amrex::MultiFab const &step_start, amrex::MultiFab const &stage_input,
    amrex::MultiFab &stage_output,
    amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> face_flux,
    amrex::MultiFab const &cell_source, amrex::Geometry const &geometry,
    amrex::Real dt, amrex::Real start_weight, amrex::Real input_weight,
    amrex::Real rhs_weight) {
  if (dt < 0.0 || step_start.nComp() != stage_input.nComp() ||
      step_start.nComp() != stage_output.nComp() ||
      step_start.nComp() != cell_source.nComp() ||
      step_start.boxArray() != stage_input.boxArray() ||
      step_start.boxArray() != stage_output.boxArray() ||
      step_start.boxArray() != cell_source.boxArray()) {
    amrex::Abort("incompatible finite-volume stage update");
  }
  auto const dx = geometry.CellSizeArray();
  for (amrex::MFIter iterator(step_start); iterator.isValid(); ++iterator) {
    auto const valid = iterator.validbox();
    auto const start_values = step_start.const_array(iterator);
    auto const input_values = stage_input.const_array(iterator);
    auto const source_values = cell_source.const_array(iterator);
    auto const output_values = stage_output.array(iterator);
    amrex::GpuArray<amrex::Array4<amrex::Real const>, AMREX_SPACEDIM> flux{};
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
      if (face_flux[direction] == nullptr) {
        amrex::Abort("finite-volume update has a null face flux");
      }
      flux[direction] = face_flux[direction]->const_array(iterator);
    }
    int const components = step_start.nComp();
    amrex::ParallelFor(
        valid, components,
        [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
          amrex::Real const divergence = AMREX_D_TERM(
              (flux[0](i + 1, j, k, n) - flux[0](i, j, k, n)) / dx[0],
              +(flux[1](i, j + 1, k, n) - flux[1](i, j, k, n)) / dx[1],
              +(flux[2](i, j, k + 1, n) - flux[2](i, j, k, n)) / dx[2]);
          output_values(i, j, k, n) =
              start_weight * start_values(i, j, k, n) +
              input_weight * input_values(i, j, k, n) +
              rhs_weight * dt * (source_values(i, j, k, n) - divergence);
        });
  }
  amrex::Gpu::streamSynchronize();
}

void fill_patch_two_levels(amrex::MultiFab &fine_state, amrex::Real time,
                           amrex::MultiFab &coarse_old,
                           amrex::Real coarse_old_time,
                           amrex::MultiFab &coarse_new,
                           amrex::Real coarse_new_time, amrex::Real fine_time,
                           amrex::Geometry const &coarse_geometry,
                           amrex::Geometry const &fine_geometry,
                           int refinement_ratio,
                           amrex::Interpolater &interpolater,
                           BoundaryRules const &boundary_rules) {
  if (refinement_ratio <= 0) {
    amrex::Abort("refinement ratio must be positive");
  }
  amrex::Vector<amrex::MultiFab *> coarse_sources{&coarse_old, &coarse_new};
  amrex::Vector<amrex::Real> coarse_times{coarse_old_time, coarse_new_time};
  amrex::Vector<amrex::MultiFab *> fine_sources{&fine_state};
  amrex::Vector<amrex::Real> fine_times{fine_time};
  int const components = fine_state.nComp();
  if (components <= 0 || coarse_old.nComp() != components ||
      coarse_new.nComp() != components) {
    amrex::Abort("fill patch state bundles are incompatible");
  }
  PhysicalBoundary coarse_boundary(coarse_geometry, boundary_rules);
  PhysicalBoundary fine_boundary(fine_geometry, boundary_rules);
  amrex::FillPatchTwoLevels(fine_state, time, coarse_sources, coarse_times,
                            fine_sources, fine_times, 0, 0, components,
                            coarse_geometry, fine_geometry, coarse_boundary, 0,
                            fine_boundary, 0, amrex::IntVect(refinement_ratio),
                            &interpolater, boundary_rules.conditions, 0);
}

void average_down(amrex::MultiFab const &fine_state,
                  amrex::MultiFab &coarse_state,
                  amrex::Geometry const &fine_geometry,
                  amrex::Geometry const &coarse_geometry,
                  int refinement_ratio) {
  amrex::average_down(fine_state, coarse_state, fine_geometry, coarse_geometry,
                      0, fine_state.nComp(), amrex::IntVect(refinement_ratio));
}

DiagnosticBatch::DiagnosticBatch(SynchronizedHierarchyView const &hierarchy)
    : hierarchy_(hierarchy) {
  for (int level = 0; level < hierarchy.level_count(); ++level) {
    auto const &state = hierarchy.state(level);
    if (level + 1 < hierarchy.level_count()) {
      masks_.push_back(std::make_unique<amrex::iMultiFab>(
          amrex::makeFineMask(state, hierarchy.state(level + 1).boxArray(),
                              amrex::IntVect(hierarchy.refinement_ratio()),
                              hierarchy.geometry(level).periodicity(), 1, 0)));
    } else {
      masks_.push_back(std::make_unique<amrex::iMultiFab>(
          state.boxArray(), state.DistributionMap(), 1, 0));
      masks_.back()->setVal(1);
    }
  }
}

std::map<std::string, amrex::Real>
evaluate_diagnostic(compiler::InvocationBinding const &invocation,
                    DiagnosticBatch const &batch,
                    plugin::RuntimeParameterSpan parameters,
                    std::span<std::byte> diagnostic_state) {
  validate_diagnostic_component(invocation.component);
  auto const &view = batch.hierarchy();
  auto const count = view.level_count();

  std::vector<std::vector<std::unique_ptr<amrex::MultiFab>>> level_aliases;
  std::vector<std::vector<plugin::NamedMultiFabRead>> level_reads;
  std::vector<plugin::DiagnosticLevelData> levels;
  level_aliases.reserve(count);
  level_reads.reserve(count);
  levels.reserve(count);
  for (int level = 0; level < count; ++level) {
    auto const &state = view.state(level);
    auto &aliases = level_aliases.emplace_back();
    aliases.reserve(invocation.reads.size());
    auto &reads = level_reads.emplace_back();
    reads.reserve(invocation.reads.size());
    for (auto const &binding : invocation.reads) {
      require_binding(binding, state);
      if (state.nGrow() < binding.ghost_cells) {
        amrex::Abort("diagnostic read exceeds allocated ghosts");
      }
      aliases.push_back(std::make_unique<amrex::MultiFab>(
          state, amrex::make_alias, binding.component_offset,
          binding.components));
      reads.push_back(
          {binding.semantic_type_id, aliases.back().get(), 0,
           binding.components});
    }
    amrex::Real volume = 1.0;
    auto const spacing = view.geometry(level).CellSizeArray();
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      volume *= spacing[axis];
    }
    levels.push_back({level, reads, &batch.mask(level), &view.geometry(level),
                      volume});
  }

  std::vector<plugin::NamedBoundaryOutflow> outflow;
  outflow.reserve(invocation.reads.size());
  constexpr std::size_t sides = 2 * AMREX_SPACEDIM;
  std::span<amrex::Real const> const totals(view.boundary_ledger().totals());
  for (auto const &binding : invocation.reads) {
    if (binding.component_offset < 0 || binding.components < 0) {
      amrex::Abort("diagnostic boundary outflow binding has negative extent");
    }
    auto const start =
        static_cast<std::size_t>(binding.component_offset) * sides;
    auto const count = static_cast<std::size_t>(binding.components) * sides;
    if (start > totals.size() || count > totals.size() - start) {
      amrex::Abort("diagnostic boundary outflow slice exceeds ledger bounds");
    }
    outflow.push_back({binding.semantic_type_id, totals.subspan(start, count)});
  }

  plugin::DiagnosticHierarchy const hierarchy{levels, view.refinement_ratio(),
                                              outflow};
  std::map<std::string, amrex::Real> named;
  try {
    named = invocation.component->invoke_diagnostic(hierarchy, parameters,
                                                    diagnostic_state);
  } catch (FatalError const &) {
    throw;
  } catch (std::exception const &error) {
    amrex::Abort("diagnostic callback " + invocation.task_id +
                 " failed: " + error.what());
    return {};
  } catch (...) {
    amrex::Abort("diagnostic callback " + invocation.task_id +
                 " failed with an unknown exception");
    return {};
  }
  amrex::Gpu::streamSynchronize();
  return named;
}

} // namespace pyquokka::runtime
