// ABOUTME: Implements Python-agnostic AMReX data motion and component dispatch.
// ABOUTME: These operations are compiled into the same build as source plugins.
#include "amr_execution.hpp"

#include <AMReX.H>

#include <AMReX_BC_TYPES.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Gpu.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PhysBCFunct.H>

#include <cmath>
#include <limits>
#include <memory>
#include <string>

namespace {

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

std::map<std::string, amrex::Real>
name_diagnostic_results(pyquokka_string_span_v1 names,
                        std::vector<amrex::Real> const &values) {
  if (names.size != values.size() || (names.size != 0 && names.data == nullptr))
    amrex::Abort("diagnostic result schema is invalid");
  std::map<std::string, amrex::Real> named;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (names.data[index] == nullptr ||
        !named.emplace(names.data[index], values[index]).second) {
      amrex::Abort("diagnostic result names must be unique");
    }
  }
  return named;
}

void validate_diagnostic_hierarchy(
    std::vector<amrex::MultiFab const *> const &states,
    std::vector<amrex::Geometry const *> const &geometries,
    int refinement_ratio) {
  if (states.empty() || states.size() != geometries.size() ||
      std::any_of(states.begin(), states.end(),
                  [](auto const *state) { return state == nullptr; }) ||
      std::any_of(geometries.begin(), geometries.end(),
                  [](auto const *geometry) { return geometry == nullptr; }) ||
      refinement_ratio <= 0) {
    amrex::Abort("diagnostic hierarchy is invalid");
  }
}

std::map<std::string, amrex::Real>
evaluate_diagnostic_v1(pyquokka_diagnostic_api_v1 const &api,
                       pyquokka::compiler::InvocationBinding const &invocation,
                       std::vector<amrex::MultiFab const *> const &states,
                       std::vector<amrex::Geometry const *> const &geometries,
                       int refinement_ratio,
                       pyquokka_runtime_parameters_v1 parameters,
                       std::span<std::byte> diagnostic_state) {
  validate_diagnostic_hierarchy(states, geometries, refinement_ratio);
  if (api.evaluate == nullptr || api.result_names.size == 0 ||
      api.result_names.data == nullptr ||
      diagnostic_state.size() != api.state_size)
    amrex::Abort("diagnostic registered an incomplete API");

  std::vector<std::unique_ptr<amrex::iMultiFab>> masks;
  std::vector<std::vector<std::unique_ptr<amrex::MultiFab>>> level_aliases;
  std::vector<std::vector<pyquokka_named_multifab_read_v1>> level_reads;
  std::vector<pyquokka_diagnostic_level_v1> levels;
  masks.reserve(states.size());
  level_aliases.reserve(states.size());
  level_reads.reserve(states.size());
  levels.reserve(states.size());
  for (std::size_t level = 0; level < states.size(); ++level) {
    auto const &state = *states[level];
    if (level + 1 < states.size()) {
      masks.push_back(std::make_unique<amrex::iMultiFab>(
          amrex::makeFineMask(state, states[level + 1]->boxArray(),
                              amrex::IntVect(refinement_ratio),
                              geometries[level]->periodicity(), 1, 0)));
    } else {
      masks.push_back(std::make_unique<amrex::iMultiFab>(
          state.boxArray(), state.DistributionMap(), 1, 0));
      masks.back()->setVal(1);
    }
    auto &aliases = level_aliases.emplace_back();
    aliases.reserve(invocation.reads.size());
    auto &reads = level_reads.emplace_back();
    reads.reserve(invocation.reads.size());
    for (auto const &binding : invocation.reads) {
      require_binding(binding, state);
      if (state.nGrow() < binding.ghost_cells)
        amrex::Abort("diagnostic read exceeds allocated ghosts");
      aliases.push_back(std::make_unique<amrex::MultiFab>(
          state, amrex::make_alias, binding.component_offset,
          binding.components));
      reads.push_back({binding.semantic_type_id.c_str(), aliases.back().get(),
                       0, binding.components});
    }
    amrex::Real volume = 1.0;
    auto const spacing = geometries[level]->CellSizeArray();
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis)
      volume *= spacing[axis];
    levels.push_back({static_cast<int>(level),
                      {reads.size(), reads.data()},
                      masks.back().get(),
                      geometries[level],
                      volume});
  }

  pyquokka_diagnostic_hierarchy_v1 const hierarchy{
      {levels.size(), levels.data()}, refinement_ratio};
  std::vector<amrex::Real> results(api.result_names.size, 0.0);
  std::vector<std::byte> next_state(diagnostic_state.begin(),
                                    diagnostic_state.end());
  int status;
  try {
    status = api.evaluate(&hierarchy, parameters,
                          next_state.empty() ? nullptr : next_state.data(),
                          next_state.size(), results.data(), results.size());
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
  if (status != 0)
    amrex::Abort("diagnostic " + invocation.task_id + " failed with status " +
                 std::to_string(status));
  auto named = name_diagnostic_results(api.result_names, results);
  std::copy(next_state.begin(), next_state.end(), diagnostic_state.begin());
  return named;
}

} // namespace

namespace pyquokka::runtime {

amrex::Real operator_timestep(compiler::InvocationBinding const &invocation,
                              amrex::MultiFab const &state,
                              pyquokka_task_context_v1 context,
                              pyquokka_runtime_parameters_v1 parameters) {
  auto const &api =
      component_api<pyquokka_operator_api_v1>(invocation.api_address);
  if (api.dt_constraint == nullptr) {
    amrex::Abort("operator registered no timestep function");
  }
  amrex::Real constraint = std::numeric_limits<amrex::Real>::infinity();
  auto evaluate = [&](amrex::MFIter const *iterator) {
    std::vector<pyquokka_named_cell_read_view_v1> reads;
    if (iterator != nullptr) {
      auto const valid_box = iterator->validbox();
      for (auto const &binding : invocation.reads) {
        require_binding(binding, state);
        if (state.nGrow() < binding.ghost_cells) {
          amrex::Abort("operator read exceeds allocated ghosts");
        }
        reads.push_back(
            {binding.semantic_type_id.c_str(),
             pyquokka::RealCellReadView(
                 amrex::grow(valid_box, binding.ghost_cells),
                 state.const_array(*iterator, binding.component_offset),
                 binding.components)});
      }
    }
    amrex::Real candidate;
    try {
      candidate =
          api.dt_constraint({reads.size(), reads.data()}, context, parameters);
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
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      evaluate(&iterator);
    }
  }
  amrex::ParallelDescriptor::ReduceRealMin(constraint);
  return constraint;
}

void invoke_operator(compiler::InvocationBinding const &invocation,
                     amrex::MultiFab const &old_state,
                     amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> face_flux,
                     amrex::MultiFab &cell_source,
                     pyquokka_task_context_v1 context,
                     pyquokka_runtime_parameters_v1 parameters) {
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
  auto const &api =
      component_api<pyquokka_operator_api_v1>(invocation.api_address);
  if (api.evaluate_rhs == nullptr) {
    amrex::Abort("operator registered no right-hand-side function");
  }
  for (amrex::MFIter iterator(old_state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    std::vector<pyquokka_named_cell_read_view_v1> reads;
    std::vector<pyquokka_named_face_flux_view_v1> flux_contributions;
    std::vector<pyquokka_named_cell_source_view_v1> source_contributions;
    for (auto const &binding : invocation.reads) {
      require_binding(binding, old_state);
      if (old_state.nGrow() < binding.ghost_cells) {
        amrex::Abort("operator read exceeds allocated ghosts");
      }
      auto const region = amrex::grow(valid_box, binding.ghost_cells);
      reads.push_back(
          {binding.semantic_type_id.c_str(),
           pyquokka::RealCellReadView(
               region,
               old_state.const_array(iterator, binding.component_offset),
               binding.components)});
    }
    for (auto const &binding : invocation.flux_contributions) {
      for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        auto &flux = *face_flux[direction];
        require_binding(binding, flux);
        auto const flux_box = amrex::surroundingNodes(valid_box, direction);
        flux_contributions.push_back(
            {binding.semantic_type_id.c_str(),
             pyquokka::RealFaceFluxView(
                 flux_box, flux.array(iterator, binding.component_offset),
                 binding.components, direction)});
      }
    }
    for (auto const &binding : invocation.source_contributions) {
      require_binding(binding, cell_source);
      source_contributions.push_back(
          {binding.semantic_type_id.c_str(),
           pyquokka::RealCellWriteView(
               valid_box, cell_source.array(iterator, binding.component_offset),
               binding.components)});
    }
    int status;
    try {
      status = api.evaluate_rhs(
          {reads.size(), reads.data()},
          {flux_contributions.size(), flux_contributions.data()},
          {source_contributions.size(), source_contributions.data()}, context,
          parameters);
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
          amrex::Real divergence =
              (flux[0](i + 1, j, k, n) - flux[0](i, j, k, n)) / dx[0];
#if (AMREX_SPACEDIM == 2)
          divergence += (flux[1](i, j + 1, k, n) - flux[1](i, j, k, n)) / dx[1];
#endif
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
                           int refinement_ratio) {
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
  amrex::Vector<amrex::BCRec> boundary_conditions(components);
  for (auto &condition : boundary_conditions) {
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
      condition.setLo(direction, amrex::BCType::int_dir);
      condition.setHi(direction, amrex::BCType::int_dir);
    }
  }
  amrex::PhysBCFunctNoOp coarse_boundary;
  amrex::PhysBCFunctNoOp fine_boundary;
  amrex::FillPatchTwoLevels(fine_state, time, coarse_sources, coarse_times,
                            fine_sources, fine_times, 0, 0, components,
                            coarse_geometry, fine_geometry, coarse_boundary, 0,
                            fine_boundary, 0, amrex::IntVect(refinement_ratio),
                            &amrex::cell_cons_interp, boundary_conditions, 0);
}

void average_down(amrex::MultiFab const &fine_state,
                  amrex::MultiFab &coarse_state,
                  amrex::Geometry const &fine_geometry,
                  amrex::Geometry const &coarse_geometry,
                  int refinement_ratio) {
  amrex::average_down(fine_state, coarse_state, fine_geometry, coarse_geometry,
                      0, fine_state.nComp(), amrex::IntVect(refinement_ratio));
}

void validate_diagnostic_api(std::uintptr_t address) {
  auto const &api = component_api<pyquokka_diagnostic_api_v1>(address);
  if (api.evaluate == nullptr || api.result_names.size == 0 ||
      api.result_names.data == nullptr ||
      (api.state_size != 0 && api.initialize_state == nullptr))
    amrex::Abort("diagnostic registered an incomplete API");
}

std::size_t diagnostic_state_size(std::uintptr_t address) {
  validate_diagnostic_api(address);
  return component_api<pyquokka_diagnostic_api_v1>(address).state_size;
}

void initialize_diagnostic_state(std::uintptr_t address,
                                 pyquokka_runtime_parameters_v1 parameters,
                                 std::span<std::byte> state) {
  validate_diagnostic_api(address);
  auto const &api = component_api<pyquokka_diagnostic_api_v1>(address);
  if (state.size() != api.state_size)
    amrex::Abort("diagnostic state size mismatch");
  try {
    if (api.state_size != 0 &&
        api.initialize_state(parameters, state.data(), state.size()) != 0)
      amrex::Abort("diagnostic state initialization failed");
  } catch (std::exception const &error) {
    amrex::Abort(std::string("diagnostic state initialization failed: ") +
                 error.what());
  } catch (...) {
    amrex::Abort(
        "diagnostic state initialization failed with an unknown exception");
  }
}

std::map<std::string, amrex::Real>
evaluate_diagnostic(compiler::InvocationBinding const &invocation,
                    std::vector<amrex::MultiFab const *> const &states,
                    std::vector<amrex::Geometry const *> const &geometries,
                    int refinement_ratio,
                    pyquokka_runtime_parameters_v1 parameters,
                    std::span<std::byte> diagnostic_state) {
  validate_diagnostic_api(invocation.api_address);
  return evaluate_diagnostic_v1(
      component_api<pyquokka_diagnostic_api_v1>(invocation.api_address),
      invocation, states, geometries, refinement_ratio, parameters,
      diagnostic_state);
}

FluxRegister::FluxRegister(amrex::MultiFab const &fine_state,
                           int refinement_ratio)
    : register_(fine_state.boxArray(), fine_state.DistributionMap(),
                amrex::IntVect(refinement_ratio), 1, fine_state.nComp()),
      components_(fine_state.nComp()) {
  if (refinement_ratio <= 0) {
    amrex::Abort("refinement ratio must be positive");
  }
  reset();
}

void FluxRegister::reset() { register_.setVal(0.0); }

void FluxRegister::add_coarse(amrex::MultiFab const &flux, int direction,
                              amrex::Real time_face_area) {
  register_.CrseInit(flux, direction, 0, 0, components_, -time_face_area,
                     amrex::FluxRegister::ADD);
}

void FluxRegister::add_fine(amrex::MultiFab const &flux, int direction,
                            amrex::Real time_face_area) {
  register_.FineAdd(flux, direction, 0, 0, components_, time_face_area);
}

void FluxRegister::reflux(amrex::MultiFab &coarse_state,
                          amrex::Geometry const &coarse_geometry) {
  register_.Reflux(coarse_state, 1.0, 0, 0, components_, coarse_geometry);
}

} // namespace pyquokka::runtime
