// ABOUTME: Implements Python-agnostic AMReX data motion and component dispatch.
// ABOUTME: These operations are compiled into the same build as source plugins.
#include "amr_execution.hpp"

#include <AMReX_BC_TYPES.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Gpu.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PhysBCFunct.H>

#include <limits>
#include <memory>
#include <string>

namespace {

void require_binding(pyquokka::compiler::ResourceBinding const &binding,
                     amrex::MultiFab const &values) {
  if (binding.bundle != "cell_state" && binding.bundle != "face_flux") {
    throw std::invalid_argument("unsupported runtime bundle " + binding.bundle);
  }
  if (binding.component_offset < 0 || binding.components <= 0 ||
      binding.component_offset + binding.components > values.nComp()) {
    throw std::invalid_argument("runtime resource slice is outside its bundle");
  }
}

std::map<std::string, amrex::Real>
name_diagnostic_results(pyquokka_string_span_v1 names,
                        std::vector<amrex::Real> const &values) {
  if (names.size != values.size() || (names.size != 0 && names.data == nullptr))
    throw std::invalid_argument("diagnostic result schema is invalid");
  std::map<std::string, amrex::Real> named;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (names.data[index] == nullptr ||
        !named.emplace(names.data[index], values[index]).second) {
      throw std::invalid_argument("diagnostic result names must be unique");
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
    throw std::invalid_argument("diagnostic hierarchy is invalid");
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
    throw std::invalid_argument("diagnostic registered an incomplete API");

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
        throw std::invalid_argument("diagnostic read exceeds allocated ghosts");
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
  int const status = api.evaluate(
      &hierarchy, parameters, next_state.empty() ? nullptr : next_state.data(),
      next_state.size(), results.data(), results.size());
  amrex::Gpu::streamSynchronize();
  if (status != 0)
    throw std::runtime_error("diagnostic evaluation failed with status " +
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
    throw std::invalid_argument("operator registered no timestep function");
  }
  amrex::Real constraint = std::numeric_limits<amrex::Real>::infinity();
  auto evaluate = [&](amrex::MFIter const *iterator) {
    std::vector<pyquokka_named_cell_read_view_v1> reads;
    if (iterator != nullptr) {
      auto const valid_box = iterator->validbox();
      for (auto const &binding : invocation.reads) {
        require_binding(binding, state);
        if (state.nGrow() < binding.ghost_cells) {
          throw std::invalid_argument("operator read exceeds allocated ghosts");
        }
        reads.push_back(
            {binding.semantic_type_id.c_str(),
             pyquokka::RealCellReadView(
                 amrex::grow(valid_box, binding.ghost_cells),
                 state.const_array(*iterator, binding.component_offset),
                 binding.components)});
      }
    }
    constraint =
        std::min(constraint, api.dt_constraint({reads.size(), reads.data()},
                                               context, parameters));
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
                     amrex::MultiFab &next_state,
                     amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> face_flux,
                     pyquokka_task_context_v1 context,
                     pyquokka_runtime_parameters_v1 parameters) {
  if (old_state.nComp() != next_state.nComp() ||
      old_state.boxArray() != next_state.boxArray()) {
    throw std::invalid_argument("incompatible MultiFab operator bindings");
  }
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const *flux = face_flux[direction];
    if (flux == nullptr || old_state.nComp() != flux->nComp() ||
        flux->boxArray() !=
            amrex::convert(old_state.boxArray(),
                           amrex::IntVect::TheDimensionVector(direction))) {
      throw std::invalid_argument("incompatible directional flux binding");
    }
  }
  auto const &api =
      component_api<pyquokka_operator_api_v1>(invocation.api_address);
  if (api.advance == nullptr) {
    throw std::invalid_argument("operator registered no advance function");
  }
  for (amrex::MFIter iterator(old_state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    std::vector<pyquokka_named_cell_read_view_v1> reads;
    std::vector<pyquokka_named_cell_write_view_v1> creates;
    std::vector<pyquokka_named_face_flux_view_v1> contributes;
    for (auto const &binding : invocation.reads) {
      require_binding(binding, old_state);
      if (old_state.nGrow() < binding.ghost_cells) {
        throw std::invalid_argument("operator read exceeds allocated ghosts");
      }
      auto const region = amrex::grow(valid_box, binding.ghost_cells);
      reads.push_back(
          {binding.semantic_type_id.c_str(),
           pyquokka::RealCellReadView(
               region,
               old_state.const_array(iterator, binding.component_offset),
               binding.components)});
    }
    for (auto const &binding : invocation.creates) {
      require_binding(binding, next_state);
      creates.push_back(
          {binding.semantic_type_id.c_str(),
           pyquokka::RealCellWriteView(
               valid_box, next_state.array(iterator, binding.component_offset),
               binding.components)});
    }
    for (auto const &binding : invocation.contributes) {
      for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        auto &flux = *face_flux[direction];
        require_binding(binding, flux);
        auto const flux_box = amrex::surroundingNodes(valid_box, direction);
        contributes.push_back(
            {binding.semantic_type_id.c_str(),
             pyquokka::RealFaceFluxView(
                 flux_box, flux.array(iterator, binding.component_offset),
                 binding.components, direction)});
      }
    }
    int const status = api.advance(
        {reads.size(), reads.data()}, {creates.size(), creates.data()},
        {contributes.size(), contributes.data()}, context, parameters);
    if (status != 0) {
      throw std::runtime_error("native MultiFab advance failed with status " +
                               std::to_string(status));
    }
  }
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
    throw std::invalid_argument("refinement ratio must be positive");
  }
  amrex::Vector<amrex::MultiFab *> coarse_sources{&coarse_old, &coarse_new};
  amrex::Vector<amrex::Real> coarse_times{coarse_old_time, coarse_new_time};
  amrex::Vector<amrex::MultiFab *> fine_sources{&fine_state};
  amrex::Vector<amrex::Real> fine_times{fine_time};
  int const components = fine_state.nComp();
  if (components <= 0 || coarse_old.nComp() != components ||
      coarse_new.nComp() != components) {
    throw std::invalid_argument("fill patch state bundles are incompatible");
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
    throw std::invalid_argument("diagnostic registered an incomplete API");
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
    throw std::invalid_argument("diagnostic state size mismatch");
  if (api.state_size != 0 &&
      api.initialize_state(parameters, state.data(), state.size()) != 0)
    throw std::runtime_error("diagnostic state initialization failed");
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
                amrex::IntVect(refinement_ratio), fine_state.nComp(), 1),
      components_(fine_state.nComp()) {
  if (refinement_ratio <= 0) {
    throw std::invalid_argument("refinement ratio must be positive");
  }
  reset();
}

void FluxRegister::reset() { register_.setVal(0.0); }

void FluxRegister::add_coarse(amrex::MultiFab const &flux, int direction,
                              amrex::Real time_face_area) {
  register_.CrseInit(flux, direction, 0, 0, components_, -time_face_area,
                     amrex::FluxRegister::COPY);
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
