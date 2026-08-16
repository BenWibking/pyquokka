// ABOUTME: Implements Python-agnostic AMReX data motion and plugin dispatch.
// ABOUTME: These operations are linked into libpyquokka_runtime, not the
// binding module.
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
#include <string>
#include <type_traits>

#ifdef AMREX_USE_MPI
#include <AMReX_ccse-mpi.H>
#endif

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

void accumulate_local_diagnostic(
    pyquokka_diagnostic_api_v2 const &api,
    pyquokka::compiler::InvocationBinding const &invocation,
    amrex::MultiFab const &values, amrex::iMultiFab const &included,
    amrex::Real cell_volume, pyquokka_runtime_parameters_v2 parameters,
    std::vector<amrex::Real> &accumulator) {
  for (amrex::MFIter iterator(values); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    std::vector<pyquokka_named_cell_read_view_1d_v2> reads;
    reads.reserve(invocation.reads.size());
    for (auto const &binding : invocation.reads) {
      require_binding(binding, values);
      reads.push_back(
          {binding.semantic_id.c_str(),
           pyquokka::RealCellReadView1D(
               valid_box,
               values.const_array(iterator, binding.component_offset),
               binding.components)});
    }
    pyquokka::CellMaskReadView1D const included_view(
        valid_box, included.const_array(iterator));
    int const status =
        api.accumulate({reads.size(), reads.data()}, included_view, cell_volume,
                       parameters, accumulator.data(), accumulator.size());
    if (status != 0) {
      throw std::runtime_error(
          "native diagnostic accumulation failed with status " +
          std::to_string(status));
    }
  }
}

} // namespace

namespace pyquokka::runtime {

amrex::Real operator_timestep_1d(compiler::InvocationBinding const &invocation,
                                 amrex::MultiFab const &state,
                                 pyquokka_task_context_1d_v2 context,
                                 pyquokka_runtime_parameters_v2 parameters) {
  auto const &api =
      component_api<pyquokka_operator_api_v2>(invocation.api_address);
  if (api.dt_constraint == nullptr) {
    throw std::invalid_argument("operator registered no timestep function");
  }
  amrex::Real constraint = std::numeric_limits<amrex::Real>::infinity();
  auto evaluate = [&](amrex::MFIter const *iterator) {
    std::vector<pyquokka_named_cell_read_view_1d_v2> reads;
    if (iterator != nullptr) {
      auto const valid_box = iterator->validbox();
      for (auto const &binding : invocation.reads) {
        require_binding(binding, state);
        if (state.nGrow() < binding.ghost_cells) {
          throw std::invalid_argument("operator read exceeds allocated ghosts");
        }
        reads.push_back(
            {binding.semantic_id.c_str(),
             pyquokka::RealCellReadView1D(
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

void invoke_operator_1d(compiler::InvocationBinding const &invocation,
                        amrex::MultiFab const &old_state,
                        amrex::MultiFab &next_state, amrex::MultiFab &face_flux,
                        pyquokka_task_context_1d_v2 context,
                        pyquokka_runtime_parameters_v2 parameters) {
  if (old_state.nComp() != next_state.nComp() ||
      old_state.nComp() != face_flux.nComp() ||
      old_state.boxArray() != next_state.boxArray() ||
      face_flux.boxArray() !=
          amrex::convert(old_state.boxArray(),
                         amrex::IntVect::TheDimensionVector(0))) {
    throw std::invalid_argument("incompatible MultiFab operator bindings");
  }
  auto const &api =
      component_api<pyquokka_operator_api_v2>(invocation.api_address);
  if (api.advance == nullptr) {
    throw std::invalid_argument("operator registered no advance function");
  }
  for (amrex::MFIter iterator(old_state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    auto const flux_box = amrex::surroundingNodes(valid_box, 0);
    std::vector<pyquokka_named_cell_read_view_1d_v2> reads;
    std::vector<pyquokka_named_cell_write_view_1d_v2> creates;
    std::vector<pyquokka_named_face_flux_view_1d_v2> contributes;
    for (auto const &binding : invocation.reads) {
      require_binding(binding, old_state);
      if (old_state.nGrow() < binding.ghost_cells) {
        throw std::invalid_argument("operator read exceeds allocated ghosts");
      }
      auto const region = amrex::grow(valid_box, binding.ghost_cells);
      reads.push_back(
          {binding.semantic_id.c_str(),
           pyquokka::RealCellReadView1D(
               region,
               old_state.const_array(iterator, binding.component_offset),
               binding.components)});
    }
    for (auto const &binding : invocation.creates) {
      require_binding(binding, next_state);
      creates.push_back(
          {binding.semantic_id.c_str(),
           pyquokka::RealCellWriteView1D(
               valid_box, next_state.array(iterator, binding.component_offset),
               binding.components)});
    }
    for (auto const &binding : invocation.contributes) {
      require_binding(binding, face_flux);
      contributes.push_back(
          {binding.semantic_id.c_str(),
           pyquokka::RealFaceFluxView1D(
               flux_box, face_flux.array(iterator, binding.component_offset),
               binding.components)});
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

void fill_patch_two_levels_1d(
    amrex::MultiFab &fine_state, amrex::Real time, amrex::MultiFab &coarse_old,
    amrex::Real coarse_old_time, amrex::MultiFab &coarse_new,
    amrex::Real coarse_new_time, amrex::Real fine_time,
    amrex::Geometry const &coarse_geometry,
    amrex::Geometry const &fine_geometry, int refinement_ratio) {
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
    condition.setLo(0, amrex::BCType::int_dir);
    condition.setHi(0, amrex::BCType::int_dir);
  }
  amrex::PhysBCFunctNoOp coarse_boundary;
  amrex::PhysBCFunctNoOp fine_boundary;
  amrex::FillPatchTwoLevels(fine_state, time, coarse_sources, coarse_times,
                            fine_sources, fine_times, 0, 0, components,
                            coarse_geometry, fine_geometry, coarse_boundary, 0,
                            fine_boundary, 0, amrex::IntVect(refinement_ratio),
                            &amrex::cell_cons_interp, boundary_conditions, 0);
}

void average_down_1d(amrex::MultiFab const &fine_state,
                     amrex::MultiFab &coarse_state,
                     amrex::Geometry const &fine_geometry,
                     amrex::Geometry const &coarse_geometry,
                     int refinement_ratio) {
  amrex::average_down(fine_state, coarse_state, fine_geometry, coarse_geometry,
                      0, fine_state.nComp(), amrex::IntVect(refinement_ratio));
}

std::map<std::string, amrex::Real> evaluate_diagnostic_1d(
    compiler::InvocationBinding const &invocation,
    amrex::MultiFab const &coarse_state, amrex::MultiFab const *fine_state,
    amrex::Geometry const &coarse_geometry, int refinement_ratio,
    amrex::Real coarse_cell_volume, pyquokka_runtime_parameters_v2 parameters,
    std::span<std::byte> diagnostic_state) {
  auto const &api =
      component_api<pyquokka_diagnostic_api_v2>(invocation.api_address);
  if (api.accumulator_size == 0 || api.initialize_accumulator == nullptr ||
      api.accumulate == nullptr || api.combine == nullptr ||
      api.finalize == nullptr || api.result_names.size == 0 ||
      api.result_names.data == nullptr ||
      diagnostic_state.size() != api.state_size) {
    throw std::invalid_argument("diagnostic registered an incomplete API");
  }
  std::vector<amrex::Real> local(api.accumulator_size);
  if (api.initialize_accumulator(parameters, local.data(), local.size()) != 0) {
    throw std::runtime_error("diagnostic accumulator initialization failed");
  }
  if (fine_state == nullptr) {
    amrex::iMultiFab included(coarse_state.boxArray(),
                              coarse_state.DistributionMap(), 1, 0);
    included.setVal(1);
    accumulate_local_diagnostic(api, invocation, coarse_state, included,
                                coarse_cell_volume, parameters, local);
  } else {
    if (refinement_ratio <= 0) {
      throw std::invalid_argument("refinement ratio must be positive");
    }
    auto coarse_included = amrex::makeFineMask(
        coarse_state, fine_state->boxArray(), amrex::IntVect(refinement_ratio),
        coarse_geometry.periodicity(), 1, 0);
    amrex::iMultiFab fine_included(fine_state->boxArray(),
                                   fine_state->DistributionMap(), 1, 0);
    fine_included.setVal(1);
    accumulate_local_diagnostic(api, invocation, coarse_state, coarse_included,
                                coarse_cell_volume, parameters, local);
    accumulate_local_diagnostic(api, invocation, *fine_state, fine_included,
                                coarse_cell_volume /
                                    static_cast<amrex::Real>(refinement_ratio),
                                parameters, local);
  }

  std::vector<amrex::Real> accumulator(api.accumulator_size);
  if (api.initialize_accumulator(parameters, accumulator.data(),
                                 accumulator.size()) != 0) {
    throw std::runtime_error("diagnostic accumulator initialization failed");
  }
#ifdef AMREX_USE_MPI
  int const ranks = amrex::ParallelDescriptor::NProcs();
  std::vector<amrex::Real> gathered(local.size() *
                                    static_cast<std::size_t>(ranks));
  static_assert(std::is_same_v<amrex::Real, double>);
  MPI_Allgather(local.data(), static_cast<int>(local.size()), MPI_DOUBLE,
                gathered.data(), static_cast<int>(local.size()), MPI_DOUBLE,
                amrex::ParallelDescriptor::Communicator());
  for (int rank = 0; rank < ranks; ++rank) {
    auto const *other =
        gathered.data() + static_cast<std::size_t>(rank) * local.size();
    if (api.combine(accumulator.data(), other, accumulator.size()) != 0) {
      throw std::runtime_error("diagnostic accumulator combination failed");
    }
  }
#else
  if (api.combine(accumulator.data(), local.data(), accumulator.size()) != 0) {
    throw std::runtime_error("diagnostic accumulator combination failed");
  }
#endif

  std::vector<amrex::Real> result(api.result_names.size, 0.0);
  if (api.finalize(accumulator.data(), accumulator.size(), parameters,
                   diagnostic_state.data(), diagnostic_state.size(),
                   result.data(), result.size()) != 0) {
    throw std::runtime_error("diagnostic finalization failed");
  }
  std::map<std::string, amrex::Real> named;
  for (std::size_t index = 0; index < result.size(); ++index) {
    if (api.result_names.data[index] == nullptr ||
        !named.emplace(api.result_names.data[index], result[index]).second) {
      throw std::invalid_argument("diagnostic result names must be unique");
    }
  }
  return named;
}

FluxRegister1D::FluxRegister1D(amrex::MultiFab const &fine_state,
                               int refinement_ratio)
    : register_(fine_state.boxArray(), fine_state.DistributionMap(),
                amrex::IntVect(refinement_ratio), fine_state.nComp(), 1),
      components_(fine_state.nComp()) {
  if (refinement_ratio <= 0) {
    throw std::invalid_argument("refinement ratio must be positive");
  }
  reset();
}

void FluxRegister1D::reset() { register_.setVal(0.0); }

void FluxRegister1D::add_coarse(amrex::MultiFab const &flux, amrex::Real dt) {
  register_.CrseInit(flux, 0, 0, 0, components_, -dt,
                     amrex::FluxRegister::COPY);
}

void FluxRegister1D::add_fine(amrex::MultiFab const &flux, amrex::Real dt) {
  register_.FineAdd(flux, 0, 0, 0, components_, dt);
}

void FluxRegister1D::reflux(amrex::MultiFab &coarse_state,
                            amrex::Geometry const &coarse_geometry) {
  register_.Reflux(coarse_state, 1.0, 0, 0, components_, coarse_geometry);
}

} // namespace pyquokka::runtime
