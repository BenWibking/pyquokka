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

std::vector<amrex::Real>
local_diagnostic(pyquokka_diagnostic_api_v2 const &api,
                 pyquokka::compiler::InvocationBinding const &invocation,
                 amrex::MultiFab const &values,
                 amrex::iMultiFab const &included, amrex::Real cell_volume,
                 pyquokka_runtime_parameters_v2 parameters) {
  std::vector<amrex::Real> result(api.result_names.size, 0.0);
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
    std::vector<amrex::Real> local(result.size(), 0.0);
    int const status =
        api.reduce({reads.size(), reads.data()}, included_view, cell_volume,
                   parameters, local.data(), local.size());
    if (status != 0) {
      throw std::runtime_error(
          "native diagnostic reduction failed with status " +
          std::to_string(status));
    }
    for (std::size_t index = 0; index < result.size(); ++index) {
      result[index] += local[index];
    }
  }
  return result;
}

} // namespace

namespace pyquokka::runtime {

void invoke_operator_1d(compiler::InvocationBinding const &invocation,
                        amrex::MultiFab const &old_state,
                        amrex::MultiFab &next_state, amrex::MultiFab &face_flux,
                        amrex::Real dx, amrex::Real dt,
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
        {contributes.size(), contributes.data()}, dx, dt, parameters);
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
    amrex::Real coarse_cell_volume, pyquokka_runtime_parameters_v2 parameters) {
  auto const &api =
      component_api<pyquokka_diagnostic_api_v2>(invocation.api_address);
  if (api.reduce == nullptr || api.result_names.size == 0 ||
      api.result_names.data == nullptr) {
    throw std::invalid_argument("diagnostic registered an incomplete API");
  }
  std::vector<amrex::Real> result(api.result_names.size, 0.0);
  if (fine_state == nullptr) {
    amrex::iMultiFab included(coarse_state.boxArray(),
                              coarse_state.DistributionMap(), 1, 0);
    included.setVal(1);
    result = local_diagnostic(api, invocation, coarse_state, included,
                              coarse_cell_volume, parameters);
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
    result = local_diagnostic(api, invocation, coarse_state, coarse_included,
                              coarse_cell_volume, parameters);
    auto const fine_result = local_diagnostic(
        api, invocation, *fine_state, fine_included,
        coarse_cell_volume / static_cast<amrex::Real>(refinement_ratio),
        parameters);
    for (std::size_t index = 0; index < result.size(); ++index) {
      result[index] += fine_result[index];
    }
  }
  std::map<std::string, amrex::Real> named;
  for (std::size_t index = 0; index < result.size(); ++index) {
    amrex::ParallelDescriptor::ReduceRealSum(result[index]);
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
