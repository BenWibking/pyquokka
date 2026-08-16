// ABOUTME: Implements Python-agnostic AMReX data motion and plugin dispatch.
// ABOUTME: These operations are linked into libpyquokka_runtime, not the
// binding module.
#include "amr_execution.hpp"

#include <AMReX_BC_TYPES.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Gpu.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PhysBCFunct.H>

#include <cmath>
#include <string>

namespace {

amrex::Real local_composite_mass(pyquokka_diagnostic_api_v1 const &api,
                                 amrex::MultiFab const &values,
                                 amrex::iMultiFab const &included,
                                 amrex::Real cell_volume) {
  amrex::Real result = 0.0;
  for (amrex::MFIter iterator(values); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    pyquokka::RealCellReadView1D const values_view(
        valid_box, values.const_array(iterator));
    pyquokka::CellMaskReadView1D const included_view(
        valid_box, included.const_array(iterator));
    result += api.composite_mass(values_view, included_view, cell_volume);
  }
  return result;
}

} // namespace

namespace pyquokka::runtime {

void advance_multifab_1d(std::uintptr_t api_address,
                         amrex::MultiFab const &old_state,
                         amrex::MultiFab &next_state,
                         amrex::MultiFab &face_flux, amrex::Real dx,
                         amrex::Real dt, amrex::Real velocity) {
  if (old_state.nComp() != 1 || next_state.nComp() != 1 ||
      face_flux.nComp() != 1 || old_state.nGrow() < 1 ||
      old_state.boxArray() != next_state.boxArray() ||
      face_flux.boxArray() !=
          amrex::convert(old_state.boxArray(),
                         amrex::IntVect::TheDimensionVector(0))) {
    throw std::invalid_argument("incompatible MultiFab operator bindings");
  }
  auto const &api = component_api<pyquokka_advection_api_v1>(api_address);
  for (amrex::MFIter iterator(old_state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    auto const ghost_box = amrex::grow(valid_box, 1);
    auto const flux_box = amrex::surroundingNodes(valid_box, 0);
    pyquokka::RealCellReadView1D const old_view(
        ghost_box, old_state.const_array(iterator));
    pyquokka::RealCellWriteView1D const next_view(valid_box,
                                                  next_state.array(iterator));
    pyquokka::RealFaceFluxView1D const flux_view(flux_box,
                                                 face_flux.array(iterator));
    int const status =
        api.advance(old_view, next_view, flux_view, dx, dt, velocity);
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
  amrex::Vector<amrex::BCRec> boundary_conditions(1);
  boundary_conditions[0].setLo(0, amrex::BCType::int_dir);
  boundary_conditions[0].setHi(0, amrex::BCType::int_dir);
  amrex::PhysBCFunctNoOp coarse_boundary;
  amrex::PhysBCFunctNoOp fine_boundary;
  amrex::FillPatchTwoLevels(fine_state, time, coarse_sources, coarse_times,
                            fine_sources, fine_times, 0, 0, 1, coarse_geometry,
                            fine_geometry, coarse_boundary, 0, fine_boundary, 0,
                            amrex::IntVect(refinement_ratio),
                            &amrex::cell_cons_interp, boundary_conditions, 0);
}

void average_down_1d(amrex::MultiFab const &fine_state,
                     amrex::MultiFab &coarse_state,
                     amrex::Geometry const &fine_geometry,
                     amrex::Geometry const &coarse_geometry,
                     int refinement_ratio) {
  amrex::average_down(fine_state, coarse_state, fine_geometry, coarse_geometry,
                      0, 1, amrex::IntVect(refinement_ratio));
}

amrex::Real composite_mass_1d(std::uintptr_t api_address,
                              amrex::MultiFab const &coarse_state,
                              amrex::MultiFab const *fine_state,
                              amrex::Geometry const &coarse_geometry,
                              int refinement_ratio,
                              amrex::Real coarse_cell_volume) {
  auto const &api = component_api<pyquokka_diagnostic_api_v1>(api_address);
  amrex::Real result = 0.0;
  if (fine_state == nullptr) {
    amrex::iMultiFab included(coarse_state.boxArray(),
                              coarse_state.DistributionMap(), 1, 0);
    included.setVal(1);
    result =
        local_composite_mass(api, coarse_state, included, coarse_cell_volume);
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
    result = local_composite_mass(api, coarse_state, coarse_included,
                                  coarse_cell_volume);
    result += local_composite_mass(
        api, *fine_state, fine_included,
        coarse_cell_volume / static_cast<amrex::Real>(refinement_ratio));
  }
  amrex::ParallelDescriptor::ReduceRealSum(result);
  return result;
}

amrex::Real periodic_sine_l1_error_1d(amrex::MultiFab const &state,
                                      amrex::Real lower, amrex::Real cell_width,
                                      amrex::Real time, amrex::Real velocity) {
  amrex::Real error = 0.0;
  amrex::Long cells = 0;
  amrex::Gpu::streamSynchronize();
  for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    auto const values = state.const_array(iterator);
    for (amrex::BoxIterator cell(valid_box); cell.ok(); ++cell) {
      auto const &index = cell();
      amrex::Real const x =
          lower + (static_cast<amrex::Real>(index[0]) + 0.5) * cell_width;
      amrex::Real const exact =
          1.0 + 0.1 * std::sin(2.0 * std::acos(-1.0) * (x - velocity * time));
      error += std::abs(values(index, 0) - exact);
      ++cells;
    }
  }
  amrex::ParallelDescriptor::ReduceRealSum(error);
  amrex::ParallelDescriptor::ReduceLongSum(cells);
  return error / static_cast<amrex::Real>(cells);
}

FluxRegister1D::FluxRegister1D(amrex::MultiFab const &fine_state,
                               int refinement_ratio)
    : register_(fine_state.boxArray(), fine_state.DistributionMap(),
                amrex::IntVect(refinement_ratio), 1, 1) {
  if (refinement_ratio <= 0) {
    throw std::invalid_argument("refinement ratio must be positive");
  }
  reset();
}

void FluxRegister1D::reset() { register_.setVal(0.0); }

void FluxRegister1D::add_coarse(amrex::MultiFab const &flux, amrex::Real dt) {
  register_.CrseInit(flux, 0, 0, 0, 1, -dt, amrex::FluxRegister::COPY);
}

void FluxRegister1D::add_fine(amrex::MultiFab const &flux, amrex::Real dt) {
  register_.FineAdd(flux, 0, 0, 0, 1, dt);
}

void FluxRegister1D::reflux(amrex::MultiFab &coarse_state,
                            amrex::Geometry const &coarse_geometry) {
  register_.Reflux(coarse_state, 1.0, 0, 0, 1, coarse_geometry);
}

} // namespace pyquokka::runtime
