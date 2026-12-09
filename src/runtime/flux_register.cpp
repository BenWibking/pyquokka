// ABOUTME: Implements AMReX FluxRegister lifecycle and reflux accumulation.
// ABOUTME: Enforces positive refinement ratio and fine level before definition.
#include "flux_register.hpp"

#include <AMReX.H>

namespace pyquokka::runtime {

FluxRegister::FluxRegister(amrex::MultiFab const &fine_state,
                           int refinement_ratio, int fine_level)
    : components_(fine_state.nComp()) {
  if (refinement_ratio <= 0) {
    amrex::Abort("refinement ratio must be positive");
  }
  if (fine_level <= 0) {
    amrex::Abort("flux register fine level must be positive");
  }
  register_.define(fine_state.boxArray(), fine_state.DistributionMap(),
                   amrex::IntVect(refinement_ratio), fine_level,
                   fine_state.nComp());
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
