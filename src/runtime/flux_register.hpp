// ABOUTME: Wraps AMReX FluxRegister for conservative coarse-fine refluxing.
// ABOUTME: Owned by AmrHierarchy independently of operator execution helpers.
#pragma once

#include <AMReX_FluxRegister.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

namespace pyquokka::runtime {

class FluxRegister {
public:
  FluxRegister(amrex::MultiFab const &fine_state, int refinement_ratio,
               int fine_level = 1);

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
