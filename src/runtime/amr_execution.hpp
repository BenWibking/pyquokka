// ABOUTME: Declares Python-agnostic AMReX execution primitives used by the
// runtime. ABOUTME: Plugin dispatch and AMR data motion live in
// libpyquokka_runtime.
#pragma once

#include <AMReX_FluxRegister.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <pyquokka/plugin_abi.hpp>

#include <cstdint>
#include <stdexcept>

namespace pyquokka::runtime {

template <typename Api> Api const &component_api(std::uintptr_t address) {
  if (address == 0) {
    throw std::invalid_argument("plugin registered a null component API");
  }
  auto const &api = *reinterpret_cast<Api const *>(address);
  if (api.api_version != 1 || api.struct_size < sizeof(Api)) {
    throw std::invalid_argument(
        "plugin registered an incompatible component API");
  }
  return api;
}

void advance_multifab_1d(std::uintptr_t api_address,
                         amrex::MultiFab const &old_state,
                         amrex::MultiFab &next_state,
                         amrex::MultiFab &face_flux, amrex::Real dx,
                         amrex::Real dt, amrex::Real velocity);

void fill_patch_two_levels_1d(
    amrex::MultiFab &fine_state, amrex::Real time, amrex::MultiFab &coarse_old,
    amrex::Real coarse_old_time, amrex::MultiFab &coarse_new,
    amrex::Real coarse_new_time, amrex::Real fine_time,
    amrex::Geometry const &coarse_geometry,
    amrex::Geometry const &fine_geometry, int refinement_ratio);

void average_down_1d(amrex::MultiFab const &fine_state,
                     amrex::MultiFab &coarse_state,
                     amrex::Geometry const &fine_geometry,
                     amrex::Geometry const &coarse_geometry,
                     int refinement_ratio);

amrex::Real composite_mass_1d(std::uintptr_t api_address,
                              amrex::MultiFab const &coarse_state,
                              amrex::MultiFab const *fine_state,
                              amrex::Geometry const &coarse_geometry,
                              int refinement_ratio,
                              amrex::Real coarse_cell_volume);

amrex::Real periodic_sine_l1_error_1d(amrex::MultiFab const &state,
                                      amrex::Real lower, amrex::Real cell_width,
                                      amrex::Real time, amrex::Real velocity);

class FluxRegister1D {
public:
  FluxRegister1D(amrex::MultiFab const &fine_state, int refinement_ratio);

  void reset();
  void add_coarse(amrex::MultiFab const &flux, amrex::Real dt);
  void add_fine(amrex::MultiFab const &flux, amrex::Real dt);
  void reflux(amrex::MultiFab &coarse_state,
              amrex::Geometry const &coarse_geometry);

private:
  amrex::FluxRegister register_;
};

} // namespace pyquokka::runtime
