// ABOUTME: Implements interpolation of Fields relative to a carrier Field.
// ABOUTME: Delegates the limited reconstruction itself to AMReX.
#include "state_interpolater.hpp"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_GpuLaunch.H>

#include <cmath>
#include <set>
#include <utility>

namespace pyquokka::runtime {

namespace {

// target += sign * sum_k coefficients[k] * carrier_k on `region`.
void add_carried(amrex::FArrayBox &state, amrex::Box const &region,
                 InterpolationReference const &reference, amrex::Real sign) {
  auto const values = state.array();
  int const target = reference.target;
  for (std::size_t m = 0; m < reference.coefficients.size(); ++m) {
    int const carrier = reference.carrier_offset + static_cast<int>(m);
    amrex::Real const factor = sign * reference.coefficients[m];
    amrex::ParallelFor(region,
                       [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                         values(i, j, k, target) +=
                             factor * values(i, j, k, carrier);
                       });
  }
}

} // namespace

StateInterpolater::StateInterpolater(
    int state_components, std::vector<InterpolationReference> references)
    : state_components_(state_components), references_(std::move(references)) {
  if (state_components_ < 0) {
    amrex::Abort("invalid state interpolation component count");
  }
  std::set<int> targets;
  for (auto const &reference : references_) {
    if (reference.target < 0 || reference.carrier_offset < 0 ||
        reference.coefficients.empty() ||
        reference.target >= state_components_ ||
        reference.carrier_offset +
                static_cast<int>(reference.coefficients.size()) >
            state_components_) {
      amrex::Abort("invalid state interpolation reference");
    }
    if (!targets.insert(reference.target).second) {
      amrex::Abort("duplicate state interpolation target");
    }
    for (amrex::Real const coefficient : reference.coefficients) {
      if (!std::isfinite(coefficient)) {
        amrex::Abort("non-finite state interpolation coefficient");
      }
    }
  }
  for (auto const &reference : references_) {
    int const end =
        reference.carrier_offset + static_cast<int>(reference.coefficients.size());
    for (int component = reference.carrier_offset; component < end; ++component) {
      if (targets.contains(component)) {
        amrex::Abort("state interpolation carrier cannot itself be a target");
      }
    }
  }
}

amrex::Box StateInterpolater::CoarseBox(amrex::Box const &fine, int ratio) {
  return amrex::cell_cons_interp.CoarseBox(fine, ratio);
}

amrex::Box StateInterpolater::CoarseBox(amrex::Box const &fine,
                                        amrex::IntVect const &ratio) {
  return amrex::cell_cons_interp.CoarseBox(fine, ratio);
}

void StateInterpolater::interp(
    amrex::FArrayBox const &crse, int crse_comp, amrex::FArrayBox &fine,
    int fine_comp, int ncomp, amrex::Box const &fine_region,
    amrex::IntVect const &ratio, amrex::Geometry const &crse_geom,
    amrex::Geometry const &fine_geom, amrex::Vector<amrex::BCRec> const &bcr,
    int actual_comp, int actual_state, amrex::RunOn runon) {
  if (references_.empty()) {
    amrex::cell_cons_interp.interp(crse, crse_comp, fine, fine_comp, ncomp,
                                   fine_region, ratio, crse_geom, fine_geom,
                                   bcr, actual_comp, actual_state, runon);
    return;
  }
  if (crse_comp != 0 || fine_comp != 0 || ncomp != state_components_) {
    amrex::Abort("state interpolation requires the whole state bundle");
  }
  amrex::FArrayBox reduced(crse.box(), ncomp, amrex::The_Async_Arena());
  auto const source = crse.const_array();
  auto const copy = reduced.array();
  amrex::ParallelFor(crse.box(), ncomp,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                       copy(i, j, k, n) = source(i, j, k, n);
                     });
  for (auto const &reference : references_) {
    add_carried(reduced, crse.box(), reference, -1.0);
  }
  amrex::cell_cons_interp.interp(reduced, 0, fine, 0, ncomp, fine_region, ratio,
                                 crse_geom, fine_geom, bcr, actual_comp,
                                 actual_state, runon);
  for (auto const &reference : references_) {
    add_carried(fine, fine_region, reference, 1.0);
  }
}

} // namespace pyquokka::runtime
