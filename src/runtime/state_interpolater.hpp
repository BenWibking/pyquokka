// ABOUTME: Coarse-to-fine interpolation of the conserved state bundle.
// ABOUTME: Limits declared Fields relative to a carrier Field (ADR 0010).
#pragma once

#include <AMReX_Interpolater.H>
#include <AMReX_REAL.H>

#include <vector>

namespace pyquokka::compiler {
struct ExecutionPlan;
}

namespace pyquokka::runtime {

// Component `target` is limited after subtracting
// sum_k coefficients[k] * component (carrier_offset + k).
struct InterpolationReference {
  int target = 0;
  int carrier_offset = 0;
  std::vector<amrex::Real> coefficients;
};

// AMReX's cell-conservative linear interpolation, applied to a linearly
// transformed state and transformed back.
//
// Guarantees: fine values average to the coarse value, because the transform is
// linear and shared by both levels. Adding c * carrier to a target and c to its
// coefficient changes the result only by c * carrier, to roundoff. Components
// without a reference get exactly AMReX's values.
// Limitations: each transformed component is still limited separately, so
// nonlinear combinations such as E - m^2 / (2 rho) are not bounded.
class StateInterpolater final : public amrex::Interpolater {
public:
  explicit StateInterpolater(
      int state_components = 0,
      std::vector<InterpolationReference> references = {});

  amrex::Box CoarseBox(amrex::Box const &fine, int ratio) override;
  amrex::Box CoarseBox(amrex::Box const &fine,
                       amrex::IntVect const &ratio) override;

  // Requires the whole state bundle: crse_comp and fine_comp must be 0, and
  // ncomp must equal state_components when references are present.
  void interp(amrex::FArrayBox const &crse, int crse_comp,
              amrex::FArrayBox &fine, int fine_comp, int ncomp,
              amrex::Box const &fine_region, amrex::IntVect const &ratio,
              amrex::Geometry const &crse_geom,
              amrex::Geometry const &fine_geom,
              amrex::Vector<amrex::BCRec> const &bcr, int actual_comp,
              int actual_state, amrex::RunOn runon) override;

private:
  int state_components_ = 0;
  std::vector<InterpolationReference> references_;
};

// Extracts cell_state interpolation references from a compiled Execution Plan.
std::vector<InterpolationReference>
interpolation_references(compiler::ExecutionPlan const &plan);

} // namespace pyquokka::runtime
