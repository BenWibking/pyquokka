// ABOUTME: Running totals of what has left the domain through each side.
// ABOUTME: Uses the fluxes the stage updates applied, so budgets close exactly.
#pragma once

#include <AMReX_Array.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <vector>

namespace pyquokka::runtime {

// For every state component, axis and side: the time integral of the outward
// flux over that side of the domain, since the start of the run (ADR 0013).
//
// Guarantee: without Local Sources, the composite volume integral of each
// component plus its outflow over all sides is constant to roundoff, on any
// number of levels and across regrids. A closed side has exactly zero mass.
// The outflow of normal momentum through a wall is the impulse on that wall.
class BoundaryLedger {
public:
  BoundaryLedger() = default;
  explicit BoundaryLedger(int components);

  // Adds dt times the flux through the domain faces of one level. `fluxes` is
  // the time-weighted sum over the stages of one level step. Faces of cells
  // covered by `finer`, the next level's boxes or null, are left out, because
  // that level accounts for them. Local to this rank until commit().
  void accumulate(
      amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> const &fluxes,
      amrex::MultiFab const &state, amrex::Geometry const &geometry,
      amrex::BoxArray const *finer, int refinement_ratio, amrex::Real dt);

  // Adds the pending amounts of all ranks to the totals. Collective, and does
  // nothing if nothing is pending.
  void commit();
  void reset();

  // Sides are 0 (lower) and 1 (upper). Requires a commit() since accumulate().
  [[nodiscard]] amrex::Real outflow(int component, int axis, int side) const;

  // Total number of component x axis x side slots (safe before commit()).
  [[nodiscard]] std::size_t size() const noexcept { return totals_.size(); }

  // All totals, with side varying fastest, then axis, then component.
  [[nodiscard]] std::vector<amrex::Real> const &totals() const;
  void restore(std::vector<amrex::Real> totals);

private:
  int components_ = 0;
  bool pending_any_ = false; // The same on every rank.
  std::vector<amrex::Real> pending_;
  std::vector<amrex::Real> totals_;
};

} // namespace pyquokka::runtime
