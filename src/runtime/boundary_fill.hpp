// ABOUTME: Fills ghost cells beyond physical domain boundaries.
// ABOUTME: One tagged ParallelFor per phase covers every box (ADR 0010).
#pragma once

#include <AMReX_BCRec.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <vector>

namespace pyquokka::runtime {

// How each component of the state bundle behaves at the domain faces.
struct BoundaryRules {
  // One per component: int_dir (periodic), reflect_even or reflect_odd (wall),
  // or foextrap (outflow). An outflow face is outflow for every component.
  amrex::Vector<amrex::BCRec> conditions;
  // First component of each spatial vector.
  std::vector<int> vectors;
  // First component of the momentum, whose normal part decides whether gas is
  // leaving through an outflow face. Required if there is one.
  int momentum = -1;
  // Components that are mass densities, which must never flow in.
  std::vector<int> masses;
};

// Fills the ghost cells of cell-centered data that lie outside a non-periodic
// domain. It has the call signature AMReX expects of a physical-boundary
// functor. The structure follows Quokka's TagPhysBCFunct (quokka-astro/quokka
// pull request 2452), and outflow follows its setDiodeBCLo/Hi.
//
// - Wall: mirror the interior and flip the normal component of vectors.
// - Outflow: copy the nearest interior cell if its normal momentum points out
//   of the domain; otherwise fill as a wall, so nothing flows in.
//
// Guarantees: every such ghost cell is written and nothing else is. Walls, and
// outflow faces that gas is leaving, get the values amrex::GpuBndryFuncFab would
// give, bit for bit. Cells beyond one face are filled first, then those beyond
// two; a corner follows the rule of its highest non-periodic axis.
// Requires: the whole state bundle, with same-level and periodic ghost cells
// already filled, and at least as many cells on the axis as ghost cells.
class PhysicalBoundary {
public:
  PhysicalBoundary(amrex::Geometry const &geometry, BoundaryRules rules);

  void operator()(amrex::MultiFab &state, int first_component, int components,
                  amrex::IntVect const &ghosts, amrex::Real time,
                  int first_condition) const;

  // Makes the fluxes through physical boundaries exact. Ghost values alone make
  // them right only to the rounding of each operator's solver. `state` is the
  // one the fluxes were computed from; `fluxes` are the sum over all operators.
  //
  // - Walls, and outflow faces that gas is not leaving: every flux that mirror
  //   symmetry makes zero is set to exactly zero. That is all but the normal
  //   component of vectors, whose flux is the pressure on the boundary.
  // - Outflow faces that gas is leaving: a mass flux that points inward is set
  //   to exactly zero.
  //
  // Guarantee: no mass flux through a physical boundary ever points inward,
  // whatever an operator computes.
  void limit_fluxes(
      amrex::MultiFab const &state,
      amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> const &fluxes) const;

private:
  amrex::Geometry geometry_;
  BoundaryRules rules_;
};

} // namespace pyquokka::runtime
