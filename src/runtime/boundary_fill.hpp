// ABOUTME: Fills ghost cells beyond physical domain boundaries.
// ABOUTME: One tagged ParallelFor per phase covers every box (ADR 0010).
#pragma once

#include <AMReX_BCRec.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

namespace pyquokka::runtime {

// Fills the ghost cells of cell-centered data that lie outside a non-periodic
// domain, using the AMReX rule in each component's BCRec (foextrap,
// reflect_even, reflect_odd). It has the call signature AMReX expects of a
// physical-boundary functor. The design follows Quokka's TagPhysBCFunct
// (quokka-astro/quokka pull request 2452).
//
// Guarantees: every such ghost cell is written, and gets the value
// amrex::GpuBndryFuncFab would give it, bit for bit. Nothing else is written.
// Cells beyond one face are filled first, then those beyond two.
// Requires: same-level and periodic ghost cells are already filled, and a
// reflecting axis has at least as many cells as ghost cells.
class PhysicalBoundary {
public:
  PhysicalBoundary(amrex::Geometry const &geometry,
                   amrex::Vector<amrex::BCRec> conditions);

  void operator()(amrex::MultiFab &state, int first_component, int components,
                  amrex::IntVect const &ghosts, amrex::Real time,
                  int first_condition) const;

private:
  amrex::Geometry geometry_;
  amrex::Vector<amrex::BCRec> conditions_;
};

} // namespace pyquokka::runtime
