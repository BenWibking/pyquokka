// ABOUTME: Sums boundary fluxes over uncovered domain faces of each level.
// ABOUTME: Reduces over ranks once per coarse step.
#include "boundary_ledger.hpp"

#include <AMReX.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>

namespace pyquokka::runtime {

namespace {

constexpr int sides_per_component = 2 * AMREX_SPACEDIM;

std::size_t slot(int component, int axis, int side) {
  return static_cast<std::size_t>(component * sides_per_component + 2 * axis +
                                  side);
}

} // namespace

BoundaryLedger::BoundaryLedger(int components) {
  if (components < 0) {
    amrex::Abort("boundary ledger component count cannot be negative");
  }
  components_ = components;
  pending_.assign(static_cast<std::size_t>(components) * sides_per_component,
                  0.0);
  totals_.assign(pending_.size(), 0.0);
}

void BoundaryLedger::accumulate(
    amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> const &fluxes,
    amrex::MultiFab const &state, amrex::Geometry const &geometry,
    amrex::BoxArray const *finer, int refinement_ratio, amrex::Real dt) {
  if (geometry.isAllPeriodic()) {
    return;
  }
  if (state.nComp() != components_) {
    amrex::Abort("boundary ledger requires the whole state bundle");
  }
  if (!std::isfinite(dt) || dt < 0.0) {
    amrex::Abort("boundary ledger timestep must be finite and non-negative");
  }
  if (finer != nullptr && refinement_ratio <= 0) {
    amrex::Abort("boundary ledger refinement ratio must be positive");
  }
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (geometry.isPeriodic(axis)) {
      continue;
    }
    if (fluxes[axis] == nullptr || fluxes[axis]->nComp() != components_) {
      amrex::Abort("boundary ledger requires valid face fluxes for all "
                   "components");
    }
  }
  pending_any_ = true;
  // 1 where this level is the finest, 0 below a finer level.
  std::optional<amrex::iMultiFab> uncovered;
  if (finer != nullptr) {
    uncovered.emplace(amrex::makeFineMask(
        state.boxArray(), state.DistributionMap(), *finer,
        amrex::IntVect(refinement_ratio), 1, 0));
  }
  amrex::Box const domain = geometry.Domain();
  auto const spacing = geometry.CellSizeArray();
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (geometry.isPeriodic(axis)) {
      continue;
    }
    amrex::Real area = 1.0;
    for (int other = 0; other < AMREX_SPACEDIM; ++other) {
      area *= other == axis ? 1.0 : spacing[other];
    }
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      amrex::Box const &cells = iterator.validbox();
      auto const flux = fluxes[axis]->const_array(iterator);
      auto const counted = uncovered
                               ? uncovered->const_array(iterator)
                               : amrex::Array4<int const>{};
      bool const masked = uncovered.has_value();
      for (int side = 0; side < 2; ++side) {
        bool const touches =
            side == 0 ? cells.smallEnd(axis) == domain.smallEnd(axis)
                      : cells.bigEnd(axis) == domain.bigEnd(axis);
        if (!touches) {
          continue;
        }
        // The layer of cells inside this side. The upper face of a cell has
        // the index of the cell above it.
        amrex::Box const layer = side == 0
                                     ? amrex::adjCellLo(cells, axis, 1)
                                           .shift(axis, 1)
                                     : amrex::adjCellHi(cells, axis, 1)
                                           .shift(axis, -1);
        amrex::Dim3 const to_face =
            (side * amrex::IntVect::TheDimensionVector(axis)).dim3();
        for (int n = 0; n < components_; ++n) {
          amrex::ReduceOps<amrex::ReduceOpSum> operation;
          amrex::ReduceData<amrex::Real> sum(operation);
          operation.eval(
              layer, sum,
              [=] AMREX_GPU_DEVICE(int i, int j,
                                   int k) noexcept -> amrex::GpuTuple<amrex::Real> {
                bool const count = !masked || counted(i, j, k) != 0;
                return {count ? flux(i + to_face.x, j + to_face.y,
                                     k + to_face.z, n)
                              : 0.0};
              });
          amrex::Real const outward =
              (side == 0 ? -1.0 : 1.0) * amrex::get<0>(sum.value(operation));
          pending_[slot(n, axis, side)] += dt * area * outward;
        }
      }
    }
  }
}

void BoundaryLedger::commit() {
  if (!pending_any_) {
    return;
  }
  if (pending_.empty()) {
    pending_any_ = false;
    return;
  }
  amrex::ParallelDescriptor::ReduceRealSum(pending_.data(),
                                           static_cast<int>(pending_.size()));
  for (std::size_t index = 0; index < totals_.size(); ++index) {
    totals_[index] += pending_[index];
  }
  std::fill(pending_.begin(), pending_.end(), 0.0);
  pending_any_ = false;
}

void BoundaryLedger::reset() {
  std::fill(pending_.begin(), pending_.end(), 0.0);
  std::fill(totals_.begin(), totals_.end(), 0.0);
  pending_any_ = false;
}

amrex::Real BoundaryLedger::outflow(int component, int axis, int side) const {
  if (component < 0 || component >= components_ || axis < 0 ||
      axis >= AMREX_SPACEDIM || side < 0 || side > 1) {
    amrex::Abort("boundary ledger index is out of range");
  }
  return totals()[slot(component, axis, side)];
}

std::vector<amrex::Real> const &BoundaryLedger::totals() const {
  if (pending_any_) {
    amrex::Abort("boundary ledger read before commit");
  }
  return totals_;
}

void BoundaryLedger::restore(std::vector<amrex::Real> totals) {
  if (totals.size() != totals_.size()) {
    amrex::Abort("boundary ledger size does not match the state");
  }
  for (amrex::Real const value : totals) {
    if (!std::isfinite(value)) {
      amrex::Abort("boundary ledger restored value must be finite");
    }
  }
  reset();
  totals_ = std::move(totals);
}

} // namespace pyquokka::runtime
