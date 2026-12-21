// ABOUTME: Builds the boundary regions of each box and fills them together.
// ABOUTME: The per-cell rule is AMReX's own FilccCell.
#include "boundary_fill.hpp"

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_FilCC_C.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_TagParallelFor.H>

#include <array>
#include <utility>

namespace pyquokka::runtime {

namespace {

// Ghost cells of one box that lie beyond the same set of domain faces.
struct BoundaryRegion {
  amrex::Array4<amrex::Real> values;
  amrex::Box cells;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Box const &
  box() const noexcept {
    return cells;
  }
};

// Phase p holds the regions beyond p + 1 faces.
using RegionPhases =
    std::array<amrex::Vector<BoundaryRegion>, AMREX_SPACEDIM>;

void append_regions(amrex::Array4<amrex::Real> const &values,
                    amrex::Box const &box, amrex::Geometry const &geometry,
                    RegionPhases &phases) {
  amrex::IntVect const reach = box.length();
  amrex::Box const inside = geometry.growPeriodicDomain(reach);
  if (inside.contains(box)) {
    return;
  }
  // Each axis is below (0), within (1) or above (2) the domain.
  constexpr int side_sets = AMREX_D_TERM(3, *3, *3);
  for (int code = 0; code < side_sets; ++code) {
    amrex::Box region = inside;
    int faces = 0;
    int digits = code;
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      int const side = digits % 3;
      digits /= 3;
      if (side == 0) {
        region = amrex::adjCellLo(region, axis, reach[axis]);
        ++faces;
      } else if (side == 2) {
        region = amrex::adjCellHi(region, axis, reach[axis]);
        ++faces;
      }
    }
    region &= box;
    if (faces > 0 && region.ok()) {
      phases[static_cast<std::size_t>(faces - 1)].push_back({values, region});
    }
  }
}

} // namespace

PhysicalBoundary::PhysicalBoundary(amrex::Geometry const &geometry,
                                   amrex::Vector<amrex::BCRec> conditions)
    : geometry_(geometry), conditions_(std::move(conditions)) {}

void PhysicalBoundary::operator()(amrex::MultiFab &state, int first_component,
                                  int components, amrex::IntVect const &ghosts,
                                  amrex::Real /*time*/,
                                  int first_condition) const {
  if (geometry_.isAllPeriodic() || components == 0) {
    return;
  }
  if (!state.ixType().cellCentered() || first_condition < 0 ||
      first_condition + components > static_cast<int>(conditions_.size())) {
    amrex::Abort("physical boundary fill requires cell-centered data and one "
                 "condition per component");
  }
  RegionPhases phases;
  for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
    append_regions(state.array(iterator),
                   amrex::grow(iterator.validbox(), ghosts), geometry_, phases);
  }
  // Freed after the kernels below have finished.
  amrex::Gpu::DeviceVector<amrex::BCRec> device_conditions(
      static_cast<std::size_t>(components));
  amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                        conditions_.begin() + first_condition,
                        conditions_.begin() + first_condition + components,
                        device_conditions.begin());
  auto const *conditions = device_conditions.data();
  amrex::Box const domain = geometry_.Domain();
  // A corner reads ghost cells beyond one face, so phases run in order.
  for (auto const &regions : phases) {
    if (regions.empty()) {
      continue;
    }
    amrex::ParallelFor(
        regions, [=] AMREX_GPU_DEVICE(int i, int j, int k,
                                      BoundaryRegion const &region) noexcept {
          amrex::ignore_unused(j, k);
          amrex::FilccCell{}(amrex::IntVect(AMREX_D_DECL(i, j, k)),
                             region.values, first_component, components, domain,
                             conditions, 0);
        });
  }
  amrex::Gpu::streamSynchronize();
}

} // namespace pyquokka::runtime
