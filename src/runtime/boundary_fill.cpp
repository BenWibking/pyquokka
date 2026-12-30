// ABOUTME: Builds the boundary regions of each box and fills them together.
// ABOUTME: Also makes the fluxes through those boundaries exact.
#include "boundary_fill.hpp"

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_FilCC_C.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_TagParallelFor.H>

#include <array>
#include <cmath>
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

// Domain faces of one box on one side of one axis.
struct BoundaryFaces {
  amrex::Array4<amrex::Real> flux;
  amrex::Array4<amrex::Real const> state;
  amrex::Box faces;
  int axis;
  int side; // -1 below the domain, 1 above it
  bool outflow;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Box const &
  box() const noexcept {
    return faces;
  }
};

// True if gas next to an outflow face moves out of the domain. The ghost fill
// and the flux limit must agree on this.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool leaving(amrex::Real normal_momentum,
                                                      int side) noexcept {
  return side * normal_momentum > 0.0;
}

// Which side of one axis a cell is beyond, if any: -1, 0 or 1.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int
side_beyond(amrex::Box const &domain, amrex::IntVect const &cell,
            int axis) noexcept {
  return cell[axis] < domain.smallEnd(axis) ? -1
         : cell[axis] > domain.bigEnd(axis) ? 1
                                            : 0;
}

} // namespace

PhysicalBoundary::PhysicalBoundary(amrex::Geometry const &geometry,
                                   BoundaryRules rules)
    : geometry_(geometry), rules_(std::move(rules)) {}

void PhysicalBoundary::operator()(amrex::MultiFab &state, int first_component,
                                  int components, amrex::IntVect const &ghosts,
                                  amrex::Real /*time*/,
                                  int first_condition) const {
  if (geometry_.isAllPeriodic() || components == 0) {
    return;
  }
  // The outflow rule reads the momentum, so a partial fill is not possible.
  if (!state.ixType().cellCentered() || first_component != 0 ||
      first_condition != 0 ||
      components != static_cast<int>(rules_.conditions.size())) {
    amrex::Abort("physical boundary fill requires the whole cell-centered "
                 "state bundle");
  }
  // Lower and upper face of each axis.
  amrex::GpuArray<amrex::GpuArray<bool, 2>, AMREX_SPACEDIM> outflow{};
  amrex::GpuArray<bool, AMREX_SPACEDIM> periodic{};
  bool any_outflow = false;
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    auto const &condition = rules_.conditions.front();
    periodic[axis] = geometry_.isPeriodic(axis);
    if (!periodic[axis] && geometry_.Domain().length(axis) < ghosts[axis]) {
      amrex::Abort(
          "physical boundary fill requires at least as many cells as ghosts");
    }
    outflow[axis][0] = condition.lo(axis) == amrex::BCType::foextrap;
    outflow[axis][1] = condition.hi(axis) == amrex::BCType::foextrap;
    any_outflow = any_outflow || outflow[axis][0] || outflow[axis][1];
  }
  int const momentum = rules_.momentum;
  if (any_outflow &&
      (momentum < 0 || momentum + AMREX_SPACEDIM > components)) {
    amrex::Abort("an outflow boundary requires a momentum");
  }

  amrex::Box const domain = geometry_.Domain();
  RegionPhases phases;
  for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
    amrex::Box const grown = amrex::grow(iterator.validbox(), ghosts);
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      if (periodic[axis]) {
        continue;
      }
      int const lo_protrusion = domain.smallEnd(axis) - grown.smallEnd(axis);
      int const hi_protrusion = grown.bigEnd(axis) - domain.bigEnd(axis);
      if (lo_protrusion > domain.length(axis) ||
          hi_protrusion > domain.length(axis)) {
        amrex::Abort(
            "physical boundary fill requires at least as many cells as ghosts");
      }
    }
    append_regions(state.array(iterator), grown, geometry_, phases);
  }
  // The axis along which each component points, or -1.
  amrex::Vector<int> vector_axis(components, -1);
  for (int const first : rules_.vectors) {
    if (first < 0 || first + AMREX_SPACEDIM > components) {
      amrex::Abort("physical boundary vector slice is out of range");
    }
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      vector_axis[static_cast<std::size_t>(first + axis)] = axis;
    }
  }
  // Freed after the kernels below have finished.
  auto const count = static_cast<std::size_t>(components);
  amrex::Gpu::DeviceVector<amrex::BCRec> device_conditions(count);
  amrex::Gpu::DeviceVector<int> device_axes(count);
  amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, rules_.conditions.begin(),
                        rules_.conditions.end(), device_conditions.begin());
  amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, vector_axis.begin(),
                        vector_axis.end(), device_axes.begin());
  auto const *conditions = device_conditions.data();
  auto const *axes = device_axes.data();
  // A corner reads ghost cells beyond one face, so phases run in order.
  for (auto const &regions : phases) {
    if (regions.empty()) {
      continue;
    }
    amrex::ParallelFor(
        regions, [=] AMREX_GPU_DEVICE(int i, int j, int k,
                                      BoundaryRegion const &region) noexcept {
          amrex::ignore_unused(j, k);
          amrex::IntVect const cell(AMREX_D_DECL(i, j, k));
          auto const &values = region.values;
          amrex::FilccCell{}(cell, values, 0, components, domain, conditions,
                             0);
          // FilccCell applies the axes in order, so the last one decides.
          int axis = AMREX_SPACEDIM - 1;
          while (axis > 0 &&
                 (periodic[axis] || side_beyond(domain, cell, axis) == 0)) {
            --axis;
          }
          int const side = side_beyond(domain, cell, axis);
          if (periodic[axis] || side == 0 || !outflow[axis][side > 0 ? 1 : 0]) {
            return;
          }
          int const edge =
              side < 0 ? domain.smallEnd(axis) : domain.bigEnd(axis);
          amrex::IntVect nearest = cell;
          nearest[axis] = edge;
          if (leaving(values(nearest, momentum + axis), side)) {
            return; // Gas is leaving: keep the copy of the nearest cell.
          }
          amrex::IntVect mirror = cell;
          mirror[axis] = 2 * edge + side - cell[axis];
          for (int n = 0; n < components; ++n) {
            amrex::Real const value = values(mirror, n);
            values(cell, n) = axes[n] == axis ? -value : value;
          }
        });
  }
  amrex::Gpu::streamSynchronize();
}

void PhysicalBoundary::limit_fluxes(
    amrex::MultiFab const &state,
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> const &fluxes) const {
  if (geometry_.isAllPeriodic()) {
    return;
  }
  int const components = state.nComp();
  if (components != static_cast<int>(rules_.conditions.size())) {
    amrex::Abort("boundary flux limit requires the whole state bundle");
  }
  if (components == 0) {
    return;
  }
  amrex::Box const domain = geometry_.Domain();
  amrex::Vector<BoundaryFaces> regions;
  bool any_outflow = false;
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (geometry_.isPeriodic(axis)) {
      continue;
    }
    if (fluxes[axis] == nullptr || fluxes[axis]->nComp() != components) {
      amrex::Abort("boundary flux limit requires valid face fluxes for all "
                   "components");
    }
    auto const &condition = rules_.conditions.front();
    bool const lo_outflow = condition.lo(axis) == amrex::BCType::foextrap;
    bool const hi_outflow = condition.hi(axis) == amrex::BCType::foextrap;
    any_outflow = any_outflow || lo_outflow || hi_outflow;
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      amrex::Box const &cells = iterator.validbox();
      auto const flux = fluxes[axis]->array(iterator);
      auto const values = state.const_array(iterator);
      if (cells.smallEnd(axis) == domain.smallEnd(axis)) {
        regions.push_back(
            {flux, values, amrex::bdryLo(cells, axis), axis, -1, lo_outflow});
      }
      if (cells.bigEnd(axis) == domain.bigEnd(axis)) {
        regions.push_back(
            {flux, values, amrex::bdryHi(cells, axis), axis, 1, hi_outflow});
      }
    }
  }
  if (any_outflow &&
      (rules_.momentum < 0 || rules_.momentum + AMREX_SPACEDIM > components)) {
    amrex::Abort("an outflow boundary requires a momentum");
  }
  if (regions.empty()) {
    return;
  }
  auto const count = static_cast<std::size_t>(components);
  amrex::Vector<int> vector_axis(count, -1);
  for (int const first : rules_.vectors) {
    if (first < 0 || first + AMREX_SPACEDIM > components) {
      amrex::Abort("boundary flux limit vector slice is out of range");
    }
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      vector_axis[static_cast<std::size_t>(first + axis)] = axis;
    }
  }
  amrex::Vector<int> is_mass(count, 0);
  for (int const component : rules_.masses) {
    if (component < 0 || component >= components) {
      amrex::Abort("boundary flux limit mass component is out of range");
    }
    is_mass[static_cast<std::size_t>(component)] = 1;
  }
  // Freed after the kernel below has finished.
  amrex::Gpu::DeviceVector<int> device_axes(count);
  amrex::Gpu::DeviceVector<int> device_mass(count);
  amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, vector_axis.begin(),
                        vector_axis.end(), device_axes.begin());
  amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, is_mass.begin(),
                        is_mass.end(), device_mass.begin());
  auto const *axes = device_axes.data();
  auto const *mass = device_mass.data();
  int const momentum = rules_.momentum;
  amrex::ParallelFor(
      regions, [=] AMREX_GPU_DEVICE(int i, int j, int k,
                                    BoundaryFaces const &region) noexcept {
        amrex::ignore_unused(j, k);
        amrex::IntVect const face(AMREX_D_DECL(i, j, k));
        // A face shares the index of the cell above it.
        amrex::IntVect inside = face;
        inside[region.axis] -= region.side > 0 ? 1 : 0;
        bool const open =
            region.outflow &&
            leaving(region.state(inside, momentum + region.axis), region.side);
        for (int n = 0; n < components; ++n) {
          amrex::Real &flux = region.flux(face, n);
          // Never mask a non-finite flux (NaN or Inf) into 0.0 on any boundary face.
          if (!std::isfinite(flux)) {
            continue;
          }
          bool const vanishes =
              open ? mass[n] != 0 && region.side * flux < 0.0
                   : axes[n] != region.axis;
          if (vanishes) {
            flux = 0.0;
          }
        }
      });
  amrex::Gpu::streamSynchronize();
}

} // namespace pyquokka::runtime
