// ABOUTME: Compile-fail cases for static stencil offsets, bounded loops, and scratch.
// ABOUTME: tests/check_stencil_offsets.py compiles this once per CASE_* macro.
//
// With no CASE_* macro defined this file must compile: it is the positive
// control, exercising every offset the declared stencils allow as well as the
// bounded loop combinators and `derive_cells`. Each CASE_* block adds exactly
// one forbidden read, store, token or view construction and must be rejected
// with the diagnostic named in check_stencil_offsets.py.
#include <pyquokka/family.hpp>
#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/resolved_view.hpp>
#if defined(CASE_CONSTRUCT_DIAGNOSTIC_CELL) ||                                 \
    defined(CASE_CONSTRUCT_DIAGNOSTIC_SCALAR_VIEW) ||                          \
    defined(CASE_DIAGNOSTIC_LEVEL_BY_POSITION) ||                              \
    defined(CASE_DIAGNOSTIC_INCLUDED_RAW)
#include <pyquokka/source/v1/invocations.hpp>
#endif
#if defined(CASE_BINDING_STENCIL_MISMATCH) ||                                  \
    defined(CASE_FAMILY_TAG_EMPTY) ||                                          \
    defined(CASE_FAMILY_PARAMETER_MUTABLE_AT)
#include <pyquokka/source/v1/plugin.hpp>
#endif

namespace {

using pyquokka::Axis;
using pyquokka::CellRateView;
using pyquokka::CellReadView;
using pyquokka::FaceFluxView;
using pyquokka::FluxOf;
using pyquokka::GrownCell;
using pyquokka::LoopCell;
using pyquokka::LoopFace;
using pyquokka::RateOf;
using pyquokka::Stencil;
using pyquokka::hydro::Density;

// x reads reach two cells either way; y reads one (2D and up); no z reads.
constexpr Stencil wide =
#if AMREX_SPACEDIM == 1
    Stencil::cells({{-2, 2}});
#else
    Stencil::cells({{-2, 2}, {-1, 1}});
#endif

using WideView = CellReadView<Density, wide>;
using PointView = CellReadView<Density>; // zero stencil
using XFluxView = FaceFluxView<FluxOf<Density>, Axis::x>;
using DensityRateView = CellRateView<RateOf<Density>>;

// Scratch that reaches one cell either way in x and none in y.
constexpr Stencil narrow = Stencil::cells({{-1, 1}});
using NarrowCell = GrownCell<narrow>;
using PointCell = GrownCell<Stencil{}>;

struct LowDensityTag {};
struct HighDensityTag {};
using LowDensity = pyquokka::Quantity<LowDensityTag>;
using HighDensity = pyquokka::Quantity<HighDensityTag>;

[[nodiscard]] AMREX_GPU_HOST_DEVICE inline Density
make_density(amrex::Real value) noexcept {
  return pyquokka::QuantityAccess::make<Density>(value);
}

// Families of members counted by the case file.
struct Species {
  static constexpr char const *name = "species";
};
struct Groups {
  static constexpr char const *name = "groups";
};
using SpeciesIndex = pyquokka::FamilyIndex<Species>;
using WideFamily = pyquokka::FamilyReadView<Density, Species, wide>;
using XFamilyFlux = pyquokka::FamilyFaceFluxView<Density, Species, Axis::x>;

struct FamilyTotal {
  amrex::Real value = 0.0;
  AMREX_GPU_HOST_DEVICE FamilyTotal &
  operator+=(FamilyTotal const &other) noexcept {
    value += other.value;
    return *this;
  }
};

#ifndef STENCIL_NEGATIVE_CASE
[[maybe_unused]] amrex::Real
allowed_family(WideFamily const &view, XFamilyFlux const &flux,
               pyquokka::FamilyValues<Species> const &weight) {
  pyquokka::for_each_cell(view, [=] AMREX_GPU_DEVICE(LoopCell cell) noexcept {
    auto const sum = pyquokka::fold_family<FamilyTotal>(
        view.members(), [&](SpeciesIndex member) noexcept {
          return FamilyTotal{view.along<Axis::x, -1>(cell, member).raw() +
                             view.along<Axis::x, 1>(cell, member).raw()};
        });
    (void)sum;
  });
  auto const derived_scalar = pyquokka::derive_cells<narrow, Density>(
      view, [=] AMREX_GPU_DEVICE(NarrowCell cell) noexcept {
        auto const sum = pyquokka::fold_family<FamilyTotal>(
            view.members(), [&](SpeciesIndex member) noexcept {
              return FamilyTotal{view.at(cell, member).raw()};
            });
        return make_density(sum.value);
      });
  (void)derived_scalar.view<Density>();
  auto const family_scratch =
      pyquokka::derive_family_cells<narrow, LowDensity, HighDensity>(
          view,
          [=] AMREX_GPU_DEVICE(NarrowCell cell, SpeciesIndex member) noexcept {
            return amrex::makeTuple(
                pyquokka::QuantityAccess::make<LowDensity>(
                    view.along<Axis::x, -1>(cell, member).raw()),
                pyquokka::QuantityAccess::make<HighDensity>(
                    view.along<Axis::x, 1>(cell, member).raw()));
          });
  auto const low_family = family_scratch.view<LowDensity>();
  auto const high_family = family_scratch.view<HighDensity>();
  auto const single_family_scratch =
      pyquokka::derive_family_cells<narrow, Density>(
          view,
          [=] AMREX_GPU_DEVICE(NarrowCell cell, SpeciesIndex member) noexcept {
            return make_density(view.at(cell, member).raw());
          });
  (void)single_family_scratch.view<Density>();

  pyquokka::for_each_face(
      flux, [=] AMREX_GPU_DEVICE(LoopFace<Axis::x> face) noexcept {
        auto const total = pyquokka::fold_family<FamilyTotal>(
            view.members(), [&](SpeciesIndex member) noexcept {
              return FamilyTotal{weight[member] *
                                 (view.neighbor<-2>(face, member).raw() +
                                  view.neighbor<1>(face, member).raw() +
                                  high_family.neighbor<-1>(face, member).raw() +
                                  low_family.neighbor<0>(face, member).raw())};
            });
        pyquokka::fill_family_flux(
            flux, face, [&](SpeciesIndex member) noexcept {
              return FluxOf<Density>::from_raw(
                  total.value * view.neighbor<-1>(face, member).raw());
            });
      });
  return pyquokka::reduce_cells<amrex::ReduceOpMax>(
      view, [=] AMREX_GPU_DEVICE(LoopCell cell) noexcept -> amrex::Real {
        return pyquokka::fold_family<FamilyTotal>(
                   view.members(),
                   [&](SpeciesIndex member) noexcept {
                     return FamilyTotal{view.at(cell, member).raw()};
                   })
            .value;
      });
}

[[maybe_unused]] amrex::Real
allowed(WideView const &view, PointView const &point, XFluxView const &xflux,
        DensityRateView const &rate) {
  pyquokka::for_each_cell(rate, [=] AMREX_GPU_DEVICE(LoopCell cell) noexcept {
    amrex::Real sum = point.at(cell).raw();
    sum += view.at<-2>(cell).raw() + view.at<-1>(cell).raw() +
           view.at(cell).raw() + view.at<1>(cell).raw() +
           view.at<2>(cell).raw();
    sum += view.along<Axis::x, -2>(cell).raw() +
           view.along<Axis::x, 2>(cell).raw();
#if AMREX_SPACEDIM >= 2
    sum += view.at<0, -1>(cell).raw() + view.at<2, 1>(cell).raw();
    sum += view.along<Axis::y, -1>(cell).raw() +
           view.along<Axis::y, 1>(cell).raw();
#endif
    rate.store(cell, RateOf<Density>::from_raw(sum));
  });
  pyquokka::for_each_face(
      xflux, [=] AMREX_GPU_DEVICE(LoopFace<Axis::x> xface) noexcept {
        amrex::Real const sum =
            view.neighbor<-2>(xface).raw() + view.neighbor<-1>(xface).raw() +
            view.neighbor<0>(xface).raw() + view.neighbor<1>(xface).raw();
        xflux.store(xface, FluxOf<Density>::from_raw(sum));
      });
#if AMREX_SPACEDIM >= 2
  auto const ycheck = [=](FaceFluxView<FluxOf<Density>, Axis::y> const &yflux) {
    pyquokka::for_each_face(
        yflux, [=] AMREX_GPU_DEVICE(LoopFace<Axis::y> yface) noexcept {
          amrex::Real const sum =
              view.neighbor<-1>(yface).raw() + view.neighbor<0>(yface).raw();
          yflux.store(yface, FluxOf<Density>::from_raw(sum));
        });
  };
  (void)ycheck;
#endif
  return pyquokka::reduce_cells<amrex::ReduceOpMax>(
      view, [=] AMREX_GPU_DEVICE(LoopCell cell) noexcept -> amrex::Real {
        return view.at(cell).raw();
      });
}

// Filling scratch of x extent 1 from a view of x extent 2 may read one more
// cell either way; a second scratch may be derived from the first; and a face
// may read the scratch as far as its extent allows.
[[maybe_unused]] void allowed_scratch(WideView const &view,
                                      XFluxView const &xflux,
                                      DensityRateView const &rate) {
  auto const scratch = pyquokka::derive_cells<narrow, Density>(
      view, [=] AMREX_GPU_DEVICE(NarrowCell cell) noexcept {
        amrex::Real sum = view.at<-1>(cell).raw() + view.at(cell).raw() +
                          view.at<1>(cell).raw();
        sum += view.along<Axis::x, -1>(cell).raw() +
               view.along<Axis::x, 1>(cell).raw();
#if AMREX_SPACEDIM >= 2
        sum += view.at<1, -1>(cell).raw() + view.at<-1, 1>(cell).raw();
#endif
        return make_density(sum);
      });
  auto const derived = scratch.view<Density>();
  auto const second = pyquokka::derive_cells<Stencil{}, LowDensity, HighDensity>(
      derived, [=] AMREX_GPU_DEVICE(PointCell cell) noexcept {
        return amrex::makeTuple(pyquokka::QuantityAccess::make<LowDensity>(
                                    derived.at<-1>(cell).raw()),
                                pyquokka::QuantityAccess::make<HighDensity>(
                                    derived.at<1>(cell).raw()));
      });
  auto const low = second.view<LowDensity>();
  auto const high = second.view<HighDensity>();
  pyquokka::for_each_cell(rate, [=] AMREX_GPU_DEVICE(LoopCell cell) noexcept {
    rate.store(cell,
               RateOf<Density>::from_raw(derived.at<-1>(cell).raw() +
                                         derived.at<1>(cell).raw() +
                                         low.at(cell).raw() +
                                         high.at(cell).raw()));
  });
  pyquokka::for_each_face(
      xflux, [=] AMREX_GPU_DEVICE(LoopFace<Axis::x> xface) noexcept {
        xflux.store(xface,
                    FluxOf<Density>::from_raw(derived.neighbor<-1>(xface).raw() +
                                              derived.neighbor<0>(xface).raw()));
      });
}

#endif // STENCIL_NEGATIVE_CASE

#if defined(CASE_CELL_X_BELOW)
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.at<-3>(cell).raw();
}
#elif defined(CASE_CELL_X_ABOVE)
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.at<3>(cell).raw();
}
#elif defined(CASE_CELL_TRANSVERSE)
// Two cells in y: outside the y range in 2D, and there is no y axis in 1D.
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.at<0, 2>(cell).raw();
}
#elif defined(CASE_CELL_Z)
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.at<0, 0, 1>(cell).raw();
}
#elif defined(CASE_ALONG_ABOVE)
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.along<Axis::x, 3>(cell).raw();
}
#elif defined(CASE_ALONG_OTHER_AXIS)
// Legal along x, but outside the y range in 2D, and there is no y axis in 1D.
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.along<Axis::y, 2>(cell).raw();
}
#elif defined(CASE_ALONG_INACTIVE_AXIS)
// Inactive axis is rejected even at zero offset.
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.along<Axis::z, 0>(cell).raw();
}
#elif defined(CASE_ALONG_NEGATIVE_AXIS)
// Out-of-range Axis values cast from integers must not fall back to offset 0.
amrex::Real rejected(WideView const &view, LoopCell cell) {
  return view.along<static_cast<Axis>(-1), 0>(cell).raw();
}
#elif defined(CASE_GROWN_ALONG_NEGATIVE_AXIS)
amrex::Real rejected(WideView const &view, NarrowCell cell) {
  return view.along<static_cast<Axis>(-1), 0>(cell).raw();
}
#elif defined(CASE_INVALID_AXIS_STENCIL)
// Stencil::along with an out-of-range axis is rejected as an invalid stencil.
using BadAxisStencilView = CellReadView<Density, Stencil::along(3, 1)>;
amrex::Real rejected(BadAxisStencilView const &view, LoopCell cell) {
  return view.at(cell).raw();
}
#elif defined(CASE_FACE_BELOW)
amrex::Real rejected(WideView const &view, LoopFace<Axis::x> face) {
  return view.neighbor<-3>(face).raw();
}
#elif defined(CASE_FACE_ABOVE)
// The x range is [-2, 2], but a face may reach only +1: the flux at face f
// also updates cell f - 1, for which face + 2 is three cells away.
amrex::Real rejected(WideView const &view, LoopFace<Axis::x> face) {
  return view.neighbor<2>(face).raw();
}
#elif defined(CASE_FACE_OTHER_AXIS)
// The y range is narrower than x (and absent in 1D), so an offset legal on an
// x face is rejected on a y face. Catches axis-index confusion.
amrex::Real rejected(WideView const &view, LoopFace<Axis::y> face) {
  return view.neighbor<1>(face).raw();
}
#elif defined(CASE_ZERO_STENCIL_CELL)
amrex::Real rejected(PointView const &view, LoopCell cell) {
  return view.at<1>(cell).raw();
}
#elif defined(CASE_ZERO_STENCIL_FACE)
// A zero stencil permits no face-relative read at all.
amrex::Real rejected(PointView const &view, LoopFace<Axis::x> face) {
  return view.neighbor<0>(face).raw();
}
#elif defined(CASE_INVALID_STENCIL_RANGE)
// An active axis range that excludes 0 is rejected at view instantiation.
using BadRangeView = CellReadView<Density, Stencil::cells({{1, 2}})>;
amrex::Real rejected(BadRangeView const &view, LoopCell cell) {
  return view.at<1>(cell).raw();
}
#elif defined(CASE_INACTIVE_AXIS_STENCIL)
// Stencil::isotropic(1) defaults to dims=3, so inactive axes are non-zero in
// 1D and 2D builds.
using InactiveAxisView = CellReadView<Density, Stencil::isotropic(1)>;
amrex::Real rejected(InactiveAxisView const &view, LoopCell cell) {
  return view.at(cell).raw();
}
#elif defined(CASE_BINDING_STENCIL_MISMATCH)
// The view struct declares one stencil and the Task contract another.
struct Views {
  WideView density;
};
pyquokka::plugin::Task rejected(pyquokka::plugin::Field const &density) {
  using namespace pyquokka::plugin;
  return typed_task("mismatch")
      .reads<Views>(read_field<Density, isotropic_stencil(1)>(density))
      .build();
}
#elif defined(CASE_CONSTRUCT_LOOP_CELL)
// Kernels cannot forge a LoopCell from raw integers.
LoopCell rejected() { return LoopCell(0, 0, 0); }
#elif defined(CASE_CONSTRUCT_LOOP_FACE)
// Kernels cannot forge a LoopFace<A> from raw integers.
LoopFace<Axis::x> rejected() { return LoopFace<Axis::x>(0, 0, 0); }
#elif defined(CASE_RAW_INT_STORE_FLUX)
// Flux views reject raw integer indices; only a LoopFace<A> is accepted.
void rejected(XFluxView const &flux) {
  flux.store(0, 0, 0, FluxOf<Density>::from_raw(1.0));
}
#elif defined(CASE_RAW_INT_STORE_RATE)
// Rate views reject raw integer indices; only a LoopCell is accepted.
void rejected(DensityRateView const &rate) {
  rate.store(0, 0, 0, RateOf<Density>::from_raw(1.0));
}
#elif defined(CASE_GROWN_CELL_OVERREACH)
// The scratch reaches one cell in x and the read two more: three in all,
// outside the view's x range of [-2, 2].
amrex::Real rejected(WideView const &view, NarrowCell cell) {
  return view.at<2>(cell).raw();
}
#elif defined(CASE_GROWN_ALONG_OVERREACH)
// The same overreach through the axis-relative read.
amrex::Real rejected(WideView const &view, NarrowCell cell) {
  return view.along<Axis::x, 2>(cell).raw();
}
#elif defined(CASE_GROWN_CELL_EXTENT)
// A zero-stencil view has no ghost cells, so it cannot fill grown scratch
// even at zero offset.
amrex::Real rejected(PointView const &view, NarrowCell cell) {
  return view.at(cell).raw();
}
#elif defined(CASE_GROWN_CELL_TRANSVERSE)
// The scratch has no y extent, but two cells in y is outside the view's y
// range in 2D, and there is no y axis in 1D.
amrex::Real rejected(WideView const &view, NarrowCell cell) {
  return view.at<0, 2>(cell).raw();
}
#elif defined(CASE_GROWN_CELL_STORE_RATE)
// A cell of a grown box is not an update cell: it cannot index an output.
void rejected(DensityRateView const &rate, NarrowCell cell) {
  rate.store(cell, RateOf<Density>::from_raw(1.0));
}
#elif defined(CASE_CONSTRUCT_GROWN_CELL)
// Kernels cannot forge a GrownCell<G> from raw integers.
NarrowCell rejected() { return NarrowCell(0, 0, 0); }
#elif defined(CASE_CONSTRUCT_CELL_READ_VIEW)
// Kernels cannot wrap storage they allocated themselves in a typed view.
WideView rejected(pyquokka::RealCellReadView const &raw) {
  return WideView(raw);
}
#elif defined(CASE_CONSTRUCT_FACE_FLUX_VIEW)
// Kernels cannot wrap their own box in a flux view to forge LoopFace<A>.
XFluxView rejected(pyquokka::RealFaceFluxView const &raw) {
  return XFluxView(raw);
}
#elif defined(CASE_CONSTRUCT_CELL_RATE_VIEW)
// Kernels cannot wrap their own box in a rate view to forge LoopCell.
DensityRateView rejected(pyquokka::RealCellWriteView const &raw) {
  return DensityRateView(raw);
}
#elif defined(CASE_CONSTRUCT_DIAGNOSTIC_CELL)
// Diagnostics cannot forge a DiagnosticCell from raw integers.
pyquokka::plugin::DiagnosticCell rejected() {
  return pyquokka::plugin::DiagnosticCell(0, 0, 0, 0);
}
#elif defined(CASE_CONSTRUCT_DIAGNOSTIC_SCALAR_VIEW)
// Diagnostics cannot wrap raw MultiArray4 storage in a DiagnosticScalarView.
pyquokka::plugin::DiagnosticScalarView
rejected(amrex::MultiArray4<amrex::Real const> arrays) {
  return pyquokka::plugin::DiagnosticScalarView(arrays, 0);
}
#elif defined(CASE_DIAGNOSTIC_LEVEL_BY_POSITION)
// Diagnostics visit levels with for_each_level, not by integer index.
auto rejected(pyquokka::plugin::DiagnosticInvocation const &invocation) {
  return invocation.level(0);
}
#elif defined(CASE_DIAGNOSTIC_INCLUDED_RAW)
// Diagnostics use reduce_uncovered rather than indexing raw coverage masks.
auto const &rejected(pyquokka::plugin::DiagnosticLevel const &level) {
  return level.included();
}
#elif defined(CASE_INVALID_SCRATCH_RANGE)
// A scratch extent excluding 0 is rejected even if the kernel reads no views.
void rejected(WideView const &view) {
  constexpr Stencil bad = Stencil::cells({{1, 2}});
  auto const scratch = pyquokka::derive_cells<bad, Density>(
      view, [=] AMREX_GPU_DEVICE(auto) noexcept { return make_density(1.0); });
  (void)scratch;
}
#elif defined(CASE_INACTIVE_AXIS_SCRATCH)
// Stencil::isotropic(1) defaults to dims=3, leaving inactive axes non-zero.
void rejected(WideView const &view) {
  constexpr Stencil bad = Stencil::isotropic(1);
  auto const scratch = pyquokka::derive_cells<bad, Density>(
      view, [=] AMREX_GPU_DEVICE(auto) noexcept { return make_density(1.0); });
  (void)scratch;
}
#elif defined(CASE_HLLC_INACTIVE_AXIS)
// hllc_flux rejects a face normal outside the simulated dimensions.
pyquokka::hydro::EulerFlux
rejected(pyquokka::hydro::PrimitiveState const &state) {
  return pyquokka::hydro::hllc_flux<Axis::z>(state, state, 1.4);
}
#elif defined(CASE_HLLC_NEGATIVE_AXIS)
// hllc_flux rejects negative Axis values cast from integers.
pyquokka::hydro::EulerFlux
rejected(pyquokka::hydro::PrimitiveState const &state) {
  return pyquokka::hydro::hllc_flux<static_cast<Axis>(-1)>(state, state, 1.4);
}
#elif defined(CASE_PHYSICAL_FLUX_INVALID_AXIS)
pyquokka::hydro::EulerFlux
rejected(pyquokka::hydro::PrimitiveState const &state) {
  return pyquokka::hydro::physical_flux<static_cast<Axis>(3)>(state);
}
#elif defined(CASE_COMPONENT_ALONG_INVALID_AXIS)
amrex::Real rejected(amrex::GpuArray<amrex::Real, 3> const &vec) {
  return pyquokka::component_along<static_cast<Axis>(-1)>(vec);
}
#elif defined(CASE_CONSTRUCT_CELL_SCRATCH)
// Scratch comes only from derive_cells, which fills every cell.
pyquokka::CellScratch<narrow, Density> rejected(amrex::Box const &box) {
  return pyquokka::CellScratch<narrow, Density>(box);
}
#elif defined(CASE_SCRATCH_VIEW_FROM_TEMPORARY)
// A view borrowed from a temporary scratch would dangle.
auto rejected(WideView const &view) {
  return pyquokka::derive_cells<narrow, Density>(
             view, [=] AMREX_GPU_DEVICE(NarrowCell cell) noexcept {
               return view.at(cell);
             })
      .view<Density>();
}
#elif defined(CASE_SCRATCH_VIEW_MISSING)
auto rejected(pyquokka::CellScratch<narrow, Density> const &scratch) {
  return scratch.view<pyquokka::hydro::Pressure>();
}
#elif defined(CASE_SCRATCH_REPEATED_QUANTITY)
// Density stored twice could be told apart only by position.
auto rejected(pyquokka::CellScratch<narrow, Density, Density> const &scratch) {
  return scratch.view<Density>();
}
#elif defined(CASE_SCRATCH_VIEW_BY_POSITION)
auto rejected(pyquokka::CellScratch<narrow, Density> const &scratch) {
  return scratch.view<0>();
}
#elif defined(CASE_PER_AXIS_BY_POSITION)
amrex::Real rejected(pyquokka::PerAxis<amrex::Real> const &spacing) {
  return spacing[0];
}
#elif defined(CASE_PER_AXIS_BEYOND_LAST)
// A 1D value has no y entry; reading one from an array would be out of bounds.
amrex::Real rejected(pyquokka::PerAxis<amrex::Real, 1> const &spacing) {
  return spacing.along<Axis::y>();
}
#elif defined(CASE_PER_AXIS_TOO_MANY)
// PerAxis holds at most one entry per coordinate axis (x, y, z).
amrex::Real rejected(pyquokka::PerAxis<amrex::Real, 4> const &spacing) {
  return spacing.along<Axis::x>();
}
#elif defined(CASE_SCRATCH_FACE_ABOVE)
// Scratch of x extent 1 lets a face read only its two adjacent cells.
amrex::Real rejected(CellReadView<Density, narrow> const &derived,
                     LoopFace<Axis::x> face) {
  return derived.neighbor<1>(face).raw();
}
#elif defined(CASE_FAMILY_OFFSET)
Density rejected(WideFamily const &view, LoopCell cell, SpeciesIndex member) {
  return view.at<3>(cell, member);
}
#elif defined(CASE_FAMILY_FACE_OFFSET)
Density rejected(WideFamily const &view, LoopFace<Axis::x> face,
                 SpeciesIndex member) {
  return view.neighbor<2>(face, member);
}
#elif defined(CASE_FAMILY_RAW_INDEX)
// Members cannot be selected by integer.
Density rejected(WideFamily const &view, LoopCell cell) {
  return view.at(cell, 0);
}
#elif defined(CASE_FAMILY_OTHER_INDEX)
// An index of one family does not select a member of another.
Density rejected(WideFamily const &view, LoopCell cell,
                 pyquokka::FamilyIndex<Groups> member) {
  return view.at(cell, member);
}
#elif defined(CASE_FAMILY_PARAMETER_RAW_INDEX)
amrex::Real rejected(pyquokka::FamilyValues<Species> const &values) {
  return values[0];
}
#elif defined(CASE_CONSTRUCT_FAMILY_INDEX)
SpeciesIndex rejected() { return SpeciesIndex(0); }
#elif defined(CASE_CONSTRUCT_FAMILY)
pyquokka::Family<Species> rejected() { return pyquokka::Family<Species>(2); }
#elif defined(CASE_CONSTRUCT_FAMILY_READ_VIEW)
WideFamily rejected(pyquokka::RealCellReadView const &raw) {
  return WideFamily(raw);
}
#elif defined(CASE_CONSTRUCT_FAMILY_FLUX_VIEW)
XFamilyFlux rejected(pyquokka::RealFaceFluxView const &raw) {
  return XFamilyFlux(raw);
}
#elif defined(CASE_CONSTRUCT_FAMILY_DIRECTIONAL_FLUX_VIEW)
pyquokka::FamilyDirectionalFluxView<Density, Species>
rejected(amrex::Array<pyquokka::RealFaceFluxView, AMREX_SPACEDIM> const &raw) {
  return pyquokka::FamilyDirectionalFluxView<Density, Species>(raw);
}
#elif defined(CASE_CONSTRUCT_FAMILY_VALUES)
pyquokka::FamilyValues<Species> rejected(std::span<amrex::Real const> raw) {
  return pyquokka::FamilyValues<Species>(raw);
}
#elif defined(CASE_CONSTRUCT_FAMILY_CELL_SCRATCH)
pyquokka::FamilyCellScratch<narrow, Species, Density>
rejected(amrex::Box const &box) {
  return pyquokka::FamilyCellScratch<narrow, Species, Density>(box, 2);
}
#elif defined(CASE_FAMILY_SCRATCH_VIEW_FROM_TEMPORARY)
auto rejected(WideFamily const &view) {
  return pyquokka::derive_family_cells<narrow, Density>(
             view, [=] AMREX_GPU_DEVICE(NarrowCell cell,
                                        SpeciesIndex member) noexcept {
               return view.at(cell, member);
             })
      .view<Density>();
}
#elif defined(CASE_FAMILY_SCRATCH_VIEW_MISSING)
auto rejected(
    pyquokka::FamilyCellScratch<narrow, Species, Density> const &scratch) {
  return scratch.view<pyquokka::hydro::Pressure>();
}
#elif defined(CASE_FAMILY_SCRATCH_REPEATED_QUANTITY)
auto rejected(
    pyquokka::FamilyCellScratch<narrow, Species, Density, Density> const
        &scratch) {
  return scratch.view<Density>();
}
#elif defined(CASE_FAMILY_GROWN_OVERREACH)
void rejected(WideFamily const &view) {
  auto const scratch = pyquokka::derive_family_cells<narrow, Density>(
      view, [=] AMREX_GPU_DEVICE(NarrowCell cell, SpeciesIndex member) noexcept {
        return view.at<2>(cell, member);
      });
  (void)scratch;
}
#elif defined(CASE_DERIVE_FAMILY_WRONG_RESULT)
void rejected(WideFamily const &view) {
  auto const scratch =
      pyquokka::derive_family_cells<narrow, Density, pyquokka::hydro::Pressure>(
          view,
          [=] AMREX_GPU_DEVICE(NarrowCell cell, SpeciesIndex member) noexcept {
            return view.at(cell, member);
          });
  (void)scratch;
}
#elif defined(CASE_FAMILY_TAG_NULL)
struct NullTag {
  static constexpr char const *name = nullptr;
};
pyquokka::FamilyIndex<NullTag> rejected(pyquokka::FamilyIndex<NullTag> x) {
  return x;
}
#elif defined(CASE_FAMILY_TAG_EMPTY)
struct EmptyTag {
  static constexpr char const *name = "";
};
void rejected() {
  pyquokka::plugin::Field f("test.empty@1");
  f.members<EmptyTag>();
}
#elif defined(CASE_FAMILY_PARAMETER_MUTABLE_AT)
void rejected() {
  pyquokka::plugin::FamilyRealParameter<Species> p("weight", 1.0);
  p.mutable_at("AFTER_COARSE_STEP");
}
#elif defined(CASE_FAMILY_ALONG_INACTIVE_AXIS)
Density rejected(WideFamily const &view, LoopCell cell, SpeciesIndex member) {
  return view.along<Axis::z, 0>(cell, member);
}
#elif defined(CASE_FAMILY_STORE)
// Only fill_family_flux writes a family flux, so no member can be skipped.
void rejected(XFamilyFlux const &flux, LoopFace<Axis::x> face) {
  flux.store(face, FluxOf<Density>::from_raw(1.0));
}
#elif defined(CASE_FILL_WRONG_RESULT)
void rejected(XFamilyFlux const &flux, LoopFace<Axis::x> face) {
  pyquokka::fill_family_flux(flux, face,
                             [](SpeciesIndex) noexcept { return 1.0; });
}
#elif defined(CASE_DERIVE_WRONG_RESULT)
// The kernel must return exactly the scratch quantities, in order.
void rejected(WideView const &view) {
  auto const scratch =
      pyquokka::derive_cells<narrow, Density, pyquokka::hydro::Pressure>(
      view, [=] AMREX_GPU_DEVICE(NarrowCell cell) noexcept {
        return view.at(cell);
      });
  (void)scratch;
}
#endif

} // namespace
