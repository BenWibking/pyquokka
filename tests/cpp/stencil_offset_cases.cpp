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
#if defined(CASE_BINDING_STENCIL_MISMATCH)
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

[[maybe_unused]] void
allowed_family(WideFamily const &view, XFamilyFlux const &flux,
               pyquokka::FamilyValues<Species> const &weight) {
  pyquokka::for_each_face(
      flux, [=] AMREX_GPU_DEVICE(LoopFace<Axis::x> face) noexcept {
        auto const total = pyquokka::fold_family<FamilyTotal>(
            view.members(), [&](SpeciesIndex member) noexcept {
              return FamilyTotal{weight[member] *
                                 (view.neighbor<-2>(face, member).raw() +
                                  view.neighbor<1>(face, member).raw())};
            });
        pyquokka::fill_family_flux(
            flux, face, [&](SpeciesIndex member) noexcept {
              return FluxOf<Density>::from_raw(
                  total.value * view.neighbor<-1>(face, member).raw());
            });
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
#if AMREX_SPACEDIM >= 2
    sum += view.at<0, -1>(cell).raw() + view.at<2, 1>(cell).raw();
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
#if AMREX_SPACEDIM >= 2
        sum += view.at<1, -1>(cell).raw() + view.at<-1, 1>(cell).raw();
#endif
        return make_density(sum);
      });
  auto const derived = scratch.view<0>();
  auto const second = pyquokka::derive_cells<Stencil{}, Density, Density>(
      derived, [=] AMREX_GPU_DEVICE(PointCell cell) noexcept {
        return amrex::makeTuple(derived.at<-1>(cell), derived.at<1>(cell));
      });
  auto const low = second.view<0>();
  auto const high = second.view<1>();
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
      .view<0>();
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
  auto const scratch = pyquokka::derive_cells<narrow, Density, Density>(
      view, [=] AMREX_GPU_DEVICE(NarrowCell cell) noexcept {
        return view.at(cell);
      });
  (void)scratch;
}
#endif

} // namespace
