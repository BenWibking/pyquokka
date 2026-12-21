// ABOUTME: Compile-fail cases for static stencil offsets and bounded loops.
// ABOUTME: tests/check_stencil_offsets.py compiles this once per CASE_* macro.
//
// With no CASE_* macro defined this file must compile: it is the positive
// control, exercising every offset the declared stencils allow as well as the
// bounded loop combinators. Each CASE_* block adds exactly one forbidden read,
// store, or token construction and must be rejected with the diagnostic named
// in check_stencil_offsets.py.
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
#endif

} // namespace
