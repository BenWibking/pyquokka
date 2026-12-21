// ABOUTME: Compile-fail cases for static stencil offsets on CellReadView.
// ABOUTME: tests/check_stencil_offsets.py compiles this once per CASE_* macro.
//
// With no CASE_* macro defined this file must compile: it is the positive
// control, exercising every offset the declared stencils allow. Each CASE_*
// block adds exactly one read that the stencil does not allow and must be
// rejected with the diagnostic named in check_stencil_offsets.py.
#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/resolved_view.hpp>
#if defined(CASE_BINDING_STENCIL_MISMATCH)
#include <pyquokka/source/v1/plugin.hpp>
#endif

namespace {

using pyquokka::Axis;
using pyquokka::CellReadView;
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

[[maybe_unused]] amrex::Real allowed(WideView const &view,
                                     PointView const &point) {
  auto const cell = pyquokka::loop_cell(0, 0, 0);
  auto const xface = pyquokka::loop_face<Axis::x>(0, 0, 0);
  amrex::Real sum = point.at(cell).raw();
  sum += view.at<-2>(cell).raw() + view.at<-1>(cell).raw() +
         view.at(cell).raw() + view.at<1>(cell).raw() + view.at<2>(cell).raw();
  sum += view.neighbor<-2>(xface).raw() + view.neighbor<-1>(xface).raw() +
         view.neighbor<0>(xface).raw() + view.neighbor<1>(xface).raw();
#if AMREX_SPACEDIM >= 2
  auto const yface = pyquokka::loop_face<Axis::y>(0, 0, 0);
  sum += view.at<0, -1>(cell).raw() + view.at<2, 1>(cell).raw();
  sum += view.neighbor<-1>(yface).raw() + view.neighbor<0>(yface).raw();
#endif
  return sum;
}

#if defined(CASE_CELL_X_BELOW)
amrex::Real rejected(WideView const &view) {
  return view.at<-3>(pyquokka::loop_cell(0, 0, 0)).raw();
}
#elif defined(CASE_CELL_X_ABOVE)
amrex::Real rejected(WideView const &view) {
  return view.at<3>(pyquokka::loop_cell(0, 0, 0)).raw();
}
#elif defined(CASE_CELL_TRANSVERSE)
// Two cells in y: outside the y range in 2D, and there is no y axis in 1D.
amrex::Real rejected(WideView const &view) {
  return view.at<0, 2>(pyquokka::loop_cell(0, 0, 0)).raw();
}
#elif defined(CASE_CELL_Z)
amrex::Real rejected(WideView const &view) {
  return view.at<0, 0, 1>(pyquokka::loop_cell(0, 0, 0)).raw();
}
#elif defined(CASE_FACE_BELOW)
amrex::Real rejected(WideView const &view) {
  return view.neighbor<-3>(pyquokka::loop_face<Axis::x>(0, 0, 0)).raw();
}
#elif defined(CASE_FACE_ABOVE)
// The x range is [-2, 2], but a face may reach only +1: the flux at face f
// also updates cell f - 1, for which face + 2 is three cells away.
amrex::Real rejected(WideView const &view) {
  return view.neighbor<2>(pyquokka::loop_face<Axis::x>(0, 0, 0)).raw();
}
#elif defined(CASE_FACE_OTHER_AXIS)
// The y range is narrower than x (and absent in 1D), so an offset legal on an
// x face is rejected on a y face. Catches axis-index confusion.
amrex::Real rejected(WideView const &view) {
  return view.neighbor<1>(pyquokka::loop_face<Axis::y>(0, 0, 0)).raw();
}
#elif defined(CASE_ZERO_STENCIL_CELL)
amrex::Real rejected(PointView const &view) {
  return view.at<1>(pyquokka::loop_cell(0, 0, 0)).raw();
}
#elif defined(CASE_ZERO_STENCIL_FACE)
// A zero stencil permits no face-relative read at all.
amrex::Real rejected(PointView const &view) {
  return view.neighbor<0>(pyquokka::loop_face<Axis::x>(0, 0, 0)).raw();
}
#elif defined(CASE_INVALID_STENCIL_RANGE)
// An active axis range that excludes 0 is rejected at view instantiation.
using BadRangeView = CellReadView<Density, Stencil::cells({{1, 2}})>;
amrex::Real rejected(BadRangeView const &view) {
  return view.at<1>(pyquokka::loop_cell(0, 0, 0)).raw();
}
#elif defined(CASE_INACTIVE_AXIS_STENCIL)
// Stencil::isotropic(1) defaults to dims=3, so inactive axes are non-zero in
// 1D and 2D builds.
using InactiveAxisView = CellReadView<Density, Stencil::isotropic(1)>;
amrex::Real rejected(InactiveAxisView const &view) {
  return view.at(pyquokka::loop_cell(0, 0, 0)).raw();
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
#endif

} // namespace
