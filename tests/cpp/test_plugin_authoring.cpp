#include <AMReX_FArrayBox.H>

#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include "runtime_environment.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace pyquokka::plugin;

// Compile-time negative contract tests for nominal quantities, constitutive
// conversions, non-default-constructible effect wrappers, and typed views.
struct TestMhdTotalEnergyTag {};
struct TestCosmoFormulation {};
using TestMhdTotalEnergy = pyquokka::Quantity<TestMhdTotalEnergyTag>;
using TestComovingDensity =
    pyquokka::Quantity<pyquokka::hydro::MassDensityTag,
                       pyquokka::Comoving<TestCosmoFormulation>>;

static_assert(std::is_trivially_copyable_v<pyquokka::hydro::Density>);
static_assert(std::is_standard_layout_v<pyquokka::hydro::Density>);
static_assert(sizeof(pyquokka::hydro::Density) == sizeof(amrex::Real));
static_assert(std::is_trivially_copyable_v<pyquokka::hydro::Momentum>);
static_assert(std::is_standard_layout_v<pyquokka::hydro::Momentum>);
static_assert(sizeof(pyquokka::hydro::Momentum) == 3 * sizeof(amrex::Real));
static_assert(std::is_trivially_copyable_v<pyquokka::hydro::EulerFaceFlux>);
static_assert(std::is_standard_layout_v<pyquokka::hydro::EulerFaceFlux>);

static_assert(
    !std::is_convertible_v<amrex::Real, pyquokka::hydro::InternalEnergy>);
static_assert(
    !std::is_constructible_v<pyquokka::hydro::InternalEnergy, amrex::Real>);
static_assert(!std::is_convertible_v<pyquokka::hydro::TotalEnergy,
                                     pyquokka::hydro::InternalEnergy>);
static_assert(!std::is_same_v<pyquokka::hydro::TotalEnergy,
                              pyquokka::hydro::InternalEnergy>);

static_assert(std::is_invocable_v<decltype(pyquokka::hydro::ideal_gas_pressure),
                                  pyquokka::hydro::Density,
                                  pyquokka::hydro::InternalEnergy,
                                  amrex::Real>);
static_assert(
    !std::is_invocable_v<decltype(pyquokka::hydro::ideal_gas_pressure),
                         pyquokka::hydro::Density,
                         pyquokka::hydro::TotalEnergy, amrex::Real>);
static_assert(
    !std::is_invocable_v<decltype(pyquokka::hydro::ideal_gas_pressure),
                         pyquokka::hydro::Density, amrex::Real, amrex::Real>);

static_assert(
    std::is_invocable_v<decltype(pyquokka::hydro::recover_internal_energy),
                        pyquokka::hydro::TotalEnergy,
                        pyquokka::hydro::Momentum, pyquokka::hydro::Density>);
static_assert(
    !std::is_invocable_v<decltype(pyquokka::hydro::recover_internal_energy),
                         TestMhdTotalEnergy, pyquokka::hydro::Momentum,
                         pyquokka::hydro::Density>);

static_assert(!std::is_default_constructible_v<pyquokka::hydro::EulerFaceFlux>);
static_assert(
    !std::is_default_constructible_v<pyquokka::FluxOf<pyquokka::hydro::Density>>);
static_assert(
    !std::is_default_constructible_v<
        pyquokka::RateOf<pyquokka::hydro::TotalEnergy>>);

using XDensityFluxView =
    pyquokka::FaceFluxView<pyquokka::FluxOf<pyquokka::hydro::Density>,
                           pyquokka::Axis::x>;
using YDensityFluxView =
    pyquokka::FaceFluxView<pyquokka::FluxOf<pyquokka::hydro::Density>,
                           pyquokka::Axis::y>;
using EnergyRateView =
    pyquokka::CellRateView<pyquokka::RateOf<pyquokka::hydro::TotalEnergy>>;

static_assert(!std::is_same_v<XDensityFluxView, YDensityFluxView>);
template <typename View, typename Flux>
concept StoresAtInts = requires(View const &view, Flux const &flux) {
  view.store(0, 0, 0, flux);
};
template <typename View, typename Face, typename Flux>
concept StoresAtFace =
    requires(View const &view, Face face, Flux const &flux) {
      view.store(face, flux);
    };
// Unchecked integer store overloads are removed: views accept only bounded
// loop tokens from for_each_cell / for_each_face.
static_assert(!StoresAtInts<XDensityFluxView,
                            pyquokka::FluxOf<pyquokka::hydro::Density>>);
static_assert(!StoresAtInts<XDensityFluxView,
                            pyquokka::FluxOf<pyquokka::hydro::TotalEnergy>>);
static_assert(StoresAtFace<XDensityFluxView,
                           pyquokka::LoopFace<pyquokka::Axis::x>,
                           pyquokka::FluxOf<pyquokka::hydro::Density>>);
// A face visited on one axis cannot index a flux view of another axis.
static_assert(!StoresAtFace<XDensityFluxView,
                            pyquokka::LoopFace<pyquokka::Axis::y>,
                            pyquokka::FluxOf<pyquokka::hydro::Density>>);
// Loop indices are opaque: no construction from integers, no conversion.
static_assert(!std::is_constructible_v<pyquokka::LoopCell, int, int, int>);
static_assert(!std::is_constructible_v<pyquokka::LoopFace<pyquokka::Axis::x>,
                                       int, int, int>);
static_assert(!std::is_convertible_v<pyquokka::LoopFace<pyquokka::Axis::x>,
                                     pyquokka::LoopCell>);
static_assert(!std::is_convertible_v<pyquokka::LoopFace<pyquokka::Axis::x>,
                                     pyquokka::LoopFace<pyquokka::Axis::y>>);
static_assert(!std::is_constructible_v<
              pyquokka::GrownCell<pyquokka::plugin::isotropic_stencil(1)>, int,
              int, int>);
static_assert(!std::is_convertible_v<
              pyquokka::GrownCell<pyquokka::plugin::isotropic_stencil(1)>,
              pyquokka::LoopCell>);
static_assert(!std::is_convertible_v<
              pyquokka::LoopCell,
              pyquokka::GrownCell<pyquokka::plugin::isotropic_stencil(1)>>);
// Only the runtime binder (and CellScratch, for CellReadView) may construct
// typed views.
static_assert(!std::is_constructible_v<
              pyquokka::CellReadView<pyquokka::hydro::Density>,
              pyquokka::RealCellReadView const &>);
static_assert(!std::is_constructible_v<XDensityFluxView,
                                       pyquokka::RealFaceFluxView const &>);
static_assert(!std::is_constructible_v<EnergyRateView,
                                       pyquokka::RealCellWriteView const &>);
#if AMREX_SPACEDIM == 1
static_assert(!std::is_constructible_v<
              pyquokka::DirectionalFluxView<pyquokka::hydro::Density>,
              XDensityFluxView>);
#elif AMREX_SPACEDIM == 2
static_assert(!std::is_constructible_v<
              pyquokka::DirectionalFluxView<pyquokka::hydro::Density>,
              XDensityFluxView, YDensityFluxView>);
#endif
// The unchecked integer accessor must stay removed from CellReadView.
template <typename View>
concept HasRawIntegerAt = requires(View const &view) {
  view.at(0, 0, 0);
};
static_assert(!HasRawIntegerAt<pyquokka::CellReadView<
                  pyquokka::hydro::Density,
                  pyquokka::plugin::isotropic_stencil(2)>>);
static_assert(!HasRawIntegerAt<pyquokka::CellReadView<pyquokka::hydro::Density>>);
template <typename View, typename Cell, typename Rate>
concept StoresAtCell =
    requires(View const &view, Cell cell, Rate const &rate) {
      view.store(cell, rate);
    };
static_assert(!StoresAtInts<EnergyRateView,
                            pyquokka::RateOf<pyquokka::hydro::TotalEnergy>>);
static_assert(!StoresAtInts<EnergyRateView,
                            pyquokka::RateOf<pyquokka::hydro::Density>>);
static_assert(StoresAtCell<EnergyRateView, pyquokka::LoopCell,
                           pyquokka::RateOf<pyquokka::hydro::TotalEnergy>>);
static_assert(!StoresAtCell<EnergyRateView, pyquokka::LoopCell,
                            pyquokka::RateOf<pyquokka::hydro::Density>>);
// A face index cannot store into a cell-centered rate view.
static_assert(!StoresAtCell<EnergyRateView,
                            pyquokka::LoopFace<pyquokka::Axis::x>,
                            pyquokka::RateOf<pyquokka::hydro::TotalEnergy>>);

static_assert(!std::is_same_v<pyquokka::AbsoluteTime, pyquokka::Duration>);
static_assert(
    !std::is_assignable_v<pyquokka::AbsoluteTime &, pyquokka::Duration>);
static_assert(
    std::is_same_v<decltype(std::declval<pyquokka::AbsoluteTime>() +
                            std::declval<pyquokka::Duration>()),
                   pyquokka::AbsoluteTime>);
static_assert(
    std::is_same_v<decltype(std::declval<pyquokka::AbsoluteTime>() -
                            std::declval<pyquokka::AbsoluteTime>()),
                   pyquokka::Duration>);
static_assert(
    !std::is_same_v<pyquokka::GridVelocity, pyquokka::ParticleVelocity>);
static_assert(!std::is_same_v<pyquokka::hydro::Density, TestComovingDensity>);

// Untyped view lookups are private to OperatorInvocation (not callable by
// source-plugin callbacks).
template <typename T>
concept HasPublicUntypedRead = requires(T const &inv, Field const &f) {
  inv.read(f);
};
template <typename T>
concept HasPublicUntypedFlux = requires(T const &inv, Field const &f) {
  inv.flux(f, 0);
};
template <typename T>
concept HasPublicUntypedSource = requires(T const &inv, Field const &f) {
  inv.source(f);
};
static_assert(!HasPublicUntypedRead<OperatorInvocation>);
static_assert(!HasPublicUntypedFlux<OperatorInvocation>);
static_assert(!HasPublicUntypedSource<OperatorInvocation>);

// Diagnostics cannot return bare rank-local scalars; values must originate
// from runtime-owned reductions or IO-processor broadcasts.
static_assert(!std::is_default_constructible_v<GlobalDiagnosticValue>);
static_assert(!std::is_convertible_v<amrex::Real, GlobalDiagnosticValue>);
static_assert(!std::is_constructible_v<GlobalDiagnosticValue, amrex::Real>);
static_assert(
    !std::is_default_constructible_v<HierarchyReduction<amrex::Real, Sum>>);
static_assert(!std::is_constructible_v<HierarchyReduction<amrex::Real, Sum>,
                                       amrex::Real>);
static_assert(!std::is_default_constructible_v<IoProcessorResult<amrex::Real>>);
static_assert(
    !std::is_constructible_v<IoProcessorResult<amrex::Real>, amrex::Real>);
// Diagnostic tokens and views are opaque and cannot be constructed directly
// or indexed by level position or raw coverage mask.
static_assert(!std::is_constructible_v<DiagnosticCell, int, int, int, int>);
static_assert(!std::is_constructible_v<DiagnosticScalarView,
                                       amrex::MultiArray4<amrex::Real const>,
                                       int>);
template <typename T>
concept HasDiagnosticLevelByIndex = requires(T const &inv) { inv.level(0); };
template <typename T>
concept HasDiagnosticRawIncluded = requires(T const &lvl) { lvl.included(); };
static_assert(!HasDiagnosticLevelByIndex<DiagnosticInvocation>);
static_assert(!HasDiagnosticRawIncluded<DiagnosticLevel>);

// Index and ownership types cannot be implicitly confused.
static_assert(
    !std::is_same_v<pyquokka::GlobalCellIndex, pyquokka::LocalCellIndex>);
static_assert(!std::is_convertible_v<pyquokka::GlobalCellIndex,
                                     pyquokka::LocalCellIndex>);
static_assert(!std::is_convertible_v<pyquokka::LocalCellIndex,
                                     pyquokka::GlobalCellIndex>);

constexpr pyquokka::Stencil test_anisotropic_stencil =
#if AMREX_SPACEDIM == 1
    pyquokka::Stencil::cells({{-2, 2}});
#else
    pyquokka::Stencil::cells({{-2, 2}, {-1, 1}});
#endif
constexpr pyquokka::Stencil test_unit_stencil =
    pyquokka::plugin::isotropic_stencil(1);

struct TestTypedStateViews {
  pyquokka::CellReadView<pyquokka::hydro::Density, test_anisotropic_stencil>
      density;
  pyquokka::CellReadView<pyquokka::hydro::Momentum, test_unit_stencil> momentum;
  pyquokka::CellReadView<pyquokka::hydro::TotalEnergy> total_energy;
};

// Offsets inside the declared stencil are usable; the rejected cases are
// compile-fail tests in tests/cpp/stencil_offset_cases.cpp.
static_assert(test_anisotropic_stencil.valid_for_dimension(AMREX_SPACEDIM));
static_assert(pyquokka::Stencil::zero().valid_for_dimension(AMREX_SPACEDIM));
static_assert(!pyquokka::Stencil::cells({{1, 2}}).valid_for_dimension(1));
static_assert(!pyquokka::Stencil::cells({{-2, -1}}).valid_for_dimension(1));
static_assert(!pyquokka::Stencil::isotropic(1, 2).valid_for_dimension(1));
static_assert(!pyquokka::Stencil::isotropic(1, 3).valid_for_dimension(2));
static_assert(!pyquokka::Stencil::along(-1, 1).valid_for_dimension(AMREX_SPACEDIM));
static_assert(!pyquokka::Stencil::along(3, 1).valid_for_dimension(AMREX_SPACEDIM));
static_assert(!pyquokka::Stencil::along(-1, 0).valid_for_dimension(AMREX_SPACEDIM));
static_assert(test_anisotropic_stencil.contains_cell_offset(-2, 0, 0));
static_assert(test_anisotropic_stencil.contains_cell_offset(2, 0, 0));
static_assert(!test_anisotropic_stencil.contains_cell_offset(3, 0, 0));
static_assert(!test_anisotropic_stencil.contains_cell_offset(0, 0, 1));
static_assert(test_anisotropic_stencil.contains_face_offset(0, -2));
static_assert(test_anisotropic_stencil.contains_face_offset(0, 1));
static_assert(!test_anisotropic_stencil.contains_face_offset(0, 2));
static_assert(!test_anisotropic_stencil.contains_face_offset(0, -3));
static_assert(!test_anisotropic_stencil.contains_face_offset(
    0, std::numeric_limits<int>::max()));
static_assert(!pyquokka::Stencil::zero().contains_face_offset(0, 0));
static_assert(!pyquokka::Stencil::zero().contains_face_offset(0, -1));
static_assert(pyquokka::Stencil::zero().contains_cell_offset(0, 0, 0));
#if AMREX_SPACEDIM >= 2
static_assert(test_anisotropic_stencil.contains_cell_offset(0, 1, 0));
static_assert(!test_anisotropic_stencil.contains_cell_offset(0, 2, 0));
static_assert(test_anisotropic_stencil.contains_face_offset(1, -1));
static_assert(test_anisotropic_stencil.contains_face_offset(1, 0));
static_assert(!test_anisotropic_stencil.contains_face_offset(1, 1));
#else
static_assert(!test_anisotropic_stencil.contains_cell_offset(0, 1, 0));
static_assert(!test_anisotropic_stencil.contains_face_offset(1, 0));
#endif

struct TestTypedFluxViews {
  pyquokka::DirectionalFluxView<pyquokka::hydro::Density> density;
};

struct TestTypedSourceViews {
  pyquokka::CellRateView<pyquokka::RateOf<pyquokka::hydro::TotalEnergy>>
      total_energy;
};

void verify_typed_views_and_constitutive(std::string const &failure) {
  amrex::Box const valid_box(amrex::IntVect(AMREX_D_DECL(2, 2, 2)),
                             amrex::IntVect(AMREX_D_DECL(3, 3, 3)));
  amrex::Box const cell_box = amrex::grow(
      valid_box,
      amrex::IntVect(AMREX_D_DECL(
          test_anisotropic_stencil.axis_ghost_width(0),
          test_anisotropic_stencil.axis_ghost_width(1),
          test_anisotropic_stencil.axis_ghost_width(2))));
  amrex::Box const unit_box = amrex::grow(valid_box, 1);
  amrex::Box const xface_box = amrex::surroundingNodes(valid_box, 0);
#if AMREX_SPACEDIM >= 2
  amrex::Box const yface_box = amrex::surroundingNodes(valid_box, 1);
#endif

  amrex::FArrayBox rho_fab(cell_box, 1);
  amrex::FArrayBox mom_fab(unit_box, 3);
  amrex::FArrayBox etot_fab(valid_box, 1);
  amrex::FArrayBox xflux_fab(xface_box, 1);
#if AMREX_SPACEDIM >= 2
  amrex::FArrayBox yflux_fab(yface_box, 1);
#endif
  amrex::FArrayBox rate_fab(valid_box, 1);

  rho_fab.setVal<amrex::RunOn::Host>(2.0);
  mom_fab.setVal<amrex::RunOn::Host>(2.0, 0);
  mom_fab.setVal<amrex::RunOn::Host>(0.0, 1);
  mom_fab.setVal<amrex::RunOn::Host>(0.0, 2);
  // Kinetic energy density = 0.5 * 4 / 2 = 1.0; internal energy = 3.0.
  etot_fab.setVal<amrex::RunOn::Host>(4.0);
  xflux_fab.setVal<amrex::RunOn::Host>(0.0);
#if AMREX_SPACEDIM >= 2
  yflux_fab.setVal<amrex::RunOn::Host>(0.0);
#endif
  rate_fab.setVal<amrex::RunOn::Host>(0.0);

  Field density("density");
  Field momentum("momentum");
  momentum.shape({3});
  Field total_energy("total_energy");

  // Component count mismatch is caught immediately at typed binding creation.
  bool rejected_binding = false;
  try {
    static_cast<void>(read_field<pyquokka::hydro::Momentum>(density));
  } catch (std::invalid_argument const &) {
    rejected_binding = true;
  }
  assert(rejected_binding);

  std::array<NamedCellReadView, 3> reads{{
      {"density", pyquokka::RealCellReadView(cell_box, rho_fab.const_array(), 1)},
      {"momentum",
       pyquokka::RealCellReadView(unit_box, mom_fab.const_array(), 3)},
      {"total_energy",
       pyquokka::RealCellReadView(valid_box, etot_fab.const_array(), 1)},
  }};
#if AMREX_SPACEDIM == 1
  std::array<NamedFaceFluxView, 1> fluxes{{
      {"density",
       pyquokka::RealFaceFluxView(xface_box, xflux_fab.array(), 1, 0)},
  }};
#else
  std::array<NamedFaceFluxView, 2> fluxes{{
      {"density",
       pyquokka::RealFaceFluxView(xface_box, xflux_fab.array(), 1, 0)},
      {"density",
       pyquokka::RealFaceFluxView(yface_box, yflux_fab.array(), 1, 1)},
  }};
#endif
  std::array<NamedCellSourceView, 1> sources{{
      {"total_energy",
       pyquokka::RealCellWriteView(valid_box, rate_fab.array(), 1)},
  }};

  OperatorInvocation invocation(reads, fluxes, sources, TaskContext{}, {});

  if (failure == "typed_read_component_mismatch") {
    static_cast<void>(
        detail::InvocationAccess::read_as<pyquokka::hydro::Momentum>(invocation,
                                                                     density));
  }
  if (failure == "typed_flux_component_mismatch") {
    static_cast<void>(detail::InvocationAccess::flux_as<
                      pyquokka::hydro::Momentum, pyquokka::Axis::x>(invocation,
                                                                    density));
  }

  // Exercise single typed registration builder with hand-authored view structs.
  Stencil const anisotropic = test_anisotropic_stencil;
  Component typed_component = Component::operator_component("test:typed");
  typed_component.task(
      typed_task("typed_op")
          .method_of_lines()
          .scope(Scope::level)
          .reads<TestTypedStateViews>(
              read_field<pyquokka::hydro::Density, test_anisotropic_stencil>(
                  density),
              read_field<pyquokka::hydro::Momentum, test_unit_stencil>(
                  momentum),
              read_field<pyquokka::hydro::TotalEnergy>(total_energy))
          .contributes_flux<TestTypedFluxViews>(
              flux_field<pyquokka::hydro::Density>(density))
          .contributes_source<TestTypedSourceViews>(
              source_field<pyquokka::hydro::TotalEnergy>(total_energy))
          .timestep([](TaskContext const &, ParameterLookup const &,
                       TestTypedStateViews const &views) {
            amrex::Real const max_eint =
                pyquokka::reduce_cells<amrex::ReduceOpMax>(
                    views.density,
                    [=](pyquokka::LoopCell cell) noexcept -> amrex::Real {
                      auto const rho = views.density.at(cell);
                      auto const mom = views.momentum.at(cell);
                      auto const etot = views.total_energy.at(cell);
                      assert(views.density.at<-1>(cell).raw() == rho.raw());
                      assert(views.density.at<1>(cell).raw() == rho.raw());
                      auto const eint = pyquokka::hydro::recover_internal_energy(
                          etot, mom, rho);
                      assert(eint.ok());
                      return eint.value().raw();
                    });
            assert(std::abs(max_eint - 3.0) < 1e-12);
            return amrex::Real{0.5};
          })
          .evaluate_rhs([](TaskContext const &, ParameterLookup const &,
                           TestTypedStateViews const &views,
                           TestTypedFluxViews const &flux_views,
                           TestTypedSourceViews const &source_views) {
            amrex::Real const gamma = 5.0 / 3.0;
            pyquokka::for_each_face(
                flux_views.density.axis<pyquokka::Axis::x>(),
                [=](pyquokka::LoopFace<pyquokka::Axis::x> xface) noexcept {
                  auto const rho = views.density.neighbor<-1>(xface);
                  assert(views.density.neighbor<0>(xface).raw() == rho.raw());
                  auto const prim = pyquokka::hydro::conserved_to_primitive(
                      rho, views.momentum.neighbor<-1>(xface),
                      pyquokka::QuantityAccess::make<
                          pyquokka::hydro::TotalEnergy>(4.0),
                      gamma);
                  assert(pyquokka::hydro::valid(prim));
                  assert(std::abs(prim.pressure - 2.0) < 1e-12);
                  auto const flux = pyquokka::hydro::euler_hllc_flux<
                      pyquokka::Axis::x>(prim, prim, gamma);
                  flux_views.density.axis<pyquokka::Axis::x>().store(xface,
                                                                     flux.mass);
                });
            pyquokka::for_each_cell(
                source_views.total_energy,
                [=](pyquokka::LoopCell cell) noexcept {
                  auto const prim = pyquokka::hydro::conserved_to_primitive(
                      views.density.at(cell), views.momentum.at(cell),
                      views.total_energy.at(cell), gamma);
                  assert(pyquokka::hydro::valid(prim));
                  source_views.total_energy.store(
                      cell,
                      pyquokka::RateOf<pyquokka::hydro::TotalEnergy>::from_raw(
                          -0.25));
                });
            return 0;
          })
          .build());

  assert(typed_component.tasks().size() == 1);
  assert(typed_component.tasks()[0].read_stencils().size() == 3);
  assert(typed_component.tasks()[0].read_stencils()[0].stencil == anisotropic);
  assert(typed_component.tasks()[0].read_stencils()[2].stencil ==
         Stencil::zero());

  TaskContext typed_ctx{};
  typed_ctx.task_id = "typed_op";
  if (failure == "typed_read_box_mismatch") {
    amrex::FArrayBox bad_etot_fab(cell_box, 1);
    std::array<NamedCellReadView, 3> bad_reads = reads;
    bad_reads[2] = {
        "total_energy",
        pyquokka::RealCellReadView(cell_box, bad_etot_fab.const_array(), 1)};
    (void)typed_component.invoke_timestep(bad_reads, typed_ctx, {});
  }
  if (failure == "typed_flux_box_mismatch") {
    amrex::Box const bad_xface_box = amrex::grow(xface_box, 1);
    amrex::FArrayBox bad_xflux_fab(bad_xface_box, 1);
    auto bad_fluxes = fluxes;
    bad_fluxes[0] = {
        "density",
        pyquokka::RealFaceFluxView(bad_xface_box, bad_xflux_fab.array(), 1, 0)};
    (void)typed_component.invoke_rhs(reads, bad_fluxes, sources, typed_ctx, {});
  }
  if (failure == "typed_source_box_mismatch") {
    amrex::FArrayBox bad_rate_fab(unit_box, 1);
    std::array<NamedCellSourceView, 1> bad_sources{{
        {"total_energy",
         pyquokka::RealCellWriteView(unit_box, bad_rate_fab.array(), 1)},
    }};
    (void)typed_component.invoke_rhs(reads, fluxes, bad_sources, typed_ctx, {});
  }
  assert(typed_component.invoke_timestep(reads, typed_ctx, {}) == 0.5);
  assert(typed_component.invoke_rhs(reads, fluxes, sources, typed_ctx, {}) == 0);
  constexpr int j_valid = AMREX_SPACEDIM >= 2 ? 2 : 0;
  assert(std::abs(xflux_fab.const_array()(2, j_valid, 0) - 2.0) < 1e-12);
  assert(std::abs(rate_fab.const_array()(2, j_valid, 0) + 0.25) < 1e-12);

  auto const rho_view =
      detail::InvocationAccess::read_as<pyquokka::hydro::Density>(invocation,
                                                                  density);
  auto const mom_view =
      detail::InvocationAccess::read_as<pyquokka::hydro::Momentum>(invocation,
                                                                   momentum);
  auto const etot_view =
      detail::InvocationAccess::read_as<pyquokka::hydro::TotalEnergy>(
          invocation, total_energy);
  assert(rho_view.valid_box(1) == amrex::grow(cell_box, -1));
  assert(rho_view.valid_box(isotropic_stencil(1)) == amrex::grow(cell_box, -1));
  assert(rho_view.valid_box() == cell_box);

  // Verify displaced cell and face reads on spatially varying data through the
  // bounded loop combinators so a sign or axis mistake cannot pass unnoticed.
  {
    amrex::Box const center_box(amrex::IntVect(AMREX_D_DECL(2, 2, 0)),
                                amrex::IntVect(AMREX_D_DECL(2, 2, 0)));
    amrex::Box const offset_box = amrex::grow(
        center_box,
        amrex::IntVect(AMREX_D_DECL(
            test_anisotropic_stencil.axis_ghost_width(0),
            test_anisotropic_stencil.axis_ghost_width(1),
            test_anisotropic_stencil.axis_ghost_width(2))));
    amrex::FArrayBox varying_fab(offset_box, 1);
    auto const arr = varying_fab.array();
    auto const encode = [](int i, int j, int k) noexcept -> amrex::Real {
      return 100.0 * static_cast<amrex::Real>(i) +
             10.0 * static_cast<amrex::Real>(j) +
             static_cast<amrex::Real>(k) + 1.0;
    };
    amrex::LoopOnCpu(offset_box, [&](int i, int j, int k) noexcept {
      arr(i, j, k, 0) = encode(i, j, k);
    });
    auto const varying_view = pyquokka::detail::ViewAccess::cell_read<
        pyquokka::hydro::Density, test_anisotropic_stencil>(
        pyquokka::RealCellReadView(offset_box, varying_fab.const_array(), 1));
    assert(varying_view.valid_box() == center_box);
    constexpr int j0 = AMREX_SPACEDIM >= 2 ? 2 : 0;
    static_assert(axis_stencil(pyquokka::Axis::x, 2) ==
                  pyquokka::Stencil::cells({{-2, 2}}));
    static_assert(axis_stencil(pyquokka::Axis::y, 1) ==
                  pyquokka::Stencil::cells({{0, 0}, {-1, 1}}));
    static_assert(axis_stencil(pyquokka::Axis::z, 1) ==
                  pyquokka::Stencil::cells({{0, 0}, {0, 0}, {-1, 1}}));
    int cell_visits = 0;
    pyquokka::for_each_cell(varying_view, [&](pyquokka::LoopCell center) {
      ++cell_visits;
      assert(varying_view.at<-2>(center).raw() == encode(0, j0, 0));
      assert(varying_view.at<-1>(center).raw() == encode(1, j0, 0));
      assert(varying_view.at(center).raw() == encode(2, j0, 0));
      assert(varying_view.at<1>(center).raw() == encode(3, j0, 0));
      assert(varying_view.at<2>(center).raw() == encode(4, j0, 0));
      assert((varying_view.along<pyquokka::Axis::x, -2>(center).raw() ==
              encode(0, j0, 0)));
      assert((varying_view.along<pyquokka::Axis::x, 1>(center).raw() ==
              encode(3, j0, 0)));
#if AMREX_SPACEDIM >= 2
      assert((varying_view.at<0, -1>(center).raw() == encode(2, j0 - 1, 0)));
      assert((varying_view.at<0, 1>(center).raw() == encode(2, j0 + 1, 0)));
      assert((varying_view.at<-2, 1>(center).raw() == encode(0, j0 + 1, 0)));
      assert((varying_view.at<2, -1>(center).raw() == encode(4, j0 - 1, 0)));
      assert((varying_view.along<pyquokka::Axis::y, -1>(center).raw() ==
              encode(2, j0 - 1, 0)));
      assert((varying_view.along<pyquokka::Axis::y, 1>(center).raw() ==
              encode(2, j0 + 1, 0)));
#endif
    });
    assert(cell_visits == 1);

    amrex::Box const single_xface(
        amrex::IntVect(AMREX_D_DECL(2, 2, 0)),
        amrex::IntVect(AMREX_D_DECL(2, 2, 0)),
        amrex::IntVect::TheDimensionVector(0));
    amrex::FArrayBox single_xflux_fab(single_xface, 1);
    auto const single_xflux = pyquokka::detail::ViewAccess::face_flux<
        pyquokka::FluxOf<pyquokka::hydro::Density>, pyquokka::Axis::x>(
        pyquokka::RealFaceFluxView(single_xface, single_xflux_fab.array(), 1,
                                   0));
    int xface_visits = 0;
    pyquokka::for_each_face(
        single_xflux, [&](pyquokka::LoopFace<pyquokka::Axis::x> xface) {
          ++xface_visits;
          assert(varying_view.neighbor<-2>(xface).raw() == encode(0, j0, 0));
          assert(varying_view.neighbor<-1>(xface).raw() == encode(1, j0, 0));
          assert(varying_view.neighbor<0>(xface).raw() == encode(2, j0, 0));
          assert(varying_view.neighbor<1>(xface).raw() == encode(3, j0, 0));
        });
    assert(xface_visits == 1);
#if AMREX_SPACEDIM >= 2
    amrex::Box const single_yface(
        amrex::IntVect(AMREX_D_DECL(2, 2, 0)),
        amrex::IntVect(AMREX_D_DECL(2, 2, 0)),
        amrex::IntVect::TheDimensionVector(1));
    amrex::FArrayBox single_yflux_fab(single_yface, 1);
    auto const single_yflux = pyquokka::detail::ViewAccess::face_flux<
        pyquokka::FluxOf<pyquokka::hydro::Density>, pyquokka::Axis::y>(
        pyquokka::RealFaceFluxView(single_yface, single_yflux_fab.array(), 1,
                                   1));
    int yface_visits = 0;
    pyquokka::for_each_face(
        single_yflux, [&](pyquokka::LoopFace<pyquokka::Axis::y> yface) {
          ++yface_visits;
          assert(varying_view.neighbor<-1>(yface).raw() == encode(2, j0 - 1, 0));
          assert(varying_view.neighbor<0>(yface).raw() == encode(2, j0, 0));
        });
    assert(yface_visits == 1);
#endif

    // Plugin-private scratch: derive_cells visits every cell of the update box
    // grown by the scratch extent exactly once, stores each returned quantity
    // in its own components, and hands back views that read those values at
    // the offsets the extent allows.
    constexpr pyquokka::Stencil scratch_extent =
        pyquokka::Stencil::cells({{-1, 1}});
    using ScratchCell = pyquokka::GrownCell<scratch_extent>;
    int scratch_visits = 0;
    auto const scratch = pyquokka::derive_cells<
        scratch_extent, pyquokka::hydro::Density, pyquokka::hydro::Momentum,
        pyquokka::hydro::TotalEnergy>(
        varying_view, [&](ScratchCell cell) {
          ++scratch_visits;
          assert((varying_view.along<pyquokka::Axis::x, -1>(cell).raw() ==
                  encode(cell.i() - 1, cell.j(), 0)));
#if AMREX_SPACEDIM >= 2
          assert((varying_view.along<pyquokka::Axis::y, 1>(cell).raw() ==
                  encode(cell.i(), cell.j() + 1, 0)));
#endif
          amrex::Real transverse = 0.0;
#if AMREX_SPACEDIM >= 2
          transverse = (varying_view.at<0, 1>(cell).raw());
#endif
          return amrex::makeTuple(
              pyquokka::QuantityAccess::make<pyquokka::hydro::Density>(
                  varying_view.at<-1>(cell).raw() +
                  varying_view.at<1>(cell).raw()),
              pyquokka::QuantityAccess::make<pyquokka::hydro::Momentum>(
                  amrex::GpuArray<amrex::Real, 3>{
                      varying_view.at<-1>(cell).raw(),
                      varying_view.at(cell).raw(),
                      varying_view.at<1>(cell).raw()}),
              pyquokka::QuantityAccess::make<pyquokka::hydro::TotalEnergy>(
                  transverse));
        });
    assert(scratch_visits == 3);
    auto const scratch_density = scratch.view<pyquokka::hydro::Density>();
    auto const scratch_momentum = scratch.view<pyquokka::hydro::Momentum>();
    auto const scratch_energy = scratch.view<pyquokka::hydro::TotalEnergy>();
    static_assert(std::is_same_v<
                  decltype(scratch_momentum),
                  pyquokka::CellReadView<pyquokka::hydro::Momentum,
                                         scratch_extent> const>);
    assert(scratch_density.region() ==
           amrex::grow(center_box, amrex::IntVect(AMREX_D_DECL(1, 0, 0))));
    assert(scratch_density.valid_box() == center_box);
    assert(scratch_momentum.region() == scratch_density.region());
    int scratch_reads = 0;
    pyquokka::for_each_cell(scratch_density, [&](pyquokka::LoopCell center) {
      ++scratch_reads;
      assert(scratch_density.at<-1>(center).raw() ==
             encode(0, j0, 0) + encode(2, j0, 0));
      assert(scratch_density.at(center).raw() ==
             encode(1, j0, 0) + encode(3, j0, 0));
      assert(scratch_density.at<1>(center).raw() ==
             encode(2, j0, 0) + encode(4, j0, 0));
      for (int shift = -1; shift <= 1; ++shift) {
        auto const momentum = shift < 0   ? scratch_momentum.at<-1>(center)
                              : shift > 0 ? scratch_momentum.at<1>(center)
                                          : scratch_momentum.at(center);
        assert(momentum[0] == encode(1 + shift, j0, 0));
        assert(momentum[1] == encode(2 + shift, j0, 0));
        assert(momentum[2] == encode(3 + shift, j0, 0));
      }
#if AMREX_SPACEDIM >= 2
      assert(scratch_energy.at<1>(center).raw() == encode(3, j0 + 1, 0));
#else
      assert(scratch_energy.at<1>(center).raw() == 0.0);
#endif
    });
    assert(scratch_reads == 1);
    pyquokka::for_each_face(
        single_xflux, [&](pyquokka::LoopFace<pyquokka::Axis::x> xface) {
          assert(scratch_density.neighbor<-1>(xface).raw() ==
                 encode(0, j0, 0) + encode(2, j0, 0));
          assert(scratch_density.neighbor<0>(xface).raw() ==
                 encode(1, j0, 0) + encode(3, j0, 0));
        });

    // A second scratch may be derived from the first: with zero extent it may
    // read the first at the first's full reach.
    auto const chained = pyquokka::derive_cells<pyquokka::Stencil{},
                                                pyquokka::hydro::Density>(
        scratch_density, [&](pyquokka::GrownCell<pyquokka::Stencil{}> cell) {
          return pyquokka::QuantityAccess::make<pyquokka::hydro::Density>(
              scratch_density.at<-1>(cell).raw() -
              scratch_density.at<1>(cell).raw());
        });
    auto const chained_density = chained.view<pyquokka::hydro::Density>();
    assert(chained_density.region() == center_box);
    pyquokka::for_each_cell(chained_density, [&](pyquokka::LoopCell center) {
      assert(chained_density.at(center).raw() ==
             encode(0, j0, 0) - encode(4, j0, 0));
    });
  }

  // Kinetic energy exceeds total energy -> invalid internal energy recovery.
  etot_fab.setVal<amrex::RunOn::Host>(0.5);
  pyquokka::for_each_cell(etot_view, [&](pyquokka::LoopCell probe) {
    auto const bad_eint = pyquokka::hydro::recover_internal_energy(
        etot_view.at(probe), mom_view.at(probe), rho_view.at(probe));
    assert(!bad_eint.ok());
    auto const bad_prim = pyquokka::hydro::conserved_to_primitive(
        rho_view.at(probe), mom_view.at(probe), etot_view.at(probe), 5.0 / 3.0);
    assert(!pyquokka::hydro::valid(bad_prim));
  });

  // Verify guarded AbsoluteTime / Duration arithmetic.
  auto const t0 = pyquokka::QuantityAccess::make<pyquokka::AbsoluteTime>(1.5);
  auto const dt = pyquokka::QuantityAccess::make<pyquokka::Duration>(0.25);
  auto const t1 = t0 + dt;
  assert(std::abs((t1 - t0).raw() - 0.25) < 1e-12);

  // Verify typed BoxCoordinates and LevelGeometry conversions.
  amrex::Box const shifted_box(amrex::IntVect(AMREX_D_DECL(4, 4, 4)),
                               amrex::IntVect(AMREX_D_DECL(7, 7, 7)));
  pyquokka::BoxCoordinates const coords(shifted_box);
  pyquokka::GlobalCellIndex const global_idx{
      amrex::IntVect(AMREX_D_DECL(6, 5, 4))};
  auto const local_idx = coords.to_local(global_idx);
  assert(local_idx.value == amrex::IntVect(AMREX_D_DECL(2, 1, 0)));
  assert(coords.to_global(local_idx) == global_idx);

  std::array<amrex::Real, AMREX_SPACEDIM> const lo{AMREX_D_DECL(0.0, 0.0, 0.0)};
  std::array<amrex::Real, AMREX_SPACEDIM> const hi{AMREX_D_DECL(1.0, 1.0, 1.0)};
  amrex::RealBox const physical_domain(lo.data(), hi.data());
  amrex::Box const domain_box(amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
                              amrex::IntVect(AMREX_D_DECL(7, 7, 7)));
  amrex::Geometry const amrex_geom(domain_box, physical_domain, 0,
                                   {AMREX_D_DECL(1, 1, 1)});
  pyquokka::LevelGeometry const level_geom(amrex_geom);
  auto const center =
      level_geom.cell_center(pyquokka::GlobalCellIndex{amrex::IntVect(0)});
  assert(std::abs(center[0] - 0.0625) < 1e-12);

  // Verify bounded diagnostic level iteration and uncovered-cell reductions
  // (Sum, Min, Max) exclude covered coarse cells.
  {
    amrex::BoxArray const boxes(domain_box);
    amrex::DistributionMapping const dmap(boxes);
    amrex::MultiFab field_mf(boxes, dmap, 2, 0);
    amrex::iMultiFab mask_mf(boxes, dmap, 1, 0);
    field_mf.setVal(999.0, 0, 1);
    field_mf.setVal(2.0, 1, 1);
    mask_mf.setVal(1);
    // Mark cell (0, ...) as covered and plant extreme values there; none of
    // Sum, Min, or Max may observe them.
    for (amrex::MFIter mfi(field_mf); mfi.isValid(); ++mfi) {
      auto const arr = field_mf.array(mfi);
      auto const mask = mask_mf.array(mfi);
      auto const origin = domain_box.smallEnd();
      auto const high = domain_box.bigEnd();
      arr(origin, 1) = -1.0e6;
      mask(origin, 0) = 0;
      arr(high, 1) = 10.0;
    }

    SemanticTypeParameter const target("field", "density");
    RuntimeParameterValue param{};
    param.name = "field";
    param.kind = ParameterKind::semantic_type;
    param.semantic_type = "density";
    std::array<RuntimeParameterValue, 1> const params{param};
    std::array<NamedMultiFabRead, 1> const diag_reads{
        NamedMultiFabRead{"density", &field_mf, 1, 1}};
    std::array<DiagnosticLevelData, 1> const diag_levels{DiagnosticLevelData{
        0, diag_reads, &mask_mf, &amrex_geom, level_geom.cell_volume()}};
    DiagnosticHierarchy const hierarchy{diag_levels, 2};
    DiagnosticInvocation const diag(hierarchy, params, {});

    int visited_levels = 0;
    amrex::Real sum = 0.0;
    amrex::Real min_val = std::numeric_limits<amrex::Real>::max();
    amrex::Real max_val = std::numeric_limits<amrex::Real>::lowest();
    diag.for_each_level([&](DiagnosticLevel const &level) {
      ++visited_levels;
      assert(level.level() == 0);
      auto const scalar = level.read_scalar(target);
      sum += level.reduce_uncovered<amrex::ReduceOpSum>(
          [=] AMREX_GPU_DEVICE(DiagnosticCell cell) noexcept {
            return scalar.at(cell);
          });
      min_val = std::min(
          min_val,
          level.reduce_uncovered<amrex::ReduceOpMin>(
              [=] AMREX_GPU_DEVICE(DiagnosticCell cell) noexcept {
                return scalar.at(cell);
              }));
      max_val = std::max(
          max_val,
          level.reduce_uncovered<amrex::ReduceOpMax>(
              [=] AMREX_GPU_DEVICE(DiagnosticCell cell) noexcept {
                return scalar.at(cell);
              }));
    });
    assert(visited_levels == 1);
    auto const total_cells = static_cast<amrex::Real>(domain_box.numPts());
    // 1 covered cell, 1 cell with value 10.0, remaining (total_cells - 2) cells
    // with value 2.0.
    amrex::Real const expected_sum = 10.0 + 2.0 * (total_cells - 2.0);
    assert(std::abs(sum - expected_sum) < 1e-12);
    assert(std::abs(min_val - 2.0) < 1e-12);
    assert(std::abs(max_val - 10.0) < 1e-12);

    // An all-covered level returns the reduction identities without observing
    // any covered cell values.
    mask_mf.setVal(0);
    diag.for_each_level([&](DiagnosticLevel const &level) {
      auto const scalar = level.read_scalar(target);
      assert(level.reduce_uncovered<amrex::ReduceOpSum>(
                 [=] AMREX_GPU_DEVICE(DiagnosticCell cell) noexcept {
                   return scalar.at(cell);
                 }) == 0.0);
      assert(level.reduce_uncovered<amrex::ReduceOpMin>(
                 [=] AMREX_GPU_DEVICE(DiagnosticCell cell) noexcept {
                   return scalar.at(cell);
                 }) == std::numeric_limits<amrex::Real>::max());
      assert(level.reduce_uncovered<amrex::ReduceOpMax>(
                 [=] AMREX_GPU_DEVICE(DiagnosticCell cell) noexcept {
                   return scalar.at(cell);
                 }) == std::numeric_limits<amrex::Real>::lowest());
    });
  }

  // Verify RealVectorParameter<N> supports arbitrary lengths (e.g. per-level
  // values) and positional indexing, while PerAxisRealParameter returns
  // PerAxis<Real> indexed by coordinate axis.
  {
    RealVectorParameter<4> const per_level("per_level", {1.0, 2.0, 3.0, 4.0});
    PerAxisRealParameter const axis_vel(
        "axis_vel", {AMREX_D_DECL(1.5, -2.5, 3.5)});
    std::array<amrex::Real, 4> const level_vals{10.0, 20.0, 30.0, 40.0};
    std::array<amrex::Real, AMREX_SPACEDIM> const vel_vals{
        AMREX_D_DECL(1.5, -2.5, 3.5)};
    RuntimeParameterValue p0{};
    p0.name = "per_level";
    p0.kind = ParameterKind::real_vector;
    p0.real_vector = level_vals;
    RuntimeParameterValue p1{};
    p1.name = "axis_vel";
    p1.kind = ParameterKind::real_vector;
    p1.real_vector = vel_vals;
    std::array<RuntimeParameterValue, 2> const vec_params{p0, p1};
    ParameterLookup const lookup(vec_params);

    auto const got_levels = lookup.get(per_level);
    static_assert(std::is_same_v<decltype(got_levels),
                                 std::array<amrex::Real, 4> const>);
    assert(got_levels[0] == 10.0 && got_levels[3] == 40.0);

    auto const got_vel = lookup.get(axis_vel);
    static_assert(std::is_same_v<decltype(got_vel),
                                 pyquokka::PerAxis<amrex::Real> const>);
    assert(got_vel.along<pyquokka::Axis::x>() == 1.5);
#if AMREX_SPACEDIM >= 2
    assert(got_vel.along<pyquokka::Axis::y>() == -2.5);
#endif
  }
}

bool throw_rhs = false;
int first_advances = 0;
int second_advances = 0;

Plugin definition() {
  Field density("density");
  density.dimensions(DimensionSpec::mass_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);
  RealParameter cfl("cfl", 0.8);
  cfl.mutable_at("AFTER_COARSE_STEP");
  SemanticTypeParameter selected_field("field", "density");

  Plugin plugin("test.source", "1.0.0");
  auto &first = plugin.add(Component::operator_component("test:first"));
  first.field(density)
      .provides({Capability::dt_constraint(density), Capability::flux(density)})
      .requirements({Capability::field(selected_field.resource())})
      .task(Task("shared")
                .method_of_lines()
                .reads({density})
                .contributes_flux({density.flux()})
                .footprint(-1, 1)
                .timestep([cfl](OperatorInvocation const &call) {
                  return call.get(cfl);
                })
                .evaluate_rhs([](OperatorInvocation const &) {
                  if (throw_rhs) {
                    throw std::runtime_error("injected plugin exception");
                  }
                  ++first_advances;
                  return 0;
                }))
      .task(Task("second").method_of_lines().timestep(
          [](OperatorInvocation const &) { return 7.0; }))
      .parameter(cfl)
      .parameter(selected_field)
      .expose_field("density", density);

  auto &second = plugin.add(Component::operator_component("test:second"));
  second.provides({Capability::physical_source(selected_field.resource())})
      .task(Task("source")
                .method_of_lines()
                .reads({selected_field.resource()})
                .contributes_source({selected_field.local_source()})
                .timestep([](OperatorInvocation const &) { return 42.0; })
                .evaluate_rhs([](OperatorInvocation const &) {
                  ++second_advances;
                  return 0;
                }));

  auto &integrator = plugin.add(Component::integrator_component(
      "test:integrator",
      [](IntegratorContext const &hierarchy, ScheduleBuilder &schedule) {
        if (hierarchy.max_level() != 1 || hierarchy.refinement_ratio() != 2 ||
            !hierarchy.subcycling()) {
          throw std::invalid_argument("unsupported hierarchy");
        }
        auto const coarse = Timestep::coarse();
        schedule.begin_coarse_step()
            .maybe_regrid(0)
            .zero_flux_register(0)
            .fill_ghosts(0, TimePoint::start)
            .integrate(0, coarse, ExplicitMethod::forward_euler())
            .fill_patch(1, TimePoint::midpoint, true)
            .integrate(1, coarse.refined_by(2), ExplicitMethod::forward_euler())
            .commit_fine_substep(1)
            .reflux(0)
            .average_down(0)
            .diagnostics()
            .steering_safe_point()
            .optional_checkpoint()
            .commit_coarse_step();
      }));
  integrator.provides({Capability::service("SynchronizedAMRHierarchy")});

  auto &diagnostic = plugin.add(Component::diagnostic_component(
      "test:diagnostic",
      DiagnosticDefinition({"value"}).state(amrex::Real{0.0})));
  diagnostic
      .task(Task("diagnostic")
                .reads({selected_field.resource()})
                .scope(Scope::hierarchy)
                .requires_synchronized_hierarchy()
                .evaluate([](DiagnosticInvocation const &call) {
                  return DiagnosticResults{
                      {"value", call.broadcast_from_io(1.0)}};
                }))
      .parameter(selected_field);
  return plugin;
}

} // namespace

int main(int argc, char **argv) {
  std::string const failure = argc > 1 ? argv[1] : "";
  pyquokka::runtime::RuntimeEnvironment environment(32);
  throw_rhs = failure == "callback_exception";

  // Moving Plugin preserves Component dispatch with no global adapter state.
  auto moved_plugin = definition();
  auto plugin = std::move(moved_plugin);
  auto const &components = plugin.components();
  assert(components.size() == 4);

  auto const &first = components[0];
  auto const &second = components[1];
  auto const &integrator = components[2];
  auto const &diagnostic = components[3];

  assert(first.kind() == ComponentKind::operator_component);
  assert(first.id() == "test:first");
  assert(first.fields().size() == 1);
  assert(first.fields()[0].id() == "density");
  assert(first.fields()[0].semantic_type().dimensions_value() ==
         DimensionSpec::mass_density());
  assert(first.fields()[0].semantic_type().centering_value() ==
         Centering::cell);
  assert(first.fields()[0].semantic_type().layout_value() == Layout::cell);
  assert(first.fields()[0].semantic_type().sampling_value() ==
         Sampling::cell_average);
  assert(first.fields()[0].semantic_type().evolution_value() ==
         Evolution::conserved);
  assert(first.fields()[0].semantic_type().measure_value() == Measure::proper);
  assert(first.fields()[0].semantic_type().frame_value() == Frame::none);
  assert(first.fields()[0].semantic_type().persistence_value() ==
         Persistence::checkpointed);
  assert(first.fields()[0].components() == 1);
  assert(first.tasks().size() == 2);
  assert(first.parameters().size() == 2);
  assert(first.exposed_fields().size() == 1);
  assert(first.provides_list()[0] == "field:density");
  assert(first.provides_list()[1] == "dt_constraint:density");
  assert(first.requirements_list()[0] == "field:$field");
  assert(first.tasks()[0].reads_list()[0] == "density");
  assert(first.tasks()[0].integration_form() == "method_of_lines");
  assert(first.tasks()[0].creates_list().empty());
  assert(first.tasks()[0].flux_contributions_list()[0] == "flux:density");
  assert(first.tasks()[0].source_contributions_list().empty());

  assert(second.tasks()[0].flux_contributions_list().empty());
  assert(second.tasks()[0].source_contributions_list()[0] == "source:$field");

  RuntimeParameterValue parameter{};
  parameter.name = "cfl";
  parameter.kind = ParameterKind::integer;
  parameter.integer = 2;
  std::array<RuntimeParameterValue, 1> parameters{parameter};
  TaskContext context{};

  context.task_id = "shared";
  assert(first.invoke_timestep({}, context, parameters) == 2.0);
  context.task_id = "source";
  assert(second.invoke_timestep({}, context, {}) == 42.0);
  context.task_id = "shared";
  assert(first.invoke_rhs({}, {}, {}, context, {}) == 0);
  context.task_id = "source";
  assert(second.invoke_rhs({}, {}, {}, context, {}) == 0);
  assert(first_advances == 1);
  assert(second_advances == 1);

  context.task_id = "second";
  assert(first.invoke_timestep({}, context, {}) == 7.0);
  if (failure == "unknown_task") {
    context.task_id = "unknown";
    (void)first.invoke_rhs({}, {}, {}, context, {});
  }
  if (failure == "missing_task") {
    context.task_id = "";
    (void)first.invoke_timestep({}, context, {});
  }
  if (failure == "parameter_kind") {
    parameters[0].kind = ParameterKind::real_vector;
    context.task_id = "shared";
    (void)first.invoke_timestep({}, context, parameters);
  }

  auto const nodes = integrator.expand_integrator(1, 2, true);
  assert(nodes.size() == 14);
  assert(nodes[0].kind == ScheduleNodeKind::begin_coarse_step);
  assert(nodes[3].kind == ScheduleNodeKind::fill_ghosts);
  assert(nodes[3].time == TimePoint::start);
  assert(nodes[4].kind == ScheduleNodeKind::advance);
  assert(nodes[4].dt_divisor == 1);
  assert(nodes[4].stage_index == 0);
  assert(nodes[4].stage_count == 1);
  assert(nodes[4].flux_weight == 1.0);
  assert(nodes[5].kind == ScheduleNodeKind::fill_patch);
  assert(nodes[5].level == 1);
  assert(nodes[5].time == TimePoint::midpoint);
  assert(nodes[5].coarse_temporal_interpolation);
  assert(nodes[6].kind == ScheduleNodeKind::advance);
  assert(nodes[6].dt_divisor == 2);
  assert(nodes.back().kind == ScheduleNodeKind::commit_coarse_step);
  assert(nodes.back().level == 0);

  bool rejected_hierarchy = false;
  try {
    static_cast<void>(integrator.expand_integrator(2, 2, true));
  } catch (std::invalid_argument const &) {
    rejected_hierarchy = true;
  }
  assert(rejected_hierarchy);

  assert(diagnostic.diagnostic_result_names().size() == 1);
  assert(diagnostic.diagnostic_result_names()[0] == "value");
  assert(diagnostic.diagnostic_state_size() == sizeof(amrex::Real));
  std::vector<std::byte> state_bytes(sizeof(amrex::Real));
  amrex::Real initial_sentinel = -1.0;
  std::memcpy(state_bytes.data(), &initial_sentinel, sizeof(initial_sentinel));
  diagnostic.initialize_diagnostic_state({}, state_bytes);
  amrex::Real initialized = -1.0;
  std::memcpy(&initialized, state_bytes.data(), sizeof(initialized));
  assert(initialized == 0.0);
  if (failure == "diagnostic_state") {
    diagnostic.initialize_diagnostic_state({}, {});
  }

  bool rejected_timestep = false;
  try {
    static_cast<void>(Timestep::coarse().refined_by(0));
  } catch (std::invalid_argument const &) {
    rejected_timestep = true;
  }
  assert(rejected_timestep);
  rejected_timestep = false;
  try {
    auto const large =
        Timestep::coarse().refined_by(std::numeric_limits<int>::max());
    static_cast<void>(large.refined_by(2));
  } catch (std::invalid_argument const &) {
    rejected_timestep = true;
  }
  assert(rejected_timestep);
  {
    Field carrier("test.carrier.cell_average@1");
    carrier.dimensions(DimensionSpec::mass_density())
        .centering(Centering::cell, Sampling::cell_average)
        .persistence(Persistence::checkpointed)
        .evolution(Evolution::conserved);
    RealParameter offset("energy_offset", -40.0);
    Field energy("test.energy.cell_average@1");
    energy.dimensions(DimensionSpec::energy_density())
        .centering(Centering::cell, Sampling::cell_average)
        .persistence(Persistence::checkpointed)
        .evolution(Evolution::conserved)
        .interpolate_relative_to(carrier, offset);
    auto relative = Component::operator_component("test:relative_interp");
    relative.field(carrier).field(energy).parameter(offset);
    assert(relative.fields().size() == 2);
    assert(relative.fields()[1].interpolation_carrier() == carrier.id());
    assert(relative.fields()[1].interpolation_coefficient() == offset.name());
  }
  verify_typed_views_and_constitutive(failure);
  if (!failure.empty()) {
    std::cout << "FATAL_CASE_RETURNED" << std::endl;
  }
}
