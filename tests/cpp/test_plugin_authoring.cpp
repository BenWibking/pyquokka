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
static_assert(
    std::is_invocable_v<decltype(&XDensityFluxView::store),
                        XDensityFluxView const &, int, int, int,
                        pyquokka::FluxOf<pyquokka::hydro::Density> const &>);
static_assert(
    !std::is_invocable_v<decltype(&XDensityFluxView::store),
                         XDensityFluxView const &, int, int, int,
                         pyquokka::FluxOf<pyquokka::hydro::TotalEnergy> const &>);
static_assert(
    std::is_invocable_v<decltype(&EnergyRateView::store),
                        EnergyRateView const &, int, int, int,
                        pyquokka::RateOf<pyquokka::hydro::TotalEnergy> const &>);
static_assert(
    !std::is_invocable_v<decltype(&EnergyRateView::store),
                         EnergyRateView const &, int, int, int,
                         pyquokka::RateOf<pyquokka::hydro::Density> const &>);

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

void verify_typed_views_and_constitutive(std::string const &failure) {
  amrex::Box const cell_box(amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
                            amrex::IntVect(AMREX_D_DECL(3, 3, 3)));
  amrex::Box const xface_box = amrex::surroundingNodes(cell_box, 0);

  amrex::FArrayBox rho_fab(cell_box, 1);
  amrex::FArrayBox mom_fab(cell_box, 3);
  amrex::FArrayBox etot_fab(cell_box, 1);
  amrex::FArrayBox flux_fab(xface_box, 1);
  amrex::FArrayBox rate_fab(cell_box, 1);

  rho_fab.setVal<amrex::RunOn::Host>(2.0);
  mom_fab.setVal<amrex::RunOn::Host>(2.0, 0);
  mom_fab.setVal<amrex::RunOn::Host>(0.0, 1);
  mom_fab.setVal<amrex::RunOn::Host>(0.0, 2);
  // Kinetic energy density = 0.5 * 4 / 2 = 1.0; internal energy = 3.0.
  etot_fab.setVal<amrex::RunOn::Host>(4.0);
  flux_fab.setVal<amrex::RunOn::Host>(0.0);
  rate_fab.setVal<amrex::RunOn::Host>(0.0);

  Field density("density");
  Field momentum("momentum");
  momentum.shape({3});
  Field total_energy("total_energy");

  std::array<NamedCellReadView, 3> reads{{
      {"density", pyquokka::RealCellReadView(cell_box, rho_fab.const_array(), 1)},
      {"momentum",
       pyquokka::RealCellReadView(cell_box, mom_fab.const_array(), 3)},
      {"total_energy",
       pyquokka::RealCellReadView(cell_box, etot_fab.const_array(), 1)},
  }};
  std::array<NamedFaceFluxView, 1> fluxes{{
      {"density",
       pyquokka::RealFaceFluxView(xface_box, flux_fab.array(), 1, 0)},
  }};
  std::array<NamedCellSourceView, 1> sources{{
      {"total_energy",
       pyquokka::RealCellWriteView(cell_box, rate_fab.array(), 1)},
  }};

  OperatorInvocation invocation(reads, fluxes, sources, TaskContext{}, {});

  if (failure == "typed_read_component_mismatch") {
    static_cast<void>(invocation.read_as<pyquokka::hydro::Momentum>(density));
  }
  if (failure == "typed_flux_component_mismatch") {
    static_cast<void>(
        invocation.flux_as<pyquokka::hydro::Momentum, pyquokka::Axis::x>(
            density));
  }

  auto const rho_view = invocation.read_as<pyquokka::hydro::Density>(density);
  auto const mom_view = invocation.read_as<pyquokka::hydro::Momentum>(momentum);
  auto const etot_view =
      invocation.read_as<pyquokka::hydro::TotalEnergy>(total_energy);
  auto const flux_view =
      invocation.flux_as<pyquokka::hydro::Density, pyquokka::Axis::x>(density);
  auto const rate_view =
      invocation.source_as<pyquokka::hydro::TotalEnergy>(total_energy);

  assert(rho_view.valid_box(1) == amrex::grow(cell_box, -1));
  auto const rho = rho_view.at(1, 0, 0);
  auto const mom = mom_view.at(1, 0, 0);
  auto const etot = etot_view.at(1, 0, 0);

  auto const eint = pyquokka::hydro::recover_internal_energy(etot, mom, rho);
  assert(eint.ok());
  assert(std::abs(eint.value().raw() - 3.0) < 1e-12);

  amrex::Real const gamma = 5.0 / 3.0;
  auto const pressure =
      pyquokka::hydro::ideal_gas_pressure(rho, eint.value(), gamma);
  assert(pressure.ok());
  assert(std::abs(pressure.value().raw() - 2.0) < 1e-12);

  auto const prim =
      pyquokka::hydro::conserved_to_primitive(rho, mom, etot, gamma);
  assert(pyquokka::hydro::valid(prim));
  assert(std::abs(prim.pressure - 2.0) < 1e-12);

  auto const flux =
      pyquokka::hydro::euler_hllc_flux(prim, prim, gamma, pyquokka::Axis::x);
  flux_view.store(1, 0, 0, flux.mass);
  assert(std::abs(flux_fab.const_array()(1, 0, 0) - 2.0) < 1e-12);

  rate_view.store(
      1, 0, 0, pyquokka::RateOf<pyquokka::hydro::TotalEnergy>::from_raw(-0.25));
  assert(std::abs(rate_fab.const_array()(1, 0, 0) + 0.25) < 1e-12);

  // Kinetic energy exceeds total energy -> invalid internal energy recovery.
  etot_fab.setVal<amrex::RunOn::Host>(0.5);
  auto const bad_eint = pyquokka::hydro::recover_internal_energy(
      etot_view.at(1, 0, 0), mom, rho);
  assert(!bad_eint.ok());
  auto const bad_prim = pyquokka::hydro::conserved_to_primitive(
      rho, mom, etot_view.at(1, 0, 0), gamma);
  assert(!pyquokka::hydro::valid(bad_prim));

  // Verify guarded AbsoluteTime / Duration arithmetic.
  auto const t0 = pyquokka::QuantityAccess::make<pyquokka::AbsoluteTime>(1.5);
  auto const dt = pyquokka::QuantityAccess::make<pyquokka::Duration>(0.25);
  auto const t1 = t0 + dt;
  assert(std::abs((t1 - t0).raw() - 0.25) < 1e-12);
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
                .evaluate([](DiagnosticInvocation const &) {
                  return DiagnosticResults{{"value", 1.0}};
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
  verify_typed_views_and_constitutive(failure);
  if (!failure.empty()) {
    std::cout << "FATAL_CASE_RETURNED" << std::endl;
  }
}
