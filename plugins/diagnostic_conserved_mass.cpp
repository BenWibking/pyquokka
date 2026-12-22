// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <AMReX_ParReduce.H>

#include <pyquokka/source/v1/plugin.hpp>

#include <cmath>

namespace {

struct ConservedMassState {
  amrex::Real initialized = 0.0;
  amrex::Real baseline = 0.0;
};

pyquokka::plugin::DiagnosticResults
evaluate(pyquokka::plugin::DiagnosticInvocation const &invocation,
         pyquokka::plugin::SemanticTypeParameter const &field) {
  amrex::Real local_mass = 0.0;
  for (std::size_t index = 0; index < invocation.level_count(); ++index) {
    auto const level = invocation.level(index);
    auto const values = level.read(field);
    if (values.components() != 1)
      amrex::Abort("conserved mass requires a scalar field");
    auto const data = values.multifab().const_arrays();
    auto const included = level.included().const_arrays();
    int const component = values.component_offset();
    local_mass +=
        level.level_geometry().cell_volume() *
        amrex::ParReduce(amrex::TypeList<amrex::ReduceOpSum>{},
                         amrex::TypeList<amrex::Real>{}, values.multifab(),
                         amrex::IntVect(0),
                         [=] AMREX_GPU_DEVICE(
                             int box, int i, int j,
                             int k) noexcept -> amrex::GpuTuple<amrex::Real> {
                           return {included[box](i, j, k) != 0
                                       ? data[box](i, j, k, component)
                                       : 0.0};
                         });
  }
  auto const mass = invocation.reduce_sum(local_mass);
  auto const outflow = invocation.boundary_outflow(field);
  // What is in the domain plus what has left it cannot change.
  amrex::Real const accounted = mass.value() + outflow.value();

  auto state = invocation.load_state<ConservedMassState>();
  if (state.initialized == 0.0) {
    state.initialized = 1.0;
    state.baseline = accounted;
  }
  amrex::Real const relative_error =
      state.baseline == 0.0
          ? std::abs(accounted - state.baseline)
          : std::abs(accounted - state.baseline) / std::abs(state.baseline);
  invocation.store_state(state);
  return {{"mass", mass},
          {"outflow", outflow},
          {"relative_mass_error",
           invocation.derived_from(mass, relative_error)}};
}

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  SemanticType mass("org.pyquokka.test.conserved_mass@1");
  mass.dimensions(DimensionSpec::mass_quantity())
      .centering(Centering::cell, Sampling::composite_reduction)
      .persistence(Persistence::transient)
      .evolution(Evolution::none);
  IntegerParameter every("every", 1);
  every.mutable_at("AFTER_COARSE_STEP");
  SemanticTypeParameter field("field");

  Plugin plugin("org.pyquokka.diagnostic", "0.1.0");
  auto &component = plugin.add(Component::diagnostic_component(
      "org.pyquokka.diagnostic:conserved_mass",
      DiagnosticDefinition({"mass", "outflow", "relative_mass_error"})
          .state(ConservedMassState{})));
  component.semantic_type(mass)
      .provides({Capability::diagnostic(mass)})
      .requirements({Capability::field(field.resource()),
                     Capability::service("SynchronizedAMRHierarchy")})
      .task(Task("ConservedMass")
                .reads({field.resource()})
                .scope(Scope::hierarchy)
                .requires_synchronized_hierarchy()
                .evaluate([field](DiagnosticInvocation const &call) {
                  return evaluate(call, field);
                }))
      .parameter(every)
      .parameter(field);
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
