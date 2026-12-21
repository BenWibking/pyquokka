// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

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
  invocation.for_each_level([&](pyquokka::plugin::DiagnosticLevel const &level) {
    auto const values = level.read_scalar(field);
    local_mass +=
        level.level_geometry().cell_volume() *
        level.reduce_uncovered<amrex::ReduceOpSum>(
            [=] AMREX_GPU_DEVICE(
                pyquokka::plugin::DiagnosticCell cell) noexcept {
              return values.at(cell);
            });
  });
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
