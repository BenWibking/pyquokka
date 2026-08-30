#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>

#include <pyquokka/plugin.hpp>

#include <cmath>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":" PYQUOKKA_STRINGIFY(
        PYQUOKKA_SPACEDIM) ",\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
                           "\",\"manifest_schema\":1,\"plugin_id\":\"org."
                           "pyquokka.diagnostic\","
                           "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":"
                           "\"26.08\","
                           "\"real_precision\":\"double\",\"sdk_build_id\":"
                           "\"" PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

struct ConservedMassState {
  amrex::Real initialized = 0.0;
  amrex::Real baseline = 0.0;
};

pyquokka::plugin::DiagnosticResults
evaluate(pyquokka::plugin::DiagnosticInvocation const &invocation,
         pyquokka::plugin::SemanticParameter const &field) {
  amrex::Real mass = 0.0;
  for (std::size_t index = 0; index < invocation.level_count(); ++index) {
    auto const level = invocation.level(index);
    auto const values = level.read(field);
    if (values.components() != 1)
      throw std::invalid_argument("conserved mass requires a scalar field");
    auto const data = values.multifab().const_arrays();
    auto const included = level.included().const_arrays();
    int const component = values.component_offset();
    mass +=
        level.cell_volume() *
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
  amrex::ParallelDescriptor::ReduceRealSum(mass);

  auto state = invocation.load_state<ConservedMassState>();
  if (state.initialized == 0.0) {
    state.initialized = 1.0;
    state.baseline = mass;
  }
  amrex::Real const relative_error =
      state.baseline == 0.0
          ? std::abs(mass - state.baseline)
          : std::abs(mass - state.baseline) / std::abs(state.baseline);
  invocation.store_state(state);
  return {{"mass", mass}, {"relative_mass_error", relative_error}};
}

struct ConservedMassComponent;

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Semantic mass("org.pyquokka.test.conserved_mass@1");
  mass.dimensions("scalar")
      .centering(Centering::cell, "composite_reduction")
      .persistence(Persistence::transient)
      .conservation_role("diagnostic");
  IntegerParameter every("every", 1);
  every.mutable_at("AFTER_COARSE_STEP");
  SemanticParameter field("field");

  Plugin plugin;
  auto &component =
      plugin.add(Component::diagnostic_component<ConservedMassComponent>(
          "org.pyquokka.diagnostic:conserved_mass",
          DiagnosticDefinition({"mass", "relative_mass_error"})
              .state(ConservedMassState{})));
  component.semantic(mass)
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

PYQUOKKA_PLUGIN(plugin_definition)
