#include <AMReX_Reduce.H>

#include <pyquokka/plugin.hpp>

#include <cmath>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":" PYQUOKKA_STRINGIFY(PYQUOKKA_SPACEDIM)
    ",\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.diagnostic\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\"" PYQUOKKA_SDK_BUILD_ID
    "\"}")

namespace {

int initialize_accumulator(pyquokka_runtime_parameters_v3,
                           amrex::Real *accumulator, std::size_t size) {
  if (accumulator == nullptr || size != 1) {
    return 1;
  }
  accumulator[0] = 0.0;
  return 0;
}

int accumulate(pyquokka_cell_read_span_v3 reads,
               pyquokka::CellMaskReadView const &included,
               amrex::Real cell_volume, pyquokka_runtime_parameters_v3,
               amrex::Real *accumulator, std::size_t accumulator_size) {
  if (reads.size != 1 || accumulator == nullptr || accumulator_size != 1) {
    return 1;
  }
  auto const &values = reads.data[0].view;
  if (!values.ok() || !included.ok() || values.region() != included.region() ||
      cell_volume <= 0.0) {
    return 1;
  }

  auto const data = values.array();
  auto const mask = included.array();
  amrex::Reducer<amrex::ReduceOpSum, amrex::Real> reducer;
  using Reduction = decltype(reducer)::Result_t;
  reducer.eval(values.region(),
               [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Reduction {
                 return {mask(i, j, k) != 0 ? data(i, j, k) : 0.0};
               });
  accumulator[0] += amrex::get<0>(reducer.getResult()) * cell_volume;
  return 0;
}

int combine(amrex::Real *accumulator, amrex::Real const *other,
            std::size_t size) {
  if (accumulator == nullptr || other == nullptr || size != 1) {
    return 1;
  }
  accumulator[0] += other[0];
  return 0;
}

int initialize_state(pyquokka_runtime_parameters_v3, void *state,
                     std::size_t size) {
  if (state == nullptr || size != 2 * sizeof(amrex::Real)) {
    return 1;
  }
  auto *values = static_cast<amrex::Real *>(state);
  values[0] = 0.0;
  values[1] = 0.0;
  return 0;
}

int finalize(amrex::Real const *accumulator, std::size_t accumulator_size,
             pyquokka_runtime_parameters_v3, void *state,
             std::size_t state_size, amrex::Real *results,
             std::size_t result_count) {
  if (accumulator == nullptr || accumulator_size != 1 || state == nullptr ||
      state_size != 2 * sizeof(amrex::Real) || results == nullptr ||
      result_count != 2) {
    return 1;
  }
  auto *diagnostic_state = static_cast<amrex::Real *>(state);
  amrex::Real const mass = accumulator[0];
  if (diagnostic_state[0] == 0.0) {
    diagnostic_state[0] = 1.0;
    diagnostic_state[1] = mass;
  }
  amrex::Real const baseline = diagnostic_state[1];
  results[0] = mass;
  results[1] = baseline == 0.0 ? std::abs(mass - baseline)
                               : std::abs(mass - baseline) / std::abs(baseline);
  return 0;
}

constexpr const char *mass = "org.pyquokka.test.conserved_mass@1";
pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Plugin plugin;
  auto &component = plugin.add(
      Component::diagnostic_component("org.pyquokka.diagnostic:conserved_mass",
                                      {{"mass", "relative_mass_error"},
                                       1,
                                       2 * sizeof(amrex::Real),
                                       initialize_accumulator,
                                       accumulate,
                                       combine,
                                       initialize_state,
                                       finalize}));
  component
      .semantic(Semantic(mass)
                    .dimensions("scalar")
                    .centering(Centering::cell, "composite_reduction")
                    .persistence(Persistence::transient)
                    .conservation_role("diagnostic"))
      .provides({"diagnostic:org.pyquokka.test.conserved_mass@1"})
      .requirements({"field:$field", "service:SynchronizedAMRHierarchy"})
      .task(Task("ConservedMass")
                .reads({"$field"})
                .scope(Scope::hierarchy)
                .requires_synchronized_hierarchy())
      .parameter(Parameter::integer("every", 1).mutable_at("AFTER_COARSE_STEP"))
      .parameter(Parameter::semantic("field"));
  return plugin;
}

} // namespace

PYQUOKKA_PLUGIN(plugin_definition)
