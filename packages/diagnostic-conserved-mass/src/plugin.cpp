#include <AMReX_Reduce.H>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cstring>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":1,\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.diagnostic\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\"" PYQUOKKA_SDK_BUILD_ID
    "\"}")

namespace {

int reduce(pyquokka_cell_read_span_1d_v2 reads,
           pyquokka::CellMaskReadView1D const &included,
           amrex::Real cell_volume, pyquokka_runtime_parameters_v2,
           amrex::Real *results, std::size_t result_count) {
  if (reads.size != 1 || results == nullptr || result_count != 1) {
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
  results[0] = amrex::get<0>(reducer.getResult()) * cell_volume;
  return 0;
}

constexpr const char *result_names[] = {"mass"};
const pyquokka_diagnostic_api_v2 api = {
    sizeof(pyquokka_diagnostic_api_v2), 2, {1, result_names}, reduce};

constexpr const char *mass = "org.pyquokka.test.conserved_mass@1";
constexpr const char *scalar =
    "org.pyquokka.test.advected_scalar.cell_average@1";
constexpr pyquokka_semantic_descriptor_v2 semantics[] = {
    {mass,
     "float64",
     {0, nullptr},
     "scalar",
     PYQUOKKA_CENTERING_CELL_V2,
     "composite_reduction",
     PYQUOKKA_PERSISTENCE_TRANSIENT_V2,
     "diagnostic"}};
constexpr const char *provides[] = {
    "diagnostic:org.pyquokka.test.conserved_mass@1"};
constexpr const char *requirements[] = {
    "field:org.pyquokka.test.advected_scalar.cell_average@1",
    "service:SynchronizedAMRHierarchy"};
constexpr const char *task_reads[] = {scalar};
constexpr pyquokka_task_contract_v2 tasks[] = {{"ConservedMass",
                                                {1, task_reads},
                                                {0, nullptr},
                                                {0, nullptr},
                                                0,
                                                0,
                                                "hierarchy",
                                                1}};
constexpr pyquokka_parameter_v2 parameters[] = {
    {"every",
     PYQUOKKA_PARAMETER_INT_V2,
     1,
     0.0,
     {0, nullptr},
     "AFTER_COARSE_STEP"},
    {"field", PYQUOKKA_PARAMETER_NULL_V2, 0, 0.0, {0, nullptr}, nullptr}};
constexpr pyquokka_component_contract_v2 contract = {
    sizeof(pyquokka_component_contract_v2),
    2,
    semantics,
    1,
    nullptr,
    0,
    {0, nullptr},
    {1, provides},
    {2, requirements},
    {0, nullptr},
    {0, nullptr},
    tasks,
    1,
    parameters,
    2,
    nullptr,
    0};

} // namespace

extern "C" PYQUOKKA_EXPORT int
pyquokka_register_plugin_v2(pyquokka_plugin_registry_v2 *registry) {
  if (registry == nullptr || registry->api_version != 2 ||
      registry->struct_size < sizeof(pyquokka_plugin_registry_v2) ||
      registry->register_component == nullptr) {
    return 1;
  }
  if (std::strcmp(pyquokka_runtime_sdk_build_id_v1(), PYQUOKKA_SDK_BUILD_ID) !=
      0) {
    return 2;
  }
  const pyquokka_component_v2 component = {
      sizeof(pyquokka_component_v2),
      2,
      PYQUOKKA_COMPONENT_DIAGNOSTIC_V1,
      "org.pyquokka.diagnostic:conserved_mass",
      &contract,
      &api};
  return registry->register_component(registry->context, &component);
}
