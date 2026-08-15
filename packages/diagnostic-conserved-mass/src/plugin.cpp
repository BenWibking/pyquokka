#include <AMReX_Reduce.H>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cstring>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":1,\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.diagnostic\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\""
    PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

amrex::Real composite_mass(pyquokka::RealCellReadView1D const& values,
                           pyquokka::CellMaskReadView1D const& included,
                           amrex::Real cell_volume) {
  if (!values.ok() || !included.ok() ||
      values.region() != included.region() || cell_volume <= 0.0) {
    return 0.0;
  }

  auto const data = values.array();
  auto const mask = included.array();
  amrex::Reducer<amrex::ReduceOpSum, amrex::Real> reducer;
  using Reduction = decltype(reducer)::Result_t;
  reducer.eval(values.region(),
               [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Reduction {
                 return {mask(i, j, k) != 0 ? data(i, j, k) : 0.0};
               });
  return amrex::get<0>(reducer.getResult()) * cell_volume;
}

const pyquokka_diagnostic_api_v1 api = {
    sizeof(pyquokka_diagnostic_api_v1), 1, composite_mass};

constexpr const char* contract = R"json(
{
  "authority": {"contribute": [], "create": []},
  "exposed_fields": {},
  "fields": [],
  "kind": "diagnostic",
  "owns": [],
  "parameters": {
    "every": {"default": 1, "mutable_at": "AFTER_COARSE_STEP"},
    "field": {"default": null, "mutable_at": null}
  },
  "provides": ["diagnostic:org.pyquokka.test.conserved_mass@1"],
  "requires": [
    "field:org.pyquokka.test.advected_scalar.cell_average@1",
    "service:SynchronizedAMRHierarchy"
  ],
  "semantics": [{
    "centering": "cell",
    "conservation_role": "diagnostic",
    "dimensions": "scalar",
    "id": "org.pyquokka.test.conserved_mass@1",
    "persistence": "transient",
    "sampling": "composite_reduction",
    "scalar_type": "float64",
    "shape": []
  }],
  "tasks": [{
    "contributes": [],
    "creates": [],
    "footprint": [0, 0],
    "id": "ConservedMass",
    "reads": ["org.pyquokka.test.advected_scalar.cell_average@1"],
    "requires_synchronized_hierarchy": true,
    "scope": "hierarchy"
  }]
}
)json";

} // namespace

extern "C" PYQUOKKA_EXPORT int
pyquokka_register_plugin_v1(pyquokka_plugin_registry_v1* registry) {
  if (registry == nullptr || registry->api_version != 1 ||
      registry->struct_size < sizeof(pyquokka_plugin_registry_v1) ||
      registry->register_component == nullptr) {
    return 1;
  }
  if (std::strcmp(pyquokka_runtime_sdk_build_id_v1(),
                  PYQUOKKA_SDK_BUILD_ID) != 0) {
    return 2;
  }
  const pyquokka_component_v1 component = {
      sizeof(pyquokka_component_v1), 1, PYQUOKKA_COMPONENT_DIAGNOSTIC_V1,
      "org.pyquokka.diagnostic:conserved_mass", contract, &api};
  return registry->register_component(registry->context, &component);
}
