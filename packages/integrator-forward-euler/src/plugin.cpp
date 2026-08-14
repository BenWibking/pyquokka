#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cstring>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":1,\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.integrator\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\""
    PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

const char* expand(int max_level, int refinement_ratio, int subcycling) {
  if (max_level == 0) {
    return R"json({"nodes":[
      {"kind":"BeginCoarseStep","level":null,"produces":["CoarseStepOpen"]},
      {"kind":"FillGhosts","level":0,"reads":["U[L0,old]"],"produces":["GhostValidity[U,L0,old,1]"],"time":"t"},
      {"kind":"Advance","level":0,"reads":["U[L0,old]","GhostValidity[U,L0,old,1]"],"creates":["U[L0,new]"],"dt":"dt"},
      {"kind":"Diagnostics","level":null,"produces":["SynchronizedAMRHierarchy"]},
      {"kind":"SteeringSafePoint","level":null,"requires":["SynchronizedAMRHierarchy"],"metadata":{"safe_point":"AFTER_COARSE_STEP"}},
      {"kind":"OptionalCheckpoint","level":null,"requires":["SynchronizedAMRHierarchy"]},
      {"kind":"CommitCoarseStep","level":0,"reads":["U[L0,new]"],"produces":["U[L0,old]","CoarseStepClosed"]}
    ]})json";
  }
  if (max_level != 1 || refinement_ratio != 2 || subcycling != 1) {
    return nullptr;
  }
  return R"json({"nodes":[
    {"kind":"BeginCoarseStep","level":null,"produces":["CoarseStepOpen"]},
    {"kind":"ZeroFluxRegister","level":0,"produces":["FluxDebt[L0/L1]=0"]},
    {"kind":"FillGhosts","level":0,"reads":["U[L0,old]"],"produces":["GhostValidity[U,L0,old,1]"],"time":"t"},
    {"kind":"Advance","level":0,"reads":["U[L0,old]","GhostValidity[U,L0,old,1]"],"creates":["U[L0,new]"],"contributes":["FluxDebt[L0/L1]"],"dt":"dt"},
    {"kind":"FillPatch","level":1,"reads":["U[L1,old]","U[L0,old]"],"produces":["GhostValidity[U,L1,old,1]"],"time":"t"},
    {"kind":"Advance","level":1,"reads":["U[L1,old]","GhostValidity[U,L1,old,1]"],"creates":["U[L1,new]"],"contributes":["FluxDebt[L0/L1]"],"dt":"dt/2"},
    {"kind":"CommitFineSubstep","level":1,"reads":["U[L1,new]"],"produces":["U[L1,old]"],"time":"t+dt/2"},
    {"kind":"FillPatch","level":1,"reads":["U[L1,old]","U[L0,old]","U[L0,new]"],"produces":["GhostValidity[U,L1,old,1]"],"time":"t+dt/2","metadata":{"coarse_temporal_interpolation":true}},
    {"kind":"Advance","level":1,"reads":["U[L1,old]","GhostValidity[U,L1,old,1]"],"creates":["U[L1,new]"],"contributes":["FluxDebt[L0/L1]"],"dt":"dt/2"},
    {"kind":"CommitFineSubstep","level":1,"reads":["U[L1,new]"],"produces":["U[L1,old]"],"time":"t+dt"},
    {"kind":"Reflux","level":0,"reads":["FluxDebt[L0/L1]","U[L0,new]"],"produces":["FluxDebt[L0/L1]=0","U[L0,new,refluxed]"]},
    {"kind":"AverageDown","level":0,"reads":["U[L1,old]","U[L0,new,refluxed]"],"produces":["SynchronizedAMRHierarchy"]},
    {"kind":"Diagnostics","level":null,"requires":["SynchronizedAMRHierarchy"]},
    {"kind":"SteeringSafePoint","level":null,"requires":["SynchronizedAMRHierarchy"],"metadata":{"safe_point":"AFTER_COARSE_STEP"}},
    {"kind":"OptionalCheckpoint","level":null,"requires":["SynchronizedAMRHierarchy","FluxDebt[L0/L1]=0"]},
    {"kind":"CommitCoarseStep","level":0,"reads":["U[L0,new,refluxed]"],"produces":["U[L0,old]","CoarseStepClosed"]}
  ]})json";
}

const pyquokka_integrator_api_v1 api = {
    sizeof(pyquokka_integrator_api_v1), 1, expand};

constexpr const char* contract = R"json(
{
  "authority": {"contribute": [], "create": []},
  "exposed_fields": {},
  "fields": [],
  "kind": "integrator",
  "owns": [],
  "parameters": {},
  "provides": ["service:SynchronizedAMRHierarchy"],
  "requires": [
    "effect:explicit_advance:org.pyquokka.test.advected_scalar.cell_average@1",
    "dt_constraint:org.pyquokka.test.advected_scalar.cell_average@1"
  ],
  "semantics": [],
  "tasks": []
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
      sizeof(pyquokka_component_v1), 1, PYQUOKKA_COMPONENT_INTEGRATOR_V1,
      "org.pyquokka.integrator:subcycled_forward_euler", contract, &api};
  return registry->register_component(registry->context, &component);
}
