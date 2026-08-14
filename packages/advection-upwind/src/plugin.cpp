#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cmath>
#include <cstring>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":1,\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,\"plugin_id\":\"org.pyquokka.advection\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\""
    PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

constexpr const char* scalar_id =
    "org.pyquokka.test.advected_scalar.cell_average@1";

double dt_constraint(double dx, double velocity, double cfl) {
  if (dx <= 0.0 || cfl <= 0.0 || cfl > 1.0 || velocity == 0.0) {
    return -1.0;
  }
  return cfl * dx / std::abs(velocity);
}

int advance(const double* old_with_ghosts, double* next_valid,
            double* face_flux, std::size_t valid_cells,
            std::size_t ghost_cells, double dx, double dt,
            double velocity) {
  if (old_with_ghosts == nullptr || next_valid == nullptr ||
      face_flux == nullptr || valid_cells == 0 || ghost_cells < 1 ||
      dx <= 0.0 || dt < 0.0) {
    return 1;
  }
  for (std::size_t face = 0; face <= valid_cells; ++face) {
    const std::size_t source = velocity >= 0.0
                                   ? ghost_cells + face - 1
                                   : ghost_cells + face;
    face_flux[face] = velocity * old_with_ghosts[source];
  }
  const double scale = dt / dx;
  for (std::size_t cell = 0; cell < valid_cells; ++cell) {
    next_valid[cell] = old_with_ghosts[ghost_cells + cell] -
                       scale * (face_flux[cell + 1] - face_flux[cell]);
  }
  return 0;
}

const pyquokka_advection_api_v1 api = {
    sizeof(pyquokka_advection_api_v1), 1, dt_constraint, advance};

constexpr const char* contract = R"json(
{
  "authority": {
    "contribute": ["flux:org.pyquokka.test.advected_scalar.cell_average@1"],
    "create": ["next:org.pyquokka.test.advected_scalar.cell_average@1"]
  },
  "exposed_fields": {
    "scalar": "org.pyquokka.test.advected_scalar.cell_average@1"
  },
  "fields": [{
    "centering": "cell",
    "checkpoint_policy": "always",
    "components": 1,
    "persistence": "checkpointed",
    "scalar_type": "float64",
    "semantic_id": "org.pyquokka.test.advected_scalar.cell_average@1",
    "transfer_policy": "conservative_cell_average"
  }],
  "kind": "operator",
  "owns": ["org.pyquokka.test.advected_scalar.cell_average@1"],
  "parameters": {
    "cfl": {"default": 0.8, "mutable_at": "AFTER_COARSE_STEP"},
    "velocity": {"default": [1.0], "mutable_at": null}
  },
  "provides": [
    "field:org.pyquokka.test.advected_scalar.cell_average@1",
    "service:org.pyquokka.test.constant_advection_velocity@1",
    "effect:explicit_advance:org.pyquokka.test.advected_scalar.cell_average@1",
    "dt_constraint:org.pyquokka.test.advected_scalar.cell_average@1",
    "flux:org.pyquokka.test.advected_scalar.cell_average@1"
  ],
  "requires": [],
  "semantics": [
    {
      "centering": "cell",
      "conservation_role": "conserved",
      "dimensions": "dimensionless",
      "id": "org.pyquokka.test.advected_scalar.cell_average@1",
      "persistence": "checkpointed",
      "sampling": "cell_average",
      "scalar_type": "float64",
      "shape": []
    },
    {
      "centering": "face",
      "conservation_role": "flux",
      "dimensions": "scalar_per_time",
      "id": "org.pyquokka.test.advected_scalar.face_flux@1",
      "persistence": "transient",
      "sampling": "face_average",
      "scalar_type": "float64",
      "shape": []
    },
    {
      "centering": "cell",
      "conservation_role": "none",
      "dimensions": "length_per_time",
      "id": "org.pyquokka.test.constant_advection_velocity@1",
      "persistence": "transient",
      "sampling": "constant",
      "scalar_type": "float64",
      "shape": [1]
    }
  ],
  "tasks": [{
    "contributes": ["flux:org.pyquokka.test.advected_scalar.cell_average@1"],
    "creates": ["next:org.pyquokka.test.advected_scalar.cell_average@1"],
    "footprint": [-1, 1],
    "id": "UpwindAdvance",
    "reads": ["org.pyquokka.test.advected_scalar.cell_average@1"],
    "scope": "level"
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
      sizeof(pyquokka_component_v1), 1, PYQUOKKA_COMPONENT_OPERATOR_V1,
      "org.pyquokka.advection:upwind", contract, &api};
  return registry->register_component(registry->context, &component);
}

