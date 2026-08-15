#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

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

amrex::Real dt_constraint(amrex::Real dx, amrex::Real velocity,
                          amrex::Real cfl) {
  if (dx <= 0.0 || cfl <= 0.0 || cfl > 1.0 || velocity == 0.0) {
    return -1.0;
  }
  return cfl * dx / std::abs(velocity);
}

int advance(pyquokka::RealCellReadView1D const& old_state,
            pyquokka::RealCellWriteView1D const& next_state,
            pyquokka::RealFaceFluxView1D const& face_flux, amrex::Real dx,
            amrex::Real dt, amrex::Real velocity) {
  auto const& valid_box = next_state.region();
  auto const expected_flux_box = amrex::surroundingNodes(valid_box, 0);
  if (!old_state.ok() || !next_state.ok() || !face_flux.ok() ||
      !old_state.region().contains(amrex::grow(valid_box, 1)) ||
      face_flux.region() != expected_flux_box || dx <= 0.0 || dt < 0.0) {
    return 1;
  }

  auto const old = old_state.array();
  auto const next = next_state.array();
  auto const flux = face_flux.array();
  amrex::ParallelFor(
      expected_flux_box,
      [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        int const source = velocity >= 0.0 ? i - 1 : i;
        flux(i, j, k) = velocity * old(source, j, k);
      });

  amrex::Real const scale = dt / dx;
  amrex::ParallelFor(valid_box,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       next(i, j, k) =
                           old(i, j, k) -
                           scale * (flux(i + 1, j, k) - flux(i, j, k));
                     });
  amrex::Gpu::streamSynchronize();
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
