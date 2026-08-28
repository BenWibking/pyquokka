#include <AMReX_FArrayBox.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cmath>
#include <cstring>
#include <numbers>

static_assert(AMREX_SPACEDIM == 2,
              "the vortex-Godunov plugin is intentionally 2D-only");

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":2,\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
    "\",\"manifest_schema\":1,"
    "\"plugin_id\":\"org.pyquokka.advection.vortex\","
    "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":\"26.08\","
    "\"real_precision\":\"double\",\"sdk_build_id\":\""
    PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

using amrex::Array4;
using amrex::Real;

pyquokka_runtime_parameter_value_v3 const *
parameter(pyquokka_runtime_parameters_v3 parameters, char const *name) {
  for (std::size_t index = 0; index < parameters.size; ++index) {
    if (parameters.data[index].name != nullptr &&
        std::strcmp(parameters.data[index].name, name) == 0) {
      return &parameters.data[index];
    }
  }
  return nullptr;
}

bool cfl_parameter(pyquokka_runtime_parameters_v3 parameters, Real &cfl) {
  auto const *value = parameter(parameters, "cfl");
  if (value == nullptr || value->kind != PYQUOKKA_PARAMETER_REAL_V3) {
    return false;
  }
  cfl = value->real;
  return cfl > 0.0 && cfl <= 1.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real psi(int i, int j, pyquokka_task_context_v3 const &context) noexcept {
  constexpr Real pi = std::numbers::pi_v<Real>;
  Real const x = context.lower_bound[0] + (static_cast<Real>(i) + 0.5) *
                                                context.dx[0];
  Real const y = context.lower_bound[1] + (static_cast<Real>(j) + 0.5) *
                                                context.dx[1];
  Real const sx = std::sin(pi * x);
  Real const sy = std::sin(pi * y);
  return sx * sx * sy * sy * std::cos(pi * context.time / 2.0) / pi;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real velocity_x(int i, int j, pyquokka_task_context_v3 const &context) noexcept {
  return -((psi(i, j + 1, context) + psi(i - 1, j + 1, context)) -
           (psi(i, j - 1, context) + psi(i - 1, j - 1, context))) *
         (0.25 / context.dx[1]);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real velocity_y(int i, int j, pyquokka_task_context_v3 const &context) noexcept {
  return ((psi(i + 1, j, context) + psi(i + 1, j - 1, context)) -
          (psi(i - 1, j, context) + psi(i - 1, j - 1, context))) *
         (0.25 / context.dx[0]);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real limited_slope(Real left, Real center, Real right) noexcept {
  Real const dlft = center - left;
  Real const drgt = right - center;
  Real const dcen = 0.5 * (dlft + drgt);
  Real const dslop = 2.0 * amrex::min(std::abs(dlft), std::abs(drgt));
  Real const dlim = dlft * drgt >= 0.0 ? dslop : 0.0;
  return std::copysign(amrex::min(dlim, std::abs(dcen)), dcen);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void slope_x2(int i, int j, int k, Array4<Real> const &slope,
              Array4<Real const> const &state) noexcept {
  slope(i, j, k) =
      limited_slope(state(i - 1, j, k), state(i, j, k), state(i + 1, j, k));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void slope_y2(int i, int j, int k, Array4<Real> const &slope,
              Array4<Real const> const &state) noexcept {
  slope(i, j, k) =
      limited_slope(state(i, j - 1, k), state(i, j, k), state(i, j + 1, k));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real fourth_slope(Real left, Real center, Real right, Real slope_left,
                  Real slope_right) noexcept {
  Real const dlft = center - left;
  Real const drgt = right - center;
  Real const dcen = 0.5 * (dlft + drgt);
  Real const dslop = 2.0 * amrex::min(std::abs(dlft), std::abs(drgt));
  Real const dlim = dlft * drgt >= 0.0 ? dslop : 0.0;
  Real const candidate = (4.0 / 3.0) * dcen -
                         (1.0 / 6.0) * (slope_right + slope_left);
  return std::copysign(amrex::min(dlim, std::abs(candidate)), dcen);
}

amrex::Real dt_constraint(pyquokka_cell_read_span_v3,
                          pyquokka_task_context_v3 context,
                          pyquokka_runtime_parameters_v3 parameters) {
  Real cfl = 0.0;
  if (!cfl_parameter(parameters, cfl) || context.dx[0] <= 0.0 ||
      context.dx[1] <= 0.0) {
    return -1.0;
  }
  // The discrete curl has component speeds bounded by one on [0,1]^2.
  return cfl * amrex::min(context.dx[0], context.dx[1]);
}

int advance(pyquokka_cell_read_span_v3 reads,
            pyquokka_cell_write_span_v3 creates,
            pyquokka_face_flux_span_v3 contributes,
            pyquokka_task_context_v3 context,
            pyquokka_runtime_parameters_v3 parameters) {
  Real cfl = 0.0;
  if (reads.size != 1 || creates.size != 1 || contributes.size != 2 ||
      !cfl_parameter(parameters, cfl) || context.dt < 0.0 ||
      context.dx[0] <= 0.0 || context.dx[1] <= 0.0) {
    return 1;
  }
  auto const &old_view = reads.data[0].view;
  auto const &new_view = creates.data[0].view;
  auto const valid = new_view.region();
  if (!old_view.ok() || !new_view.ok() ||
      !old_view.region().contains(amrex::grow(valid, 3))) {
    return 1;
  }

  amrex::GpuArray<Array4<Real>, 2> flux{};
  for (std::size_t index = 0; index < contributes.size; ++index) {
    auto const &view = contributes.data[index].view;
    int const direction = view.direction();
    if (!view.ok() || direction < 0 || direction >= 2 ||
        view.region() != amrex::surroundingNodes(valid, direction)) {
      return 1;
    }
    flux[direction] = view.array();
  }

  auto const old_state = old_view.array();
  auto const new_state = new_view.array();
  amrex::FArrayBox scratch(amrex::grow(valid, 2), 4);
  auto const scratch_lifetime = scratch.elixir();
  auto const slope2 = scratch.array(0);
  auto const slope4 = scratch.array(1);
  auto const state_x = scratch.array(2);
  auto const state_y = scratch.array(3);
  Array4<Real const> const slope2_read = slope2;
  Array4<Real const> const slope4_read = slope4;
  Array4<Real const> const state_x_read = state_x;
  Array4<Real const> const state_y_read = state_y;
  auto const grown = amrex::grow(valid, 1);
  Real const dtdx = context.dt / context.dx[0];
  Real const dtdy = context.dt / context.dx[1];

  amrex::ParallelFor(amrex::grow(grown, 0, 1),
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       slope_x2(i, j, k, slope2, old_state);
                     });
  amrex::ParallelFor(grown,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       slope4(i, j, k) = fourth_slope(
                           old_state(i - 1, j, k), old_state(i, j, k),
                           old_state(i + 1, j, k), slope2_read(i - 1, j, k),
                           slope2_read(i + 1, j, k));
                     });
  auto x_predict = grown;
  x_predict.grow(0, -1).surroundingNodes(0);
  amrex::ParallelFor(x_predict,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       Real const speed = velocity_x(i, j, context);
                       state_x(i, j, k) =
                           speed < 0.0
                               ? old_state(i, j, k) -
                                     slope4_read(i, j, k) *
                                         (0.5 + 0.5 * dtdx * speed)
                               : old_state(i - 1, j, k) +
                                     slope4_read(i - 1, j, k) *
                                         (0.5 - 0.5 * dtdx * speed);
                     });

  amrex::ParallelFor(amrex::grow(grown, 1, 1),
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       slope_y2(i, j, k, slope2, old_state);
                     });
  amrex::ParallelFor(grown,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       slope4(i, j, k) = fourth_slope(
                           old_state(i, j - 1, k), old_state(i, j, k),
                           old_state(i, j + 1, k), slope2_read(i, j - 1, k),
                           slope2_read(i, j + 1, k));
                     });
  auto y_predict = grown;
  y_predict.grow(1, -1).surroundingNodes(1);
  amrex::ParallelFor(y_predict,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       Real const speed = velocity_y(i, j, context);
                       state_y(i, j, k) =
                           speed < 0.0
                               ? old_state(i, j, k) -
                                     slope4_read(i, j, k) *
                                         (0.5 + 0.5 * dtdy * speed)
                               : old_state(i, j - 1, k) +
                                     slope4_read(i, j - 1, k) *
                                         (0.5 - 0.5 * dtdy * speed);
                     });

  amrex::ParallelFor(
      amrex::surroundingNodes(valid, 0),
      [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real const vx = velocity_x(i, j, context);
        int const source_i = vx < 0.0 ? i : i - 1;
        Real const vy_hi = velocity_y(source_i, j + 1, context);
        Real const vy_lo = velocity_y(source_i, j, context);
        flux[0](i, j, k) =
            (state_x_read(i, j, k) -
             0.25 * dtdy * (vy_hi + vy_lo) *
                 (state_y_read(source_i, j + 1, k) -
                  state_y_read(source_i, j, k))) *
            vx;
      });
  amrex::ParallelFor(
      amrex::surroundingNodes(valid, 1),
      [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real const vy = velocity_y(i, j, context);
        int const source_j = vy < 0.0 ? j : j - 1;
        Real const vx_hi = velocity_x(i + 1, source_j, context);
        Real const vx_lo = velocity_x(i, source_j, context);
        flux[1](i, j, k) =
            (state_y_read(i, j, k) -
             0.25 * dtdx * (vx_hi + vx_lo) *
                 (state_x_read(i + 1, source_j, k) -
                  state_x_read(i, source_j, k))) *
            vy;
      });
  amrex::ParallelFor(valid,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       new_state(i, j, k) =
                           old_state(i, j, k) -
                           dtdx * (flux[0](i + 1, j, k) -
                                  flux[0](i, j, k)) -
                           dtdy * (flux[1](i, j + 1, k) -
                                  flux[1](i, j, k));
                     });
  amrex::Gpu::streamSynchronize();
  return 0;
}

const pyquokka_operator_api_v3 api = {sizeof(pyquokka_operator_api_v3), 3,
                                      dt_constraint, advance};

constexpr char const *scalar =
    "org.pyquokka.example.vortex.scalar.cell_average@1";
constexpr char const *flux =
    "org.pyquokka.example.vortex.scalar.face_flux@1";
constexpr pyquokka_semantic_descriptor_v3 semantics[] = {
    {scalar, "float64", {0, nullptr}, "dimensionless",
     PYQUOKKA_CENTERING_CELL_V3, "cell_average",
     PYQUOKKA_PERSISTENCE_CHECKPOINTED_V3, "conserved"},
    {flux, "float64", {0, nullptr}, "scalar_per_time",
     PYQUOKKA_CENTERING_FACE_V3, "face_average",
     PYQUOKKA_PERSISTENCE_TRANSIENT_V3, "flux"}};
constexpr pyquokka_field_schema_v3 fields[] = {
    {scalar, PYQUOKKA_CENTERING_CELL_V3, 1, "float64",
     PYQUOKKA_PERSISTENCE_CHECKPOINTED_V3, "always",
     "conservative_cell_average"}};
constexpr char const *owns[] = {scalar};
constexpr char const *provides[] = {
    "field:org.pyquokka.example.vortex.scalar.cell_average@1",
    "effect:explicit_advance:org.pyquokka.example.vortex.scalar.cell_average@1",
    "dt_constraint:org.pyquokka.example.vortex.scalar.cell_average@1",
    "flux:org.pyquokka.example.vortex.scalar.cell_average@1"};
constexpr char const *create_authority[] = {
    "next:org.pyquokka.example.vortex.scalar.cell_average@1"};
constexpr char const *contribute_authority[] = {
    "flux:org.pyquokka.example.vortex.scalar.cell_average@1"};
constexpr char const *task_reads[] = {scalar};
constexpr pyquokka_task_contract_v3 tasks[] = {
    {"AdvanceVortexScalar", {1, task_reads}, {1, create_authority},
     {1, contribute_authority}, -3, 3, "level", 0}};
constexpr pyquokka_parameter_v3 parameters[] = {
    {"cfl", PYQUOKKA_PARAMETER_REAL_V3, 0, 0.7, {0, nullptr}, nullptr,
     "AFTER_COARSE_STEP"}};
constexpr pyquokka_exposed_field_v3 exposed_fields[] = {{"scalar", scalar}};
constexpr pyquokka_component_contract_v3 contract = {
    sizeof(pyquokka_component_contract_v3), 3, semantics, 2, fields, 1,
    {1, owns}, {4, provides}, {0, nullptr}, {1, create_authority},
    {1, contribute_authority}, tasks, 1, parameters, 1, exposed_fields, 1};

} // namespace

extern "C" PYQUOKKA_EXPORT int
pyquokka_register_plugin_v3(pyquokka_plugin_registry_v3 *registry) {
  if (registry == nullptr || registry->api_version != 3 ||
      registry->struct_size < sizeof(pyquokka_plugin_registry_v3) ||
      registry->register_component == nullptr) {
    return 1;
  }
  if (std::strcmp(pyquokka_runtime_sdk_build_id_v1(),
                  PYQUOKKA_SDK_BUILD_ID) != 0) {
    return 2;
  }
  pyquokka_component_v3 const component = {
      sizeof(pyquokka_component_v3), 3, PYQUOKKA_COMPONENT_OPERATOR_V3,
      "org.pyquokka.advection:vortex_godunov", &contract, &api};
  return registry->register_component(registry->context, &component);
}
