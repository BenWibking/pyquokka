#pragma once

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#  define PYQUOKKA_EXPORT __declspec(dllexport)
#else
#  define PYQUOKKA_EXPORT __attribute__((visibility("default")))
#endif

#if defined(__APPLE__)
#  define PYQUOKKA_MANIFEST_SECTION __attribute__((used, section("__DATA,__pyq")))
#elif defined(__ELF__)
#  define PYQUOKKA_MANIFEST_SECTION __attribute__((used, section(".note.pyquokka"), aligned(1)))
#else
#  define PYQUOKKA_MANIFEST_SECTION __attribute__((used))
#endif

#define PYQUOKKA_EMBED_MANIFEST(JSON_LITERAL)                                  \
  namespace {                                                                  \
  PYQUOKKA_MANIFEST_SECTION const char pyquokka_manifest_blob[] =              \
      "PYQUOKKA_MANIFEST_V1_BEGIN\n" JSON_LITERAL                             \
      "\nPYQUOKKA_MANIFEST_V1_END";                                           \
  }

extern "C" {

enum pyquokka_component_kind_v1 : std::uint32_t {
  PYQUOKKA_COMPONENT_OPERATOR_V1 = 1,
  PYQUOKKA_COMPONENT_INTEGRATOR_V1 = 2,
  PYQUOKKA_COMPONENT_DIAGNOSTIC_V1 = 3,
};

struct pyquokka_component_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_component_kind_v1 kind;
  const char* component_id;
  const char* contract_json;
  const void* component_api;
};

using pyquokka_register_component_fn_v1 =
    int (*)(void* context, const pyquokka_component_v1* component);

struct pyquokka_plugin_registry_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  void* context;
  pyquokka_register_component_fn_v1 register_component;
};

using pyquokka_dt_constraint_fn_v1 =
    double (*)(double dx, double velocity, double cfl);
using pyquokka_advance_1d_fn_v1 = int (*)(
    const double* old_with_ghosts, double* next_valid, double* face_flux,
    std::size_t valid_cells, std::size_t ghost_cells, double dx, double dt,
    double velocity);

struct pyquokka_advection_api_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_dt_constraint_fn_v1 dt_constraint;
  pyquokka_advance_1d_fn_v1 advance;
};

using pyquokka_expand_integrator_fn_v1 = const char* (*)(
    int max_level, int refinement_ratio, int subcycling);

struct pyquokka_integrator_api_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_expand_integrator_fn_v1 expand;
};

using pyquokka_composite_mass_fn_v1 = double (*)(
    const double* values, const std::uint8_t* included, std::size_t cells,
    double cell_volume);

struct pyquokka_diagnostic_api_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_composite_mass_fn_v1 composite_mass;
};

using pyquokka_register_plugin_fn_v1 =
    int (*)(pyquokka_plugin_registry_v1* registry);

} // extern "C"

