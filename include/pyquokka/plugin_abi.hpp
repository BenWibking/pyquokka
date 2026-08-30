#pragma once

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_iMultiFab.H>

#include <pyquokka/resolved_view.hpp>

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define PYQUOKKA_EXPORT __declspec(dllexport)
#else
#define PYQUOKKA_EXPORT __attribute__((visibility("default")))
#endif

#define PYQUOKKA_STRINGIFY_DETAIL(VALUE) #VALUE
#define PYQUOKKA_STRINGIFY(VALUE) PYQUOKKA_STRINGIFY_DETAIL(VALUE)

#if defined(__APPLE__)
#define PYQUOKKA_MANIFEST_SECTION __attribute__((used, section("__DATA,__pyq")))
#elif defined(__ELF__)
#define PYQUOKKA_MANIFEST_SECTION                                              \
  __attribute__((used, section(".note.pyquokka"), aligned(1)))
#else
#define PYQUOKKA_MANIFEST_SECTION __attribute__((used))
#endif

#define PYQUOKKA_EMBED_MANIFEST(JSON_LITERAL)                                  \
  namespace {                                                                  \
  PYQUOKKA_MANIFEST_SECTION const char pyquokka_manifest_blob[] =              \
      "PYQUOKKA_MANIFEST_V1_BEGIN\n" JSON_LITERAL                              \
      "\nPYQUOKKA_MANIFEST_V1_END";                                            \
  }

extern "C" {

// Version 1 defines typed contracts, integrator expansion, and hierarchy-wide
// diagnostics.
// Every pointer is borrowed for the duration of registration or expansion.
enum pyquokka_component_kind_v1 : std::uint32_t {
  PYQUOKKA_COMPONENT_OPERATOR_V1 = 1,
  PYQUOKKA_COMPONENT_INTEGRATOR_V1 = 2,
  PYQUOKKA_COMPONENT_DIAGNOSTIC_V1 = 3,
};
struct pyquokka_string_span_v1 {
  std::size_t size;
  const char *const *data;
};

struct pyquokka_int_span_v1 {
  std::size_t size;
  const int *data;
};

struct pyquokka_real_span_v1 {
  std::size_t size;
  const amrex::Real *data;
};

enum pyquokka_centering_v1 : std::uint32_t {
  PYQUOKKA_CENTERING_CELL_V1 = 1,
  PYQUOKKA_CENTERING_FACE_V1 = 2,
};

enum pyquokka_persistence_v1 : std::uint32_t {
  PYQUOKKA_PERSISTENCE_CHECKPOINTED_V1 = 1,
  PYQUOKKA_PERSISTENCE_TRANSIENT_V1 = 2,
};

struct pyquokka_semantic_descriptor_v1 {
  const char *id;
  const char *scalar_type;
  pyquokka_int_span_v1 shape;
  const char *dimensions;
  pyquokka_centering_v1 centering;
  const char *sampling;
  pyquokka_persistence_v1 persistence;
  const char *conservation_role;
};

struct pyquokka_field_schema_v1 {
  const char *semantic_id;
  pyquokka_centering_v1 centering;
  int components;
  const char *scalar_type;
  pyquokka_persistence_v1 persistence;
  const char *checkpoint_policy;
  const char *transfer_policy;
};

struct pyquokka_task_contract_v1 {
  const char *id;
  pyquokka_string_span_v1 reads;
  pyquokka_string_span_v1 creates;
  pyquokka_string_span_v1 contributes;
  int footprint_lower;
  int footprint_upper;
  const char *scope;
  int requires_synchronized_hierarchy;
};

enum pyquokka_parameter_kind_v1 : std::uint32_t {
  PYQUOKKA_PARAMETER_NULL_V1 = 0,
  PYQUOKKA_PARAMETER_INT_V1 = 1,
  PYQUOKKA_PARAMETER_REAL_V1 = 2,
  PYQUOKKA_PARAMETER_REAL_VECTOR_V1 = 3,
  PYQUOKKA_PARAMETER_SEMANTIC_V1 = 4,
};

struct pyquokka_parameter_v1 {
  const char *name;
  pyquokka_parameter_kind_v1 kind;
  std::int64_t default_int;
  amrex::Real default_real;
  pyquokka_real_span_v1 default_real_vector;
  const char *default_semantic;
  const char *mutable_at;
};

struct pyquokka_runtime_parameter_value_v1 {
  const char *name;
  pyquokka_parameter_kind_v1 kind;
  std::int64_t integer;
  amrex::Real real;
  pyquokka_real_span_v1 real_vector;
  const char *semantic;
};

struct pyquokka_runtime_parameters_v1 {
  std::size_t size;
  const pyquokka_runtime_parameter_value_v1 *data;
};

struct pyquokka_named_cell_read_view_v1 {
  const char *semantic_id;
  pyquokka::RealCellReadView view;
};

struct pyquokka_named_cell_write_view_v1 {
  const char *semantic_id;
  pyquokka::RealCellWriteView view;
};

struct pyquokka_named_face_flux_view_v1 {
  const char *semantic_id;
  pyquokka::RealFaceFluxView view;
};

struct pyquokka_cell_read_span_v1 {
  std::size_t size;
  const pyquokka_named_cell_read_view_v1 *data;
};

struct pyquokka_cell_write_span_v1 {
  std::size_t size;
  const pyquokka_named_cell_write_view_v1 *data;
};

struct pyquokka_face_flux_span_v1 {
  std::size_t size;
  const pyquokka_named_face_flux_view_v1 *data;
};

struct pyquokka_task_context_v1 {
  const char *task_id;
  int level;
  amrex::Real time;
  amrex::Real dt;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> lower_bound;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> upper_bound;
  amrex::GpuArray<int, AMREX_SPACEDIM> periodic;
};

using pyquokka_dt_constraint_fn_v1 = amrex::Real (*)(
    pyquokka_cell_read_span_v1 reads, pyquokka_task_context_v1 context,
    pyquokka_runtime_parameters_v1 parameters);
using pyquokka_advance_fn_v1 = int (*)(
    pyquokka_cell_read_span_v1 reads, pyquokka_cell_write_span_v1 creates,
    pyquokka_face_flux_span_v1 contributes, pyquokka_task_context_v1 context,
    pyquokka_runtime_parameters_v1 parameters);

struct pyquokka_operator_api_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_dt_constraint_fn_v1 dt_constraint;
  pyquokka_advance_fn_v1 advance;
};

// The diagnostic API hands a synchronized composite hierarchy to the
// plugin once. The plugin owns its AMReX device reduction and any required
// rank reduction. All pointers are borrowed for the duration of evaluate.
struct pyquokka_named_multifab_read_v1 {
  const char *semantic_id;
  // A callback-scoped alias containing only the resolved field components.
  const amrex::MultiFab *values;
  int component_offset;
  int components;
};

struct pyquokka_multifab_read_span_v1 {
  std::size_t size;
  const pyquokka_named_multifab_read_v1 *data;
};

struct pyquokka_diagnostic_level_v1 {
  int level;
  pyquokka_multifab_read_span_v1 reads;
  const amrex::iMultiFab *included;
  const amrex::Geometry *geometry;
  amrex::Real cell_volume;
};

struct pyquokka_diagnostic_level_span_v1 {
  std::size_t size;
  const pyquokka_diagnostic_level_v1 *data;
};

struct pyquokka_diagnostic_hierarchy_v1 {
  pyquokka_diagnostic_level_span_v1 levels;
  int refinement_ratio;
};

using pyquokka_diagnostic_initialize_state_fn_v1 =
    int (*)(pyquokka_runtime_parameters_v1 parameters, void *state,
            std::size_t state_size);
using pyquokka_diagnostic_evaluate_fn_v1 = int (*)(
    const pyquokka_diagnostic_hierarchy_v1 *hierarchy,
    pyquokka_runtime_parameters_v1 parameters, void *state,
    std::size_t state_size, amrex::Real *results, std::size_t result_count);

struct pyquokka_diagnostic_api_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_string_span_v1 result_names;
  std::size_t state_size;
  pyquokka_diagnostic_initialize_state_fn_v1 initialize_state;
  pyquokka_diagnostic_evaluate_fn_v1 evaluate;
};

struct pyquokka_exposed_field_v1 {
  const char *name;
  const char *semantic_id;
};

struct pyquokka_component_contract_v1 {
  std::size_t struct_size;
  std::uint32_t api_version;
  const pyquokka_semantic_descriptor_v1 *semantics;
  std::size_t semantic_count;
  const pyquokka_field_schema_v1 *fields;
  std::size_t field_count;
  pyquokka_string_span_v1 owns;
  pyquokka_string_span_v1 provides;
  pyquokka_string_span_v1 requirements;
  pyquokka_string_span_v1 create_authority;
  pyquokka_string_span_v1 contribute_authority;
  const pyquokka_task_contract_v1 *tasks;
  std::size_t task_count;
  const pyquokka_parameter_v1 *parameters;
  std::size_t parameter_count;
  const pyquokka_exposed_field_v1 *exposed_fields;
  std::size_t exposed_field_count;
};

struct pyquokka_component_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_component_kind_v1 kind;
  const char *component_id;
  const pyquokka_component_contract_v1 *contract;
  const void *component_api;
};

using pyquokka_register_component_fn_v1 =
    int (*)(void *context, const pyquokka_component_v1 *component);

struct pyquokka_plugin_registry_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  void *context;
  pyquokka_register_component_fn_v1 register_component;
};

enum pyquokka_graph_node_kind_v1 : std::uint32_t {
  PYQUOKKA_NODE_BEGIN_COARSE_STEP_V1 = 1,
  PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V1 = 2,
  PYQUOKKA_NODE_FILL_GHOSTS_V1 = 3,
  PYQUOKKA_NODE_ADVANCE_V1 = 4,
  PYQUOKKA_NODE_FILL_PATCH_V1 = 5,
  PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V1 = 6,
  PYQUOKKA_NODE_REFLUX_V1 = 7,
  PYQUOKKA_NODE_AVERAGE_DOWN_V1 = 8,
  PYQUOKKA_NODE_DIAGNOSTICS_V1 = 9,
  PYQUOKKA_NODE_STEERING_SAFE_POINT_V1 = 10,
  PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V1 = 11,
  PYQUOKKA_NODE_COMMIT_COARSE_STEP_V1 = 12,
  PYQUOKKA_NODE_MAYBE_REGRID_V1 = 13,
};

enum pyquokka_time_point_v1 : std::uint32_t {
  PYQUOKKA_TIME_NONE_V1 = 0,
  PYQUOKKA_TIME_T_V1 = 1,
  PYQUOKKA_TIME_HALF_V1 = 2,
  PYQUOKKA_TIME_FULL_V1 = 3,
};

struct pyquokka_graph_node_v1 {
  pyquokka_graph_node_kind_v1 kind;
  int level;
  pyquokka_time_point_v1 time;
  int dt_divisor;
  int coarse_temporal_interpolation;
};

using pyquokka_append_graph_node_fn_v1 =
    int (*)(void *context, const pyquokka_graph_node_v1 *node);

struct pyquokka_graph_builder_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  void *context;
  pyquokka_append_graph_node_fn_v1 append;
};

using pyquokka_expand_integrator_fn_v1 =
    int (*)(int max_level, int refinement_ratio, int subcycling,
            pyquokka_graph_builder_v1 *builder);

struct pyquokka_integrator_api_v1 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_expand_integrator_fn_v1 expand;
};

using pyquokka_register_plugin_fn_v1 =
    int (*)(pyquokka_plugin_registry_v1 *registry);

} // extern "C"
