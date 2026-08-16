#pragma once

#include <AMReX_REAL.H>

#include <pyquokka/resolved_view.hpp>

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define PYQUOKKA_EXPORT __declspec(dllexport)
#else
#define PYQUOKKA_EXPORT __attribute__((visibility("default")))
#endif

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

// Version 2 makes contracts and integrator expansion native typed records.
// Every pointer is borrowed for the duration of registration or expansion.
enum pyquokka_component_kind_v2 : std::uint32_t {
  PYQUOKKA_COMPONENT_OPERATOR_V2 = 1,
  PYQUOKKA_COMPONENT_INTEGRATOR_V2 = 2,
  PYQUOKKA_COMPONENT_DIAGNOSTIC_V2 = 3,
};
struct pyquokka_string_span_v2 {
  std::size_t size;
  const char *const *data;
};

struct pyquokka_int_span_v2 {
  std::size_t size;
  const int *data;
};

struct pyquokka_real_span_v2 {
  std::size_t size;
  const amrex::Real *data;
};

enum pyquokka_centering_v2 : std::uint32_t {
  PYQUOKKA_CENTERING_CELL_V2 = 1,
  PYQUOKKA_CENTERING_FACE_V2 = 2,
};

enum pyquokka_persistence_v2 : std::uint32_t {
  PYQUOKKA_PERSISTENCE_CHECKPOINTED_V2 = 1,
  PYQUOKKA_PERSISTENCE_TRANSIENT_V2 = 2,
};

struct pyquokka_semantic_descriptor_v2 {
  const char *id;
  const char *scalar_type;
  pyquokka_int_span_v2 shape;
  const char *dimensions;
  pyquokka_centering_v2 centering;
  const char *sampling;
  pyquokka_persistence_v2 persistence;
  const char *conservation_role;
};

struct pyquokka_field_schema_v2 {
  const char *semantic_id;
  pyquokka_centering_v2 centering;
  int components;
  const char *scalar_type;
  pyquokka_persistence_v2 persistence;
  const char *checkpoint_policy;
  const char *transfer_policy;
};

struct pyquokka_task_contract_v2 {
  const char *id;
  pyquokka_string_span_v2 reads;
  pyquokka_string_span_v2 creates;
  pyquokka_string_span_v2 contributes;
  int footprint_lower;
  int footprint_upper;
  const char *scope;
  int requires_synchronized_hierarchy;
};

enum pyquokka_parameter_kind_v2 : std::uint32_t {
  PYQUOKKA_PARAMETER_NULL_V2 = 0,
  PYQUOKKA_PARAMETER_INT_V2 = 1,
  PYQUOKKA_PARAMETER_REAL_V2 = 2,
  PYQUOKKA_PARAMETER_REAL_VECTOR_V2 = 3,
  PYQUOKKA_PARAMETER_SEMANTIC_V2 = 4,
};

struct pyquokka_parameter_v2 {
  const char *name;
  pyquokka_parameter_kind_v2 kind;
  std::int64_t default_int;
  amrex::Real default_real;
  pyquokka_real_span_v2 default_real_vector;
  const char *default_semantic;
  const char *mutable_at;
};

struct pyquokka_runtime_parameter_value_v2 {
  const char *name;
  pyquokka_parameter_kind_v2 kind;
  std::int64_t integer;
  amrex::Real real;
  pyquokka_real_span_v2 real_vector;
  const char *semantic;
};

struct pyquokka_runtime_parameters_v2 {
  std::size_t size;
  const pyquokka_runtime_parameter_value_v2 *data;
};

struct pyquokka_named_cell_read_view_1d_v2 {
  const char *semantic_id;
  pyquokka::RealCellReadView1D view;
};

struct pyquokka_named_cell_write_view_1d_v2 {
  const char *semantic_id;
  pyquokka::RealCellWriteView1D view;
};

struct pyquokka_named_face_flux_view_1d_v2 {
  const char *semantic_id;
  pyquokka::RealFaceFluxView1D view;
};

struct pyquokka_cell_read_span_1d_v2 {
  std::size_t size;
  const pyquokka_named_cell_read_view_1d_v2 *data;
};

struct pyquokka_cell_write_span_1d_v2 {
  std::size_t size;
  const pyquokka_named_cell_write_view_1d_v2 *data;
};

struct pyquokka_face_flux_span_1d_v2 {
  std::size_t size;
  const pyquokka_named_face_flux_view_1d_v2 *data;
};

struct pyquokka_task_context_1d_v2 {
  const char *task_id;
  int level;
  amrex::Real time;
  amrex::Real dt;
  amrex::Real dx;
  amrex::Real lower_bound;
  amrex::Real upper_bound;
  int periodic;
};

using pyquokka_dt_constraint_fn_v2 = amrex::Real (*)(
    pyquokka_cell_read_span_1d_v2 reads, pyquokka_task_context_1d_v2 context,
    pyquokka_runtime_parameters_v2 parameters);
using pyquokka_advance_1d_fn_v2 = int (*)(
    pyquokka_cell_read_span_1d_v2 reads, pyquokka_cell_write_span_1d_v2 creates,
    pyquokka_face_flux_span_1d_v2 contributes,
    pyquokka_task_context_1d_v2 context,
    pyquokka_runtime_parameters_v2 parameters);

struct pyquokka_operator_api_v2 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_dt_constraint_fn_v2 dt_constraint;
  pyquokka_advance_1d_fn_v2 advance;
};

using pyquokka_diagnostic_initialize_accumulator_fn_v2 =
    int (*)(pyquokka_runtime_parameters_v2 parameters, amrex::Real *accumulator,
            std::size_t accumulator_size);
using pyquokka_diagnostic_accumulate_1d_fn_v2 =
    int (*)(pyquokka_cell_read_span_1d_v2 reads,
            pyquokka::CellMaskReadView1D const &included,
            amrex::Real cell_volume, pyquokka_runtime_parameters_v2 parameters,
            amrex::Real *accumulator, std::size_t accumulator_size);
using pyquokka_diagnostic_combine_fn_v2 = int (*)(amrex::Real *accumulator,
                                                  amrex::Real const *other,
                                                  std::size_t accumulator_size);
using pyquokka_diagnostic_initialize_state_fn_v2 =
    int (*)(pyquokka_runtime_parameters_v2 parameters, void *state,
            std::size_t state_size);
using pyquokka_diagnostic_finalize_fn_v2 = int (*)(
    amrex::Real const *accumulator, std::size_t accumulator_size,
    pyquokka_runtime_parameters_v2 parameters, void *state,
    std::size_t state_size, amrex::Real *results, std::size_t result_count);

struct pyquokka_diagnostic_api_v2 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_string_span_v2 result_names;
  std::size_t accumulator_size;
  std::size_t state_size;
  pyquokka_diagnostic_initialize_accumulator_fn_v2 initialize_accumulator;
  pyquokka_diagnostic_accumulate_1d_fn_v2 accumulate;
  pyquokka_diagnostic_combine_fn_v2 combine;
  pyquokka_diagnostic_initialize_state_fn_v2 initialize_state;
  pyquokka_diagnostic_finalize_fn_v2 finalize;
};

struct pyquokka_exposed_field_v2 {
  const char *name;
  const char *semantic_id;
};

struct pyquokka_component_contract_v2 {
  std::size_t struct_size;
  std::uint32_t api_version;
  const pyquokka_semantic_descriptor_v2 *semantics;
  std::size_t semantic_count;
  const pyquokka_field_schema_v2 *fields;
  std::size_t field_count;
  pyquokka_string_span_v2 owns;
  pyquokka_string_span_v2 provides;
  pyquokka_string_span_v2 requirements;
  pyquokka_string_span_v2 create_authority;
  pyquokka_string_span_v2 contribute_authority;
  const pyquokka_task_contract_v2 *tasks;
  std::size_t task_count;
  const pyquokka_parameter_v2 *parameters;
  std::size_t parameter_count;
  const pyquokka_exposed_field_v2 *exposed_fields;
  std::size_t exposed_field_count;
};

struct pyquokka_component_v2 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_component_kind_v2 kind;
  const char *component_id;
  const pyquokka_component_contract_v2 *contract;
  const void *component_api;
};

using pyquokka_register_component_fn_v2 =
    int (*)(void *context, const pyquokka_component_v2 *component);

struct pyquokka_plugin_registry_v2 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  void *context;
  pyquokka_register_component_fn_v2 register_component;
};

enum pyquokka_graph_node_kind_v2 : std::uint32_t {
  PYQUOKKA_NODE_BEGIN_COARSE_STEP_V2 = 1,
  PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V2 = 2,
  PYQUOKKA_NODE_FILL_GHOSTS_V2 = 3,
  PYQUOKKA_NODE_ADVANCE_V2 = 4,
  PYQUOKKA_NODE_FILL_PATCH_V2 = 5,
  PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V2 = 6,
  PYQUOKKA_NODE_REFLUX_V2 = 7,
  PYQUOKKA_NODE_AVERAGE_DOWN_V2 = 8,
  PYQUOKKA_NODE_DIAGNOSTICS_V2 = 9,
  PYQUOKKA_NODE_STEERING_SAFE_POINT_V2 = 10,
  PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V2 = 11,
  PYQUOKKA_NODE_COMMIT_COARSE_STEP_V2 = 12,
};

enum pyquokka_time_point_v2 : std::uint32_t {
  PYQUOKKA_TIME_NONE_V2 = 0,
  PYQUOKKA_TIME_T_V2 = 1,
  PYQUOKKA_TIME_HALF_V2 = 2,
  PYQUOKKA_TIME_FULL_V2 = 3,
};

struct pyquokka_graph_node_v2 {
  pyquokka_graph_node_kind_v2 kind;
  int level;
  pyquokka_time_point_v2 time;
  int dt_divisor;
  int coarse_temporal_interpolation;
};

using pyquokka_append_graph_node_fn_v2 =
    int (*)(void *context, const pyquokka_graph_node_v2 *node);

struct pyquokka_graph_builder_v2 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  void *context;
  pyquokka_append_graph_node_fn_v2 append;
};

using pyquokka_expand_integrator_fn_v2 =
    int (*)(int max_level, int refinement_ratio, int subcycling,
            pyquokka_graph_builder_v2 *builder);

struct pyquokka_integrator_api_v2 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_expand_integrator_fn_v2 expand;
};

using pyquokka_register_plugin_fn_v2 =
    int (*)(pyquokka_plugin_registry_v2 *registry);

} // extern "C"
