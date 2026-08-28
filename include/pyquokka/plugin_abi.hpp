#pragma once

#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>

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

// Version 3 makes contracts and integrator expansion native typed records.
// Every pointer is borrowed for the duration of registration or expansion.
enum pyquokka_component_kind_v3 : std::uint32_t {
  PYQUOKKA_COMPONENT_OPERATOR_V3 = 1,
  PYQUOKKA_COMPONENT_INTEGRATOR_V3 = 2,
  PYQUOKKA_COMPONENT_DIAGNOSTIC_V3 = 3,
};
struct pyquokka_string_span_v3 {
  std::size_t size;
  const char *const *data;
};

struct pyquokka_int_span_v3 {
  std::size_t size;
  const int *data;
};

struct pyquokka_real_span_v3 {
  std::size_t size;
  const amrex::Real *data;
};

enum pyquokka_centering_v3 : std::uint32_t {
  PYQUOKKA_CENTERING_CELL_V3 = 1,
  PYQUOKKA_CENTERING_FACE_V3 = 2,
};

enum pyquokka_persistence_v3 : std::uint32_t {
  PYQUOKKA_PERSISTENCE_CHECKPOINTED_V3 = 1,
  PYQUOKKA_PERSISTENCE_TRANSIENT_V3 = 2,
};

struct pyquokka_semantic_descriptor_v3 {
  const char *id;
  const char *scalar_type;
  pyquokka_int_span_v3 shape;
  const char *dimensions;
  pyquokka_centering_v3 centering;
  const char *sampling;
  pyquokka_persistence_v3 persistence;
  const char *conservation_role;
};

struct pyquokka_field_schema_v3 {
  const char *semantic_id;
  pyquokka_centering_v3 centering;
  int components;
  const char *scalar_type;
  pyquokka_persistence_v3 persistence;
  const char *checkpoint_policy;
  const char *transfer_policy;
};

struct pyquokka_task_contract_v3 {
  const char *id;
  pyquokka_string_span_v3 reads;
  pyquokka_string_span_v3 creates;
  pyquokka_string_span_v3 contributes;
  int footprint_lower;
  int footprint_upper;
  const char *scope;
  int requires_synchronized_hierarchy;
};

enum pyquokka_parameter_kind_v3 : std::uint32_t {
  PYQUOKKA_PARAMETER_NULL_V3 = 0,
  PYQUOKKA_PARAMETER_INT_V3 = 1,
  PYQUOKKA_PARAMETER_REAL_V3 = 2,
  PYQUOKKA_PARAMETER_REAL_VECTOR_V3 = 3,
  PYQUOKKA_PARAMETER_SEMANTIC_V3 = 4,
};

struct pyquokka_parameter_v3 {
  const char *name;
  pyquokka_parameter_kind_v3 kind;
  std::int64_t default_int;
  amrex::Real default_real;
  pyquokka_real_span_v3 default_real_vector;
  const char *default_semantic;
  const char *mutable_at;
};

struct pyquokka_runtime_parameter_value_v3 {
  const char *name;
  pyquokka_parameter_kind_v3 kind;
  std::int64_t integer;
  amrex::Real real;
  pyquokka_real_span_v3 real_vector;
  const char *semantic;
};

struct pyquokka_runtime_parameters_v3 {
  std::size_t size;
  const pyquokka_runtime_parameter_value_v3 *data;
};

struct pyquokka_named_cell_read_view_v3 {
  const char *semantic_id;
  pyquokka::RealCellReadView view;
};

struct pyquokka_named_cell_write_view_v3 {
  const char *semantic_id;
  pyquokka::RealCellWriteView view;
};

struct pyquokka_named_face_flux_view_v3 {
  const char *semantic_id;
  pyquokka::RealFaceFluxView view;
};

struct pyquokka_cell_read_span_v3 {
  std::size_t size;
  const pyquokka_named_cell_read_view_v3 *data;
};

struct pyquokka_cell_write_span_v3 {
  std::size_t size;
  const pyquokka_named_cell_write_view_v3 *data;
};

struct pyquokka_face_flux_span_v3 {
  std::size_t size;
  const pyquokka_named_face_flux_view_v3 *data;
};

struct pyquokka_task_context_v3 {
  const char *task_id;
  int level;
  amrex::Real time;
  amrex::Real dt;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> lower_bound;
  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> upper_bound;
  amrex::GpuArray<int, AMREX_SPACEDIM> periodic;
};

using pyquokka_dt_constraint_fn_v3 = amrex::Real (*)(
    pyquokka_cell_read_span_v3 reads, pyquokka_task_context_v3 context,
    pyquokka_runtime_parameters_v3 parameters);
using pyquokka_advance_fn_v3 = int (*)(
    pyquokka_cell_read_span_v3 reads, pyquokka_cell_write_span_v3 creates,
    pyquokka_face_flux_span_v3 contributes,
    pyquokka_task_context_v3 context,
    pyquokka_runtime_parameters_v3 parameters);

struct pyquokka_operator_api_v3 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_dt_constraint_fn_v3 dt_constraint;
  pyquokka_advance_fn_v3 advance;
};

using pyquokka_diagnostic_initialize_accumulator_fn_v3 =
    int (*)(pyquokka_runtime_parameters_v3 parameters, amrex::Real *accumulator,
            std::size_t accumulator_size);
using pyquokka_diagnostic_accumulate_fn_v3 =
    int (*)(pyquokka_cell_read_span_v3 reads,
            pyquokka::CellMaskReadView const &included,
            amrex::Real cell_volume, pyquokka_runtime_parameters_v3 parameters,
            amrex::Real *accumulator, std::size_t accumulator_size);
using pyquokka_diagnostic_combine_fn_v3 = int (*)(amrex::Real *accumulator,
                                                  amrex::Real const *other,
                                                  std::size_t accumulator_size);
using pyquokka_diagnostic_initialize_state_fn_v3 =
    int (*)(pyquokka_runtime_parameters_v3 parameters, void *state,
            std::size_t state_size);
using pyquokka_diagnostic_finalize_fn_v3 = int (*)(
    amrex::Real const *accumulator, std::size_t accumulator_size,
    pyquokka_runtime_parameters_v3 parameters, void *state,
    std::size_t state_size, amrex::Real *results, std::size_t result_count);

struct pyquokka_diagnostic_api_v3 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_string_span_v3 result_names;
  std::size_t accumulator_size;
  std::size_t state_size;
  pyquokka_diagnostic_initialize_accumulator_fn_v3 initialize_accumulator;
  pyquokka_diagnostic_accumulate_fn_v3 accumulate;
  pyquokka_diagnostic_combine_fn_v3 combine;
  pyquokka_diagnostic_initialize_state_fn_v3 initialize_state;
  pyquokka_diagnostic_finalize_fn_v3 finalize;
};

struct pyquokka_exposed_field_v3 {
  const char *name;
  const char *semantic_id;
};

struct pyquokka_component_contract_v3 {
  std::size_t struct_size;
  std::uint32_t api_version;
  const pyquokka_semantic_descriptor_v3 *semantics;
  std::size_t semantic_count;
  const pyquokka_field_schema_v3 *fields;
  std::size_t field_count;
  pyquokka_string_span_v3 owns;
  pyquokka_string_span_v3 provides;
  pyquokka_string_span_v3 requirements;
  pyquokka_string_span_v3 create_authority;
  pyquokka_string_span_v3 contribute_authority;
  const pyquokka_task_contract_v3 *tasks;
  std::size_t task_count;
  const pyquokka_parameter_v3 *parameters;
  std::size_t parameter_count;
  const pyquokka_exposed_field_v3 *exposed_fields;
  std::size_t exposed_field_count;
};

struct pyquokka_component_v3 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_component_kind_v3 kind;
  const char *component_id;
  const pyquokka_component_contract_v3 *contract;
  const void *component_api;
};

using pyquokka_register_component_fn_v3 =
    int (*)(void *context, const pyquokka_component_v3 *component);

struct pyquokka_plugin_registry_v3 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  void *context;
  pyquokka_register_component_fn_v3 register_component;
};

enum pyquokka_graph_node_kind_v3 : std::uint32_t {
  PYQUOKKA_NODE_BEGIN_COARSE_STEP_V3 = 1,
  PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V3 = 2,
  PYQUOKKA_NODE_FILL_GHOSTS_V3 = 3,
  PYQUOKKA_NODE_ADVANCE_V3 = 4,
  PYQUOKKA_NODE_FILL_PATCH_V3 = 5,
  PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V3 = 6,
  PYQUOKKA_NODE_REFLUX_V3 = 7,
  PYQUOKKA_NODE_AVERAGE_DOWN_V3 = 8,
  PYQUOKKA_NODE_DIAGNOSTICS_V3 = 9,
  PYQUOKKA_NODE_STEERING_SAFE_POINT_V3 = 10,
  PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V3 = 11,
  PYQUOKKA_NODE_COMMIT_COARSE_STEP_V3 = 12,
  PYQUOKKA_NODE_MAYBE_REGRID_V3 = 13,
};

enum pyquokka_time_point_v3 : std::uint32_t {
  PYQUOKKA_TIME_NONE_V3 = 0,
  PYQUOKKA_TIME_T_V3 = 1,
  PYQUOKKA_TIME_HALF_V3 = 2,
  PYQUOKKA_TIME_FULL_V3 = 3,
};

struct pyquokka_graph_node_v3 {
  pyquokka_graph_node_kind_v3 kind;
  int level;
  pyquokka_time_point_v3 time;
  int dt_divisor;
  int coarse_temporal_interpolation;
};

using pyquokka_append_graph_node_fn_v3 =
    int (*)(void *context, const pyquokka_graph_node_v3 *node);

struct pyquokka_graph_builder_v3 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  void *context;
  pyquokka_append_graph_node_fn_v3 append;
};

using pyquokka_expand_integrator_fn_v3 =
    int (*)(int max_level, int refinement_ratio, int subcycling,
            pyquokka_graph_builder_v3 *builder);

struct pyquokka_integrator_api_v3 {
  std::uint32_t struct_size;
  std::uint32_t api_version;
  pyquokka_expand_integrator_fn_v3 expand;
};

using pyquokka_register_plugin_fn_v3 =
    int (*)(pyquokka_plugin_registry_v3 *registry);

} // extern "C"
