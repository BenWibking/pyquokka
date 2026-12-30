// ABOUTME: Declares the native graph compiler's value model, contracts, and
// plan types. ABOUTME: Bound nodes carry the typed execution-time resolution of
// integrator nodes.
#pragma once

#include "value.hpp"

#include <array>
#include <pyquokka/contracts.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pyquokka::plugin {
class Component;
} // namespace pyquokka::plugin

namespace pyquokka::compiler {

using common::Value;

#if defined(_WIN32)
#define PYQUOKKA_COMPILER_EXPORT __declspec(dllexport)
#else
#define PYQUOKKA_COMPILER_EXPORT __attribute__((visibility("default")))
#endif

struct PYQUOKKA_COMPILER_EXPORT ContractFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct PYQUOKKA_COMPILER_EXPORT GraphFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct ReadStencilContract {
  std::string resource;
  pyquokka::Stencil stencil{};

  bool operator==(ReadStencilContract const &) const = default;
};

// A Field that a Task binds as a family, its family tag name, and expected
// per-member component count (Q::components). `resource` identifies the bound
// access (e.g., field ID for reads, "flux:<id>" for fluxes) and must be
// non-empty and match `field`.
struct FamilyUseContract {
  std::string field;
  std::string family;
  int member_components = 1;
  std::string resource;

  bool operator==(FamilyUseContract const &) const = default;
};

struct TaskContract {
  std::string id;
  std::vector<std::string> reads;
  std::vector<ReadStencilContract> read_stencils;
  std::vector<std::string> creates;
  std::vector<std::string> flux_contributions;
  std::vector<std::string> source_contributions;
  int footprint_lower = 0;
  int footprint_upper = 0;
  std::string scope;
  std::string integration_form; // "method_of_lines" or "split_source"
  bool requires_synchronized_hierarchy = false;
  std::vector<FamilyUseContract> family_uses;
};

[[nodiscard]] inline bool is_split_source(TaskContract const &task) {
  return task.integration_form == "split_source";
}

struct SemanticType {
  std::string id;
  pyquokka::ValueType value_type = pyquokka::ValueType::real64;
  std::vector<int> shape;
  pyquokka::DimensionSpec dimensions{};
  pyquokka::Layout layout = pyquokka::Layout::cell;
  pyquokka::Sampling sampling = pyquokka::Sampling::cell_average;
  pyquokka::Persistence persistence = pyquokka::Persistence::transient;
  pyquokka::Evolution evolution = pyquokka::Evolution::none;
  pyquokka::Measure measure = pyquokka::Measure::proper;
  pyquokka::Frame frame = pyquokka::Frame::none;

  bool operator==(SemanticType const &) const = default;
};

struct FieldSchema {
  std::string semantic_type_id;
  pyquokka::Layout layout = pyquokka::Layout::cell;
  int components = 0;
  pyquokka::ValueType value_type = pyquokka::ValueType::real64;
  pyquokka::Persistence persistence = pyquokka::Persistence::checkpointed;
  pyquokka::Evolution evolution = pyquokka::Evolution::conserved;
  pyquokka::CheckpointPolicy checkpoint_policy =
      pyquokka::CheckpointPolicy::always;
  pyquokka::AmrPolicy amr_policy =
      pyquokka::AmrPolicy::conservative_cell_average;
  // Name of the family whose member count sets `components`; empty when the
  // count is fixed by the plugin. For family Fields, `member_components` is the
  // fixed per-member component count (Q::components), `member_count` is N,
  // `member_names` is the ordered member names, and `components` is
  // `member_count * member_components`.
  std::string family;
  int member_components = 0;
  int member_count = 0;
  std::vector<std::string> member_names;
  // AMR interpolation limits this Field minus coefficient * carrier. The names
  // are empty when the Field is interpolated as it is; compile() resolves the
  // parameter into one coefficient per carrier component.
  std::string interpolation_carrier;
  std::string interpolation_coefficient;
  std::vector<double> interpolation_coefficients;
  // Components are the x, y and z parts of a vector; a boundary can flip the normal one.
  bool spatial_vector = false;

  bool operator==(FieldSchema const &) const = default;
};

const char *value_type_name(pyquokka::ValueType value);
const char *layout_name(pyquokka::Layout value);
const char *centering_name(pyquokka::Layout value);
const char *sampling_name(pyquokka::Sampling value);
const char *persistence_name(pyquokka::Persistence value);
const char *evolution_name(pyquokka::Evolution value);
const char *measure_name(pyquokka::Measure value);
const char *frame_name(pyquokka::Frame value);
const char *checkpoint_policy_name(pyquokka::CheckpointPolicy value);
const char *amr_policy_name(pyquokka::AmrPolicy value);
std::string canonical_dimensions(pyquokka::DimensionSpec value);

struct ParameterPolicy {
  std::string kind;
  Value default_value;
  std::optional<std::string> mutable_at;
  // Family with one value per member in this family_real parameter; empty otherwise.
  std::string family;
};

struct ComponentContract {
  std::string component_id;
  std::string kind;
  std::vector<SemanticType> semantic_types;
  std::vector<FieldSchema> fields;
  std::vector<std::string> owns;
  std::vector<std::string> provides;
  std::vector<std::string> requirements;
  std::vector<std::string> create_authority;
  std::vector<std::string> flux_contribute_authority;
  std::vector<std::string> source_contribute_authority;
  std::vector<TaskContract> tasks;
  std::map<std::string, ParameterPolicy> parameters;
  std::map<std::string, std::string> exposed_fields;
};

struct ComponentInstance {
  std::string instance_id;
  std::string role;
  ComponentContract contract;
  Value::Object supplied_parameters;
  plugin::Component const *component = nullptr;
};

// Whether any operator Task acts outside the Runge-Kutta stages.
[[nodiscard]] PYQUOKKA_COMPILER_EXPORT bool
has_split_sources(std::vector<ComponentInstance> const &instances);

inline constexpr int maximum_amr_level = 20;

enum class NodeOp {
  BeginCoarseStep,
  MaybeRegrid,
  ZeroFluxRegister,
  FillGhosts,
  Advance,
  FillPatch,
  CommitFineSubstep,
  Reflux,
  AverageDown,
  Diagnostics,
  SteeringSafePoint,
  OptionalCheckpoint,
  CommitCoarseStep,
  BeginSubcycle,
  EndSubcycle,
  ApplySplitSources,
  SelectTimestep,
};

enum class TimePoint { Start, Midpoint, End };

enum class SafePoint { AfterCoarseStep };

const char *node_op_name(NodeOp op);
const char *time_point_name(TimePoint time);
const char *safe_point_name(SafePoint safe_point);

struct ResolvedNode {
  ResolvedNode(std::int64_t index, NodeOp op) : index(index), op(op) {}

  std::int64_t index;
  NodeOp op;
  std::optional<int> level;
  std::optional<TimePoint> time;
  std::optional<int> dt_divisor;
  int stage_index = -1;
  int stage_count = 0;
  double stage_time = 0.0;
  double start_weight = 0.0;
  double input_weight = 1.0;
  double rhs_weight = 1.0;
  double flux_weight = 1.0;
  int repeat_count = 0;
  bool coarse_temporal_interpolation = false;
  std::optional<SafePoint> safe_point;
  // Lifecycle facts the compiler enforced at this node. Filled by compile()
  // from the lifecycle rule table; empty on integrator input.
  std::vector<std::string> requires_predicates;
  std::vector<std::string> forbids_predicates;
  std::vector<std::string> establishes_predicates;
  std::vector<std::string> invalidates_predicates;

  [[nodiscard]] std::vector<std::string> logical_reads() const;
  [[nodiscard]] std::vector<std::string> logical_creates() const;
  Value canonical() const;
};

struct StorageBinding;

// The execution-time resolution of an integrator node: a typed opcode, a
// concrete level, and numeric time/timestep bindings in units of the coarse
// step, so executors never re-parse symbolic strings.
struct ResourceBinding {
  std::string semantic_type_id;
  std::string bundle;
  int component_offset = 0;
  int components = 0;
  int ghost_cells = 0;
  std::vector<int> ghost_axes;

  Value canonical() const;
};

struct InvocationBinding {
  std::string instance_id;
  std::string task_id;
  plugin::Component const *component = nullptr;
  std::vector<ResourceBinding> reads;
  std::vector<ResourceBinding> creates;
  std::vector<ResourceBinding> flux_contributions;
  std::vector<ResourceBinding> source_contributions;

  Value canonical() const;
};

struct BoundNode {
  NodeOp op;
  int level = 0;
  std::optional<double> time_offset;
  std::optional<double> dt_scale;
  bool coarse_temporal_interpolation = false;
  std::optional<SafePoint> safe_point;
  std::vector<InvocationBinding> invocations;
  int stage_index = -1;
  int stage_count = 0;
  double start_weight = 0.0;
  double input_weight = 1.0;
  double rhs_weight = 1.0;
  double flux_weight = 1.0;
  int repeat_count = 0;
  std::vector<std::string> requires_predicates;
  std::vector<std::string> forbids_predicates;
  std::vector<std::string> establishes_predicates;
  std::vector<std::string> invalidates_predicates;

  Value canonical() const;
};

std::vector<BoundNode>
bind_nodes(std::vector<ResolvedNode> const &nodes,
           std::vector<ComponentInstance> const &instances,
           std::vector<StorageBinding> const &storage, int dimension = 1);

struct StorageBinding {
  std::string semantic_type_id;
  std::string bundle;
  int component_offset = 0;
  int components = 0;
  int ghost_cells = 0;
  std::string reason;
  std::vector<int> ghost_axes;
  // Set when AMR interpolates this Field relative to a carrier Field.
  std::string interpolation_carrier;
  std::vector<double> interpolation_coefficients;
  // Set for runtime-sized family Fields (ADR 0009); 0/empty for fixed Fields.
  int member_count = 0;
  int member_components = 0;
  std::vector<std::string> member_names;
  // Set when a physical boundary flips this Field's normal component.
  bool reflects_as_vector = false;
  // Set on the momentum that decides whether gas leaves through an outflow side.
  bool decides_outflow = false;
  // Set on mass densities, which must not enter through an outflow side.
  bool blocks_inflow = false;

  Value canonical() const;
};

enum class BoundaryKind : std::uint8_t { periodic, outflow, reflecting };

const char *boundary_kind_name(BoundaryKind value);
BoundaryKind parse_boundary_kind(std::string_view name);

struct MeshConfiguration {
  int dimension = 1;
  std::vector<double> lower;
  std::vector<double> upper;
  std::vector<int> base_cells;
  int max_grid_size = 0;
  int max_level = 0;
  int refinement_ratio = 1;
  int regrid_interval = -1;
  bool subcycling = true;
  std::vector<int> periodic;
  // Lower and upper kind per axis. Empty when every axis is periodic.
  std::vector<std::array<BoundaryKind, 2>> boundaries;

  [[nodiscard]] bool has_boundary(BoundaryKind kind) const;
  Value canonical() const;
};

struct RuntimeParameterBinding {
  std::string instance_id;
  std::string name;
  std::string kind;
  Value value;
  std::optional<std::string> mutable_at;
  // Family tag name for family_real parameters (ADR 0009); empty otherwise.
  std::string family;

  Value canonical() const;
};

struct CompileInput {
  int dimension = 1;
  MeshConfiguration mesh;
  std::vector<ComponentInstance> components;
  std::map<std::string, std::string> initial_conditions;
  std::optional<std::string> refinement_policy;
  std::optional<std::string> refinement_field;
  std::vector<Value::Object> steering_handlers;
  std::vector<Value::Object> compiled_components;
  std::vector<ResolvedNode> integrator_nodes;
};

struct ResolvedPlan {
  int dimension = 1;
  int mesh_epoch = 0;
  MeshConfiguration mesh;
  std::vector<Value::Object> components;
  std::vector<Value::Object> fields;
  std::vector<ResolvedNode> nodes;
  std::vector<std::string> safe_points;
  std::vector<Value::Object> compiled_components;

  Value canonical() const;
  std::string sha256() const;
};

struct SemanticGraph {
  Value value;
  Value canonical() const { return value; }
};

struct ExecutionPlan {
  int mesh_epoch = 0;
  MeshConfiguration mesh;
  std::vector<StorageBinding> storage;
  std::vector<RuntimeParameterBinding> parameters;
  std::vector<BoundNode> bound_nodes;
  Value canonical() const;
  std::string sha256() const;
};

struct CompiledPlan {
  SemanticGraph semantic_graph;
  ResolvedPlan resolved_plan;
  ExecutionPlan execution_plan;

  std::string plan_hash() const;
};

std::string canonical_json(Value const &value);
Value parse_json(std::string_view json);
std::string sha256_hex(std::string const &value);
CompiledPlan compile(CompileInput const &input);

} // namespace pyquokka::compiler
