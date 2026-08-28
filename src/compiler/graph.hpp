// ABOUTME: Declares the native graph compiler's value model, contracts, and
// plan types. ABOUTME: Bound nodes carry the typed execution-time resolution of
// integrator nodes.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace pyquokka::runtime {
class LoadedPlugin;
}

namespace pyquokka::compiler {

struct Value {
  using Array = std::vector<Value>;
  using Object = std::map<std::string, Value>;
  using Storage = std::variant<std::nullptr_t, bool, std::int64_t, double,
                               std::string, Array, Object>;

  Storage storage = nullptr;

  Value() = default;
  Value(std::nullptr_t) : storage(nullptr) {}
  Value(bool value) : storage(value) {}
  Value(std::int64_t value) : storage(value) {}
  Value(int value) : storage(static_cast<std::int64_t>(value)) {}
  Value(double value) : storage(value) {}
  Value(std::string value) : storage(std::move(value)) {}
  Value(char const *value) : storage(std::string(value)) {}
  Value(Array value) : storage(std::move(value)) {}
  Value(Object value) : storage(std::move(value)) {}

  bool operator==(Value const &) const = default;
};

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

struct TaskContract {
  std::string id;
  std::vector<std::string> reads;
  std::vector<std::string> creates;
  std::vector<std::string> contributes;
  int footprint_lower = 0;
  int footprint_upper = 0;
  std::string scope;
  bool requires_synchronized_hierarchy = false;
};

struct SemanticDescriptor {
  std::string id;
  std::string scalar_type;
  std::vector<int> shape;
  std::string dimensions;
  std::string centering;
  std::string sampling;
  std::string persistence;
  std::string conservation_role;

  bool operator==(SemanticDescriptor const &) const = default;
};

struct FieldSchema {
  std::string semantic_id;
  std::string centering;
  int components = 0;
  std::string scalar_type;
  std::string persistence;
  std::string checkpoint_policy;
  std::string transfer_policy;

  bool operator==(FieldSchema const &) const = default;
};

struct ParameterPolicy {
  std::string kind;
  Value default_value;
  std::optional<std::string> mutable_at;
};

struct ComponentContract {
  std::string component_id;
  std::string kind;
  std::vector<SemanticDescriptor> semantics;
  std::vector<FieldSchema> fields;
  std::vector<std::string> owns;
  std::vector<std::string> provides;
  std::vector<std::string> requirements;
  std::vector<std::string> create_authority;
  std::vector<std::string> contribute_authority;
  std::vector<TaskContract> tasks;
  std::map<std::string, ParameterPolicy> parameters;
  std::map<std::string, std::string> exposed_fields;
};

struct ComponentInstance {
  std::string instance_id;
  std::string role;
  ComponentContract contract;
  Value::Object supplied_parameters;
  std::uintptr_t api_address = 0;
};

struct Node {
  std::int64_t index = 0;
  std::string kind;
  std::optional<int> level;
  std::vector<std::string> reads;
  std::vector<std::string> creates;
  std::vector<std::string> contributes;
  std::vector<std::string> requirements;
  std::vector<std::string> produces;
  std::optional<std::string> time;
  std::optional<std::string> dt;
  Value::Object metadata;

  Value canonical() const;
};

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
};

const char *node_op_name(NodeOp op);
struct StorageBinding;

// The execution-time resolution of an integrator node: a typed opcode, a
// concrete level, and numeric time/timestep bindings in units of the coarse
// step, so executors never re-parse symbolic strings.
struct ResourceBinding {
  std::string semantic_id;
  std::string bundle;
  int component_offset = 0;
  int components = 0;
  int ghost_cells = 0;

  Value canonical() const;
};

struct InvocationBinding {
  std::string instance_id;
  std::string task_id;
  std::uintptr_t api_address = 0;
  std::vector<ResourceBinding> reads;
  std::vector<ResourceBinding> creates;
  std::vector<ResourceBinding> contributes;

  Value canonical() const;
};

struct BoundNode {
  NodeOp op;
  int level = 0;
  std::optional<double> time_offset;
  std::optional<double> dt_scale;
  bool coarse_temporal_interpolation = false;
  std::optional<std::string> safe_point;
  std::vector<InvocationBinding> invocations;

  Value canonical() const;
};

std::vector<BoundNode>
bind_nodes(std::vector<Node> const &nodes,
           std::vector<ComponentInstance> const &instances,
           std::vector<StorageBinding> const &storage);

struct StorageBinding {
  std::string semantic_id;
  std::string bundle;
  int component_offset = 0;
  int components = 0;
  int ghost_cells = 0;
  std::string reason;

  Value canonical() const;
};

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

  Value canonical() const;
};

struct RuntimeParameterBinding {
  std::string instance_id;
  std::string name;
  std::string kind;
  Value value;
  std::optional<std::string> mutable_at;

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
  std::vector<Value::Object> plugin_artifacts;
  std::vector<Node> integrator_nodes;
  // Handles to the loaded plugins the components came from, so the compiled
  // execution plan can pin the DSOs its api_address entries point into.
  std::vector<std::shared_ptr<runtime::LoadedPlugin>> plugins;
};

struct ResolvedPlan {
  int dimension = 1;
  int mesh_epoch = 0;
  MeshConfiguration mesh;
  std::vector<Value::Object> components;
  std::vector<Value::Object> fields;
  std::vector<Node> nodes;
  std::vector<std::string> safe_points;
  std::vector<Value::Object> plugin_artifacts;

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
  // Pins the loaded plugin DSOs that the api_address entries in bound_nodes
  // point into, keeping the code valid for the plan's lifetime. Deliberately
  // excluded from canonical() and plan identity.
  std::vector<std::shared_ptr<runtime::LoadedPlugin>> plugin_keepalives;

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
