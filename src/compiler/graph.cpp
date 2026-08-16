// ABOUTME: Implements the deterministic native graph compiler passes.
// ABOUTME: Binds integrator nodes to typed opcodes with numeric time and
// timestep scales.
#include "graph.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

namespace pyquokka::compiler {
namespace {

std::string escape_json(std::string const &value) {
  std::ostringstream stream;
  stream << '"';
  for (unsigned char character : value) {
    switch (character) {
    case '"':
      stream << "\\\"";
      break;
    case '\\':
      stream << "\\\\";
      break;
    case '\b':
      stream << "\\b";
      break;
    case '\f':
      stream << "\\f";
      break;
    case '\n':
      stream << "\\n";
      break;
    case '\r':
      stream << "\\r";
      break;
    case '\t':
      stream << "\\t";
      break;
    default:
      if (character < 0x20U) {
        stream << "\\u" << std::hex << std::setw(4) << std::setfill('0')
               << static_cast<int>(character) << std::dec;
      } else {
        stream << static_cast<char>(character);
      }
    }
  }
  stream << '"';
  return stream.str();
}

std::string canonical_double(double value) {
  if (!std::isfinite(value)) {
    throw GraphFailure("canonical plans cannot contain non-finite numbers");
  }
  char buffer[64];
  auto const [end, error] = std::to_chars(std::begin(buffer), std::end(buffer),
                                          value, std::chars_format::general);
  if (error != std::errc{}) {
    throw GraphFailure("failed to serialize a plan number");
  }
  std::string result(buffer, end);
  // Python's JSON encoder preserves a decimal point for integral floats.
  if (result.find_first_of(".eE") == std::string::npos) {
    result += ".0";
  }
  return result;
}

Value strings(std::vector<std::string> const &values) {
  Value::Array result;
  result.reserve(values.size());
  for (auto const &value : values)
    result.emplace_back(value);
  return result;
}

bool contains(std::vector<std::string> const &values,
              std::string const &candidate) {
  return std::find(values.begin(), values.end(), candidate) != values.end();
}

std::vector<StorageBinding>
plan_storage(std::vector<ComponentInstance> const &instances,
             std::map<std::string, FieldSchema> const &fields) {
  std::vector<StorageBinding> result;
  std::map<std::tuple<std::string, std::string, std::string>, int> offsets;
  for (auto const &[semantic_id, field] : fields) {
    int footprint = 0;
    std::string reason = "no stencil consumers";
    bool creates_next = false;
    for (auto const &instance : instances) {
      for (auto const &task : instance.contract.tasks) {
        if (contains(task.reads, semantic_id)) {
          int const width = std::max(std::abs(task.footprint_lower),
                                     std::abs(task.footprint_upper));
          if (width > footprint) {
            footprint = width;
            reason = task.id + " reads offsets [" +
                     std::to_string(task.footprint_lower) + "," +
                     std::to_string(task.footprint_upper) + "]";
          }
        }
        creates_next =
            creates_next || contains(task.creates, "next:" + semantic_id);
      }
    }
    auto const group =
        std::make_tuple(field.centering, field.scalar_type, field.persistence);
    int const offset = offsets[group];
    offsets[group] += field.components;
    result.push_back(StorageBinding{
        semantic_id,
        field.centering == "cell" && field.persistence == "checkpointed"
            ? "cell_state"
            : field.centering + "_" + field.persistence,
        offset, field.components,
        creates_next ? std::vector<std::string>{"old", "new"}
                     : std::vector<std::string>{"old"},
        footprint, reason});
  }
  return result;
}

void validate_dependencies(std::vector<Node> const &nodes,
                           std::vector<ComponentInstance> const &instances) {
  std::vector<std::string> kinds;
  kinds.reserve(nodes.size());
  bool has_fine_level = false;
  for (auto const &node : nodes) {
    kinds.push_back(node.kind);
    has_fine_level = has_fine_level || (node.level && *node.level == 1);
  }
  std::vector<std::string> required{"Diagnostics", "SteeringSafePoint",
                                    "CommitCoarseStep"};
  if (has_fine_level) {
    required.insert(required.end(),
                    {"ZeroFluxRegister", "Reflux", "AverageDown"});
  }
  for (auto const &kind : required) {
    if (!contains(kinds, kind)) {
      throw GraphFailure("integrator graph omits required node " + kind);
    }
  }
  auto position = [&](std::string const &kind) {
    return static_cast<std::size_t>(std::distance(
        kinds.begin(), std::find(kinds.begin(), kinds.end(), kind)));
  };
  auto const diagnostics = position("Diagnostics");
  auto const steering = position("SteeringSafePoint");
  auto const commit = position("CommitCoarseStep");
  std::size_t average_down = 0;
  if (has_fine_level) {
    auto const reflux = position("Reflux");
    average_down = position("AverageDown");
    if (!(reflux < average_down && average_down < diagnostics)) {
      throw GraphFailure(
          "synchronized diagnostics must run after reflux and average-down");
    }
  }
  std::vector<std::size_t> checkpoints;
  for (std::size_t index = 0; index < kinds.size(); ++index) {
    if (kinds[index] == "OptionalCheckpoint")
      checkpoints.push_back(index);
  }
  if (checkpoints.size() != 1 ||
      !(diagnostics < steering && steering < checkpoints[0] &&
        checkpoints[0] < commit)) {
    throw GraphFailure("control nodes must order diagnostics, steering, "
                       "checkpoint, then commit");
  }
  if (has_fine_level && checkpoints[0] < average_down) {
    throw GraphFailure(
        "checkpoints are only legal at synchronized coarse-step boundaries");
  }
  int flux_debt = 0;
  for (auto const &node : nodes) {
    if (node.kind == "ZeroFluxRegister") {
      flux_debt = 0;
    } else if (node.kind == "Advance" && !node.contributes.empty()) {
      ++flux_debt;
    } else if (node.kind == "Reflux") {
      if (flux_debt == 0) {
        throw GraphFailure("reflux has no accumulated flux contributions");
      }
      flux_debt = 0;
    } else if ((node.kind == "Diagnostics" ||
                node.kind == "OptionalCheckpoint") &&
               flux_debt != 0) {
      throw GraphFailure(node.kind +
                         " is scheduled while flux-register debt is live");
    }
  }
  bool synchronized_diagnostic = false;
  for (auto const &instance : instances) {
    if (instance.contract.kind != "diagnostic")
      continue;
    for (auto const &task : instance.contract.tasks) {
      synchronized_diagnostic =
          synchronized_diagnostic || task.requires_synchronized_hierarchy;
    }
  }
  if (synchronized_diagnostic && has_fine_level && diagnostics < average_down) {
    throw GraphFailure("diagnostic requires a synchronized hierarchy");
  }
}

} // namespace

const char *node_op_name(NodeOp op) {
  switch (op) {
  case NodeOp::BeginCoarseStep:
    return "BeginCoarseStep";
  case NodeOp::ZeroFluxRegister:
    return "ZeroFluxRegister";
  case NodeOp::FillGhosts:
    return "FillGhosts";
  case NodeOp::Advance:
    return "Advance";
  case NodeOp::FillPatch:
    return "FillPatch";
  case NodeOp::CommitFineSubstep:
    return "CommitFineSubstep";
  case NodeOp::Reflux:
    return "Reflux";
  case NodeOp::AverageDown:
    return "AverageDown";
  case NodeOp::Diagnostics:
    return "Diagnostics";
  case NodeOp::SteeringSafePoint:
    return "SteeringSafePoint";
  case NodeOp::OptionalCheckpoint:
    return "OptionalCheckpoint";
  case NodeOp::CommitCoarseStep:
    return "CommitCoarseStep";
  }
  return "unknown";
}

ResourceBinding bind_resource(std::string const &name,
                              std::vector<StorageBinding> const &storage,
                              bool face_flux) {
  std::string semantic_id = name;
  for (std::string_view const prefix :
       {std::string_view("next:"), std::string_view("flux:")}) {
    if (semantic_id.starts_with(prefix)) {
      semantic_id.erase(0, prefix.size());
      break;
    }
  }
  auto const found = std::find_if(storage.begin(), storage.end(),
                                  [&](StorageBinding const &candidate) {
                                    return candidate.semantic_id == semantic_id;
                                  });
  if (found == storage.end()) {
    throw GraphFailure("cannot bind runtime resource " + name);
  }
  return ResourceBinding{semantic_id, face_flux ? "face_flux" : found->bundle,
                         found->component_offset, found->components,
                         found->ghost_cells};
}

std::vector<InvocationBinding>
bind_invocations(std::string_view kind,
                 std::vector<ComponentInstance> const &instances,
                 std::vector<StorageBinding> const &storage) {
  std::vector<InvocationBinding> result;
  for (auto const &instance : instances) {
    if (instance.role != kind) {
      continue;
    }
    for (auto const &task : instance.contract.tasks) {
      InvocationBinding invocation;
      invocation.instance_id = instance.instance_id;
      invocation.api_address = instance.api_address;
      for (auto const &resource : task.reads) {
        invocation.reads.push_back(bind_resource(resource, storage, false));
      }
      for (auto const &resource : task.creates) {
        invocation.creates.push_back(bind_resource(resource, storage, false));
      }
      for (auto const &resource : task.contributes) {
        invocation.contributes.push_back(
            bind_resource(resource, storage, true));
      }
      result.push_back(std::move(invocation));
    }
  }
  return result;
}

std::vector<BoundNode>
bind_nodes(std::vector<Node> const &nodes,
           std::vector<ComponentInstance> const &instances,
           std::vector<StorageBinding> const &storage) {
  std::vector<BoundNode> result;
  result.reserve(nodes.size());
  for (auto const &node : nodes) {
    BoundNode bound;
    if (node.kind == "BeginCoarseStep") {
      bound.op = NodeOp::BeginCoarseStep;
    } else if (node.kind == "ZeroFluxRegister") {
      bound.op = NodeOp::ZeroFluxRegister;
    } else if (node.kind == "FillGhosts") {
      bound.op = NodeOp::FillGhosts;
    } else if (node.kind == "Advance") {
      bound.op = NodeOp::Advance;
      bound.invocations = bind_invocations("operator", instances, storage);
    } else if (node.kind == "FillPatch") {
      bound.op = NodeOp::FillPatch;
    } else if (node.kind == "CommitFineSubstep") {
      bound.op = NodeOp::CommitFineSubstep;
    } else if (node.kind == "Reflux") {
      bound.op = NodeOp::Reflux;
    } else if (node.kind == "AverageDown") {
      bound.op = NodeOp::AverageDown;
    } else if (node.kind == "Diagnostics") {
      bound.op = NodeOp::Diagnostics;
      bound.invocations = bind_invocations("diagnostic", instances, storage);
    } else if (node.kind == "SteeringSafePoint") {
      bound.op = NodeOp::SteeringSafePoint;
    } else if (node.kind == "OptionalCheckpoint") {
      bound.op = NodeOp::OptionalCheckpoint;
    } else if (node.kind == "CommitCoarseStep") {
      bound.op = NodeOp::CommitCoarseStep;
    } else {
      throw GraphFailure("execution plan cannot bind node kind " + node.kind);
    }
    bound.level = node.level.value_or(0);
    if (node.time) {
      if (*node.time == "t") {
        bound.time_offset = 0.0;
      } else if (*node.time == "t+dt/2") {
        bound.time_offset = 0.5;
      } else if (*node.time == "t+dt") {
        bound.time_offset = 1.0;
      } else {
        throw GraphFailure("execution plan cannot bind time point " +
                           *node.time);
      }
    }
    if (node.dt) {
      if (*node.dt == "dt") {
        bound.dt_scale = 1.0;
      } else if (node.dt->starts_with("dt/")) {
        int divisor = 0;
        auto const [end, error] = std::from_chars(
            node.dt->data() + 3, node.dt->data() + node.dt->size(), divisor);
        if (error != std::errc{} || end != node.dt->data() + node.dt->size() ||
            divisor <= 0) {
          throw GraphFailure("execution plan cannot bind timestep " + *node.dt);
        }
        bound.dt_scale = 1.0 / static_cast<double>(divisor);
      } else {
        throw GraphFailure("execution plan cannot bind timestep " + *node.dt);
      }
    }
    auto const interpolation =
        node.metadata.find("coarse_temporal_interpolation");
    if (interpolation != node.metadata.end()) {
      auto const *flag = std::get_if<bool>(&interpolation->second.storage);
      if (flag == nullptr) {
        throw GraphFailure("coarse temporal interpolation is not a flag");
      }
      bound.coarse_temporal_interpolation = *flag;
    }
    if (bound.op == NodeOp::SteeringSafePoint) {
      auto const found = node.metadata.find("safe_point");
      if (found == node.metadata.end()) {
        throw GraphFailure("steering safe point node has no safe point");
      }
      auto const *name = std::get_if<std::string>(&found->second.storage);
      if (name == nullptr) {
        throw GraphFailure("steering safe point is not a string");
      }
      bound.safe_point = *name;
    }
    result.push_back(bound);
  }
  return result;
}

std::string canonical_json(Value const &value) {
  return std::visit(
      [](auto const &item) -> std::string {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return "null";
        } else if constexpr (std::is_same_v<T, bool>) {
          return item ? "true" : "false";
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
          return std::to_string(item);
        } else if constexpr (std::is_same_v<T, double>) {
          return canonical_double(item);
        } else if constexpr (std::is_same_v<T, std::string>) {
          return escape_json(item);
        } else if constexpr (std::is_same_v<T, Value::Array>) {
          std::string result = "[";
          for (std::size_t index = 0; index < item.size(); ++index) {
            if (index != 0)
              result += ',';
            result += canonical_json(item[index]);
          }
          return result + ']';
        } else {
          std::string result = "{";
          std::size_t index = 0;
          for (auto const &[key, child] : item) {
            if (index++ != 0)
              result += ',';
            result += escape_json(key) + ':' + canonical_json(child);
          }
          return result + '}';
        }
      },
      value.storage);
}

std::string sha256_hex(std::string const &value) {
  auto *context = EVP_MD_CTX_new();
  if (context == nullptr)
    throw std::bad_alloc();
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int size = 0;
  bool const ok = EVP_DigestInit_ex(context, EVP_sha256(), nullptr) == 1 &&
                  EVP_DigestUpdate(context, value.data(), value.size()) == 1 &&
                  EVP_DigestFinal_ex(context, digest, &size) == 1;
  EVP_MD_CTX_free(context);
  if (!ok)
    throw GraphFailure("failed to compute plan SHA-256");
  std::ostringstream stream;
  stream << std::hex << std::setfill('0');
  for (unsigned int index = 0; index < size; ++index) {
    stream << std::setw(2) << static_cast<unsigned int>(digest[index]);
  }
  return stream.str();
}

Value Node::canonical() const {
  Value::Object result{{"contributes", strings(contributes)},
                       {"creates", strings(creates)},
                       {"index", index},
                       {"kind", kind},
                       {"level", level ? Value(*level) : Value(nullptr)},
                       {"produces", strings(produces)},
                       {"reads", strings(reads)},
                       {"requires", strings(requirements)}};
  if (time)
    result["time"] = *time;
  if (dt)
    result["dt"] = *dt;
  if (!metadata.empty())
    result["metadata"] = metadata;
  return result;
}

Value StorageBinding::canonical() const {
  return Value::Object{{"bundle", bundle},
                       {"component_offset", component_offset},
                       {"components", components},
                       {"ghost_cells", ghost_cells},
                       {"reason", reason},
                       {"semantic_id", semantic_id},
                       {"time_slots", strings(time_slots)}};
}

Value ResourceBinding::canonical() const {
  return Value::Object{{"bundle", bundle},
                       {"component_offset", component_offset},
                       {"components", components},
                       {"ghost_cells", ghost_cells},
                       {"semantic_id", semantic_id}};
}

Value InvocationBinding::canonical() const {
  auto resources = [](std::vector<ResourceBinding> const &bindings) {
    Value::Array result;
    for (auto const &binding : bindings) {
      result.push_back(binding.canonical());
    }
    return result;
  };
  return Value::Object{{"contributes", resources(contributes)},
                       {"creates", resources(creates)},
                       {"instance_id", instance_id},
                       {"reads", resources(reads)}};
}

Value BoundNode::canonical() const {
  Value::Array invocation_values;
  for (auto const &invocation : invocations) {
    invocation_values.push_back(invocation.canonical());
  }
  Value::Object result{{"invocations", std::move(invocation_values)},
                       {"level", level},
                       {"op", std::string(node_op_name(op))}};
  if (time_offset) {
    result["time_offset"] = *time_offset;
  }
  if (dt_scale) {
    result["dt_scale"] = *dt_scale;
  }
  if (coarse_temporal_interpolation) {
    result["coarse_temporal_interpolation"] = true;
  }
  if (safe_point) {
    result["safe_point"] = *safe_point;
  }
  return result;
}

Value ResolvedPlan::canonical() const {
  Value::Array component_values;
  for (auto const &component : components)
    component_values.emplace_back(component);
  Value::Array field_values;
  for (auto const &field : fields)
    field_values.emplace_back(field);
  Value::Array node_values;
  for (auto const &node : nodes)
    node_values.push_back(node.canonical());
  Value::Array artifacts;
  for (auto const &artifact : plugin_artifacts)
    artifacts.emplace_back(artifact);
  return Value::Object{{"components", std::move(component_values)},
                       {"dimension", dimension},
                       {"fields", std::move(field_values)},
                       {"mesh_epoch", mesh_epoch},
                       {"nodes", std::move(node_values)},
                       {"plugin_artifacts", std::move(artifacts)},
                       {"safe_points", strings(safe_points)},
                       {"schema", 1}};
}

std::string ResolvedPlan::sha256() const {
  return sha256_hex(canonical_json(canonical()));
}

Value ExecutionPlan::canonical() const {
  Value::Array storage_values;
  for (auto const &binding : storage)
    storage_values.push_back(binding.canonical());
  Value::Array scratch_values;
  for (auto const &item : scratch)
    scratch_values.emplace_back(item);
  Value::Array node_values;
  for (auto const &node : nodes)
    node_values.push_back(node.canonical());
  Value::Array bound_node_values;
  for (auto const &node : bound_nodes)
    bound_node_values.push_back(node.canonical());
  return Value::Object{{"mesh_epoch", mesh_epoch},
                       {"bound_nodes", std::move(bound_node_values)},
                       {"nodes", std::move(node_values)},
                       {"resolved_plan_sha256", resolved.sha256()},
                       {"scratch", std::move(scratch_values)},
                       {"storage", std::move(storage_values)}};
}

CompiledPlan compile(CompileInput const &input) {
  if (input.dimension != 1) {
    throw ContractFailure("the prototype is fixed to AMREX_SPACEDIM=1");
  }
  std::map<std::string, SemanticDescriptor> semantics;
  std::map<std::string, FieldSchema> fields;
  std::map<std::string, std::vector<std::string>> owners;
  std::map<std::string, std::vector<std::string>> providers;
  int integrators = 0;

  for (auto const &instance : input.components) {
    if (instance.contract.kind != instance.role) {
      throw ContractFailure(instance.contract.component_id + " is a " +
                            instance.contract.kind + ", not " + instance.role);
    }
    integrators += instance.role == "integrator" ? 1 : 0;
    for (auto const &[name, unused] : instance.supplied_parameters) {
      if (!instance.contract.parameters.contains(name)) {
        throw ContractFailure("unknown parameters for " +
                              instance.contract.component_id + ": " + name);
      }
    }
    for (auto const &descriptor : instance.contract.semantics) {
      auto const found = semantics.find(descriptor.id);
      if (found != semantics.end() && found->second != descriptor) {
        throw ContractFailure("incompatible descriptors registered for " +
                              descriptor.id);
      }
      semantics[descriptor.id] = descriptor;
    }
    for (auto const &field : instance.contract.fields) {
      if (field.scalar_type != "float64" || field.centering != "cell" ||
          field.persistence != "checkpointed") {
        throw ContractFailure(
            "the native runtime currently supports checkpointed float64 "
            "cell fields only: " +
            field.semantic_id);
      }
      auto const found = fields.find(field.semantic_id);
      if (found != fields.end() && found->second != field) {
        throw ContractFailure("incompatible field schemas registered for " +
                              field.semantic_id);
      }
      fields[field.semantic_id] = field;
      if (!semantics.contains(field.semantic_id)) {
        throw ContractFailure("field " + field.semantic_id +
                              " has no semantic descriptor");
      }
    }
    for (auto const &owned : instance.contract.owns) {
      owners[owned].push_back(instance.instance_id);
    }
    for (auto const &provided : instance.contract.provides) {
      providers[provided].push_back(instance.instance_id);
    }
  }
  if (integrators != 1) {
    throw ContractFailure(
        "a simulation requires exactly one integrator; found " +
        std::to_string(integrators));
  }
  for (auto const &[semantic_id, candidates] : owners) {
    if (candidates.size() != 1) {
      std::string joined;
      for (auto const &candidate : candidates) {
        if (!joined.empty())
          joined += ", ";
        joined += candidate;
      }
      throw ContractFailure(semantic_id + " must have one owner; found " +
                            joined);
    }
  }
  for (auto const &instance : input.components) {
    for (auto const &required : instance.contract.requirements) {
      auto const found = providers.find(required);
      auto const count = found == providers.end() ? 0 : found->second.size();
      if (count != 1) {
        throw ContractFailure(instance.instance_id + " requires " + required +
                              ", but found " + std::to_string(count) +
                              " providers");
      }
    }
    for (auto const &task : instance.contract.tasks) {
      for (auto const &created : task.creates) {
        if (!contains(instance.contract.create_authority, created)) {
          throw ContractFailure("task " + task.id + " exceeds " +
                                instance.instance_id +
                                " authority: " + created);
        }
      }
      for (auto const &contributed : task.contributes) {
        if (!contains(instance.contract.contribute_authority, contributed)) {
          throw ContractFailure("task " + task.id + " exceeds " +
                                instance.instance_id +
                                " authority: " + contributed);
        }
      }
      if (instance.contract.kind == "diagnostic" &&
          (!task.creates.empty() || !task.contributes.empty())) {
        throw ContractFailure("diagnostic " + instance.instance_id +
                              " requests state write access");
      }
    }
  }

  std::set<std::string> persistent;
  for (auto const &[semantic_id, field] : fields) {
    if (field.persistence == "checkpointed")
      persistent.insert(semantic_id);
  }
  std::vector<std::string> missing;
  for (auto const &semantic_id : persistent) {
    if (!input.initial_conditions.contains(semantic_id))
      missing.push_back(semantic_id);
  }
  if (!missing.empty()) {
    std::string joined;
    for (auto const &value : missing) {
      if (!joined.empty())
        joined += ", ";
      joined += value;
    }
    throw ContractFailure(
        "missing Python initial condition for persistent fields: " + joined);
  }

  auto storage = plan_storage(input.components, fields);
  validate_dependencies(input.integrator_nodes, input.components);

  Value::Array semantic_components;
  std::vector<Value::Object> component_records;
  for (auto const &instance : input.components) {
    Value::Object parameters;
    for (auto const &[name, policy] : instance.contract.parameters) {
      parameters[name] = policy.default_value;
    }
    for (auto const &[name, value] : instance.supplied_parameters) {
      parameters[name] = value;
    }
    component_records.push_back(
        {{"component_id", instance.contract.component_id},
         {"instance_id", instance.instance_id},
         {"kind", instance.contract.kind},
         {"parameters", parameters}});
    semantic_components.emplace_back(
        Value::Object{{"component_id", instance.contract.component_id},
                      {"instance_id", instance.instance_id},
                      {"kind", instance.contract.kind},
                      {"owns", strings(instance.contract.owns)},
                      {"parameters", parameters},
                      {"provides", strings(instance.contract.provides)},
                      {"requires", strings(instance.contract.requirements)}});
  }

  Value::Array semantic_fields;
  std::vector<Value::Object> field_records;
  for (auto const &[semantic_id, field] : fields) {
    auto const owner = owners.at(semantic_id).front();
    semantic_fields.emplace_back(
        Value::Object{{"owner", owner}, {"semantic_id", semantic_id}});
    auto const binding = std::find_if(
        storage.begin(), storage.end(), [&](StorageBinding const &candidate) {
          return candidate.semantic_id == semantic_id;
        });
    field_records.push_back({{"centering", field.centering},
                             {"checkpoint_policy", field.checkpoint_policy},
                             {"components", field.components},
                             {"persistence", field.persistence},
                             {"scalar_type", field.scalar_type},
                             {"semantic_id", semantic_id},
                             {"storage", binding->canonical()},
                             {"transfer_policy", field.transfer_policy}});
  }

  Value::Array initial;
  for (auto const &[semantic_id, callback] : input.initial_conditions) {
    initial.emplace_back(
        Value::Object{{"callback", callback}, {"semantic_id", semantic_id}});
  }
  Value::Array steering;
  for (auto const &handler : input.steering_handlers)
    steering.emplace_back(handler);
  Value semantic =
      Value::Object{{"components", std::move(semantic_components)},
                    {"fields", std::move(semantic_fields)},
                    {"initial_conditions", std::move(initial)},
                    {"refinement_policy", input.refinement_policy
                                              ? Value(*input.refinement_policy)
                                              : Value(nullptr)},
                    {"steering_handlers", std::move(steering)}};

  std::vector<std::string> safe_points;
  for (auto const &node : input.integrator_nodes) {
    if (node.kind == "SteeringSafePoint") {
      auto const found = node.metadata.find("safe_point");
      if (found != node.metadata.end()) {
        safe_points.push_back(std::get<std::string>(found->second.storage));
      }
    }
  }
  ResolvedPlan resolved{input.dimension,
                        0,
                        std::move(component_records),
                        std::move(field_records),
                        input.integrator_nodes,
                        std::move(safe_points),
                        input.plugin_artifacts};
  int face_flux_components = 0;
  for (auto const &binding : storage) {
    if (binding.bundle == "cell_state") {
      face_flux_components = std::max(
          face_flux_components, binding.component_offset + binding.components);
    }
  }
  std::vector<Value::Object> scratch{{{"centering", "face"},
                                      {"components", face_flux_components},
                                      {"id", "face_flux"},
                                      {"lifetime", "operator_launch"},
                                      {"pool_slots", 1}}};
  ExecutionPlan execution{0, resolved, std::move(storage), std::move(scratch),
                          input.integrator_nodes};
  execution.bound_nodes =
      bind_nodes(input.integrator_nodes, input.components, execution.storage);
  return CompiledPlan{SemanticGraph{std::move(semantic)}, std::move(resolved),
                      std::move(execution)};
}

} // namespace pyquokka::compiler
