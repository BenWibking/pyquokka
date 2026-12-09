// ABOUTME: Implements the deterministic native graph compiler passes.
// ABOUTME: Binds integrator nodes to typed opcodes with numeric time and
// timestep scales.
#include "graph.hpp"

#include <pyquokka/generated/build_identity.hpp>

#include <openssl/evp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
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

template <typename T> Value numbers(std::vector<T> const &values) {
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

Value parameter_value(ComponentInstance const &instance,
                      std::string const &name) {
  auto const supplied = instance.supplied_parameters.find(name);
  if (supplied != instance.supplied_parameters.end()) {
    return supplied->second;
  }
  auto const policy = instance.contract.parameters.find(name);
  if (policy == instance.contract.parameters.end()) {
    throw ContractFailure(instance.instance_id + " has no parameter " + name);
  }
  return policy->second.default_value;
}

bool value_matches_kind(Value const &value, std::string const &kind) {
  if (kind == "null") {
    return std::holds_alternative<std::nullptr_t>(value.storage);
  }
  if (kind == "int") {
    return std::holds_alternative<std::int64_t>(value.storage);
  }
  if (kind == "real") {
    return std::holds_alternative<double>(value.storage) ||
           std::holds_alternative<std::int64_t>(value.storage);
  }
  if (kind == "real_vector") {
    auto const *items = std::get_if<Value::Array>(&value.storage);
    return items != nullptr &&
           std::all_of(items->begin(), items->end(), [](Value const &item) {
             return std::holds_alternative<double>(item.storage) ||
                    std::holds_alternative<std::int64_t>(item.storage);
           });
  }
  if (kind == "semantic_type") {
    return std::holds_alternative<std::string>(value.storage);
  }
  return false;
}

std::string resolve_resource(ComponentInstance const &instance,
                             std::string const &resource) {
  std::size_t const marker = resource.find('$');
  if (marker == std::string::npos) {
    return resource;
  }
  std::string const prefix = resource.substr(0, marker);
  std::string const parameter = resource.substr(marker + 1);
  auto const value = parameter_value(instance, parameter);
  auto const *semantic = std::get_if<std::string>(&value.storage);
  if (semantic == nullptr || semantic->empty()) {
    throw ContractFailure(instance.instance_id + "." + parameter +
                          " must resolve to a semantic ID");
  }
  return prefix + *semantic;
}

bool contains_resolved(ComponentInstance const &instance,
                       std::vector<std::string> const &values,
                       std::string const &candidate) {
  return std::any_of(values.begin(), values.end(), [&](auto const &value) {
    return resolve_resource(instance, value) == candidate;
  });
}

std::string semantic_type_id_from_resource(std::string resource) {
  for (std::string_view const prefix :
       {std::string_view("next:"), std::string_view("flux:"),
        std::string_view("source:")}) {
    if (resource.starts_with(prefix)) {
      resource.erase(0, prefix.size());
      break;
    }
  }
  return resource;
}

std::vector<StorageBinding>
plan_storage(std::vector<ComponentInstance> const &instances,
             std::map<std::string, FieldSchema> const &fields) {
  std::vector<StorageBinding> result;
  std::map<std::tuple<std::string, std::string, std::string>, int> offsets;
  for (auto const &[semantic_type_id, field] : fields) {
    int footprint = 0;
    std::string reason = "no stencil consumers";
    for (auto const &instance : instances) {
      for (auto const &task : instance.contract.tasks) {
        bool const reads_field = std::any_of(
            task.reads.begin(), task.reads.end(), [&](std::string const &read) {
              return resolve_resource(instance, read) == semantic_type_id;
            });
        if (reads_field) {
          int const width = std::max(std::abs(task.footprint_lower),
                                     std::abs(task.footprint_upper));
          if (width > footprint) {
            footprint = width;
            reason = task.id + " reads offsets [" +
                     std::to_string(task.footprint_lower) + "," +
                     std::to_string(task.footprint_upper) + "]";
          }
        }
      }
    }
    auto const group =
        std::make_tuple(field.centering, field.scalar_type, field.persistence);
    int const offset = offsets[group];
    offsets[group] += field.components;
    result.push_back(StorageBinding{
        semantic_type_id,
        field.centering == "cell" && field.persistence == "checkpointed"
            ? "cell_state"
            : field.centering + "_" + field.persistence,
        offset, field.components, footprint, reason});
  }
  return result;
}

void validate_dependencies(std::vector<ResolvedNode> const &nodes,
                           std::vector<ComponentInstance> const &instances,
                           int max_level) {
  std::vector<NodeOp> operations;
  operations.reserve(nodes.size());
  bool const has_fine_level = max_level > 0;
  int finest_advanced_level = -1;
  for (auto const &node : nodes) {
    operations.push_back(node.op);
    if (node.level) {
      if (*node.level < 0 || *node.level > max_level) {
        throw GraphFailure(
            "integrator node references a level outside the configured mesh");
      }
      if (node.op == NodeOp::Advance) {
        finest_advanced_level = std::max(finest_advanced_level, *node.level);
      }
    }
  }
  bool const operator_contributes_flux =
      std::any_of(instances.begin(), instances.end(), [](auto const &instance) {
        return instance.contract.kind == "operator" &&
               std::any_of(instance.contract.tasks.begin(),
                           instance.contract.tasks.end(), [](auto const &task) {
                             return !task.flux_contributions.empty();
                           });
      });
  for (std::size_t begin = 0; begin < nodes.size();) {
    if (nodes[begin].op != NodeOp::Advance) {
      ++begin;
      continue;
    }
    auto const &first = nodes[begin];
    if (!first.level || !first.dt_divisor || first.stage_index != 0 ||
        first.stage_count <= 0) {
      throw GraphFailure(
          "integration stage is missing level, timestep, or stage metadata");
    }
    auto const stage_count = static_cast<std::size_t>(first.stage_count);
    if (begin + stage_count > nodes.size())
      throw GraphFailure("integration method has an incomplete stage sequence");
    std::vector<double> derived_flux_weights;
    derived_flux_weights.reserve(stage_count);
    double weight_sum = 0.0;
    double time_moment = 0.0;
    for (std::size_t stage_index = 0; stage_index < stage_count;
         ++stage_index) {
      auto const &stage = nodes[begin + stage_index];
      if (stage.op != NodeOp::Advance || stage.level != first.level ||
          stage.dt_divisor != first.dt_divisor ||
          stage.stage_count != first.stage_count ||
          stage.stage_index != static_cast<int>(stage_index)) {
        throw GraphFailure("integration stages are not contiguous and ordered");
      }
      if (!std::isfinite(stage.stage_time) || stage.stage_time < 0.0 ||
          stage.stage_time > 1.0 || !std::isfinite(stage.start_weight) ||
          !std::isfinite(stage.input_weight) ||
          !std::isfinite(stage.rhs_weight) ||
          !std::isfinite(stage.flux_weight) || stage.start_weight < 0.0 ||
          stage.input_weight < 0.0 || stage.rhs_weight < 0.0 ||
          std::abs(stage.start_weight + stage.input_weight - 1.0) > 1.0e-12) {
        throw GraphFailure("integration stage has invalid coefficients");
      }
      for (auto &weight : derived_flux_weights)
        weight *= stage.input_weight;
      derived_flux_weights.push_back(stage.rhs_weight);
    }
    for (std::size_t stage_index = 0; stage_index < stage_count;
         ++stage_index) {
      auto const &stage = nodes[begin + stage_index];
      if (std::abs(stage.flux_weight - derived_flux_weights[stage_index]) >
          1.0e-12) {
        throw GraphFailure(
            "integration stage flux weight disagrees with state algebra");
      }
      weight_sum += stage.flux_weight;
      time_moment += stage.flux_weight * stage.stage_time;
    }
    if (std::abs(weight_sum - 1.0) > 1.0e-12 ||
        (stage_count > 1 && std::abs(time_moment - 0.5) > 1.0e-12)) {
      throw GraphFailure("integration method has inconsistent order weights");
    }
    begin += stage_count;
  }
  std::vector<NodeOp> required{NodeOp::Advance, NodeOp::Diagnostics,
                               NodeOp::SteeringSafePoint,
                               NodeOp::CommitCoarseStep};
  if (has_fine_level) {
    required.push_back(NodeOp::AverageDown);
    if (operator_contributes_flux) {
      required.push_back(NodeOp::ZeroFluxRegister);
      required.push_back(NodeOp::Reflux);
    }
  }
  for (auto const operation : required) {
    if (std::find(operations.begin(), operations.end(), operation) ==
        operations.end()) {
      throw GraphFailure("integrator graph omits required node " +
                         std::string(node_op_name(operation)));
    }
  }
  if (finest_advanced_level != max_level) {
    throw GraphFailure(
        "integrator graph does not match configured mesh max_level");
  }
  auto positions = [&](NodeOp operation) {
    std::vector<std::size_t> result;
    for (std::size_t index = 0; index < operations.size(); ++index) {
      if (operations[index] == operation) {
        result.push_back(index);
      }
    }
    return result;
  };
  auto const diagnostic_positions = positions(NodeOp::Diagnostics);
  auto const steering_positions = positions(NodeOp::SteeringSafePoint);
  auto const checkpoint_positions = positions(NodeOp::OptionalCheckpoint);
  auto const commit_positions = positions(NodeOp::CommitCoarseStep);
  if (diagnostic_positions.size() != 1 || steering_positions.size() != 1 ||
      checkpoint_positions.size() != 1 || commit_positions.size() != 1 ||
      !(diagnostic_positions[0] < steering_positions[0] &&
        steering_positions[0] < checkpoint_positions[0] &&
        checkpoint_positions[0] < commit_positions[0]) ||
      commit_positions[0] + 1 != operations.size()) {
    throw GraphFailure("control nodes must order diagnostics, steering, "
                       "checkpoint, then commit");
  }
  auto const diagnostics = diagnostic_positions[0];
  auto const checkpoint = checkpoint_positions[0];
  for (std::size_t index = diagnostics + 1; index < operations.size();
       ++index) {
    if (operations[index] == NodeOp::Advance) {
      throw GraphFailure(
          "advance nodes cannot be scheduled after synchronized diagnostics");
    }
  }
  std::vector<int> flux_debt(static_cast<std::size_t>(max_level), 0);
  std::vector<bool> average_down_debt(static_cast<std::size_t>(max_level),
                                      false);
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    auto const &node = nodes[index];
    if (node.op == NodeOp::ZeroFluxRegister) {
      if (!node.level || *node.level < 0 || *node.level >= max_level) {
        throw GraphFailure("flux-register reset has an invalid interface");
      }
      flux_debt[static_cast<std::size_t>(*node.level)] = 0;
    } else if (node.op == NodeOp::Advance) {
      if (!node.level) {
        throw GraphFailure("advance node has no level");
      }
      if (has_fine_level && operator_contributes_flux) {
        if (*node.level < max_level) {
          ++flux_debt[static_cast<std::size_t>(*node.level)];
        }
        if (*node.level > 0) {
          ++flux_debt[static_cast<std::size_t>(*node.level - 1)];
        }
      }
      if (*node.level > 0) {
        average_down_debt[static_cast<std::size_t>(*node.level - 1)] = true;
      }
    } else if (node.op == NodeOp::Reflux && operator_contributes_flux) {
      if (!node.level || *node.level < 0 || *node.level >= max_level ||
          flux_debt[static_cast<std::size_t>(*node.level)] == 0) {
        throw GraphFailure("reflux has no accumulated flux contributions");
      }
      flux_debt[static_cast<std::size_t>(*node.level)] = 0;
      average_down_debt[static_cast<std::size_t>(*node.level)] = true;
    } else if (node.op == NodeOp::AverageDown) {
      if (!node.level || *node.level < 0 || *node.level >= max_level) {
        throw GraphFailure("average-down has an invalid interface");
      }
      if (operator_contributes_flux &&
          flux_debt[static_cast<std::size_t>(*node.level)] != 0) {
        throw GraphFailure(
            "synchronized diagnostics must run after flux correction and "
            "average-down");
      }
      average_down_debt[static_cast<std::size_t>(*node.level)] = false;
    } else if (node.op == NodeOp::Diagnostics ||
               node.op == NodeOp::OptionalCheckpoint) {
      if (std::any_of(flux_debt.begin(), flux_debt.end(),
                      [](int debt) { return debt != 0; })) {
        throw GraphFailure(std::string(node_op_name(node.op)) +
                           " is scheduled while flux-register debt is live");
      }
      if (std::any_of(average_down_debt.begin(), average_down_debt.end(),
                      [](bool pending) { return pending; })) {
        if (node.op == NodeOp::OptionalCheckpoint) {
          throw GraphFailure(
              "checkpoints are only legal at synchronized coarse-step "
              "boundaries");
        }
        throw GraphFailure(
            "synchronized diagnostics must run after flux correction and "
            "average-down");
      }
    }
  }
  if (has_fine_level) {
    auto const average_down_positions = positions(NodeOp::AverageDown);
    if (average_down_positions.empty() ||
        average_down_positions.back() >= diagnostics ||
        average_down_positions.back() >= checkpoint) {
      throw GraphFailure(
          "synchronized diagnostics must run after flux correction and "
          "average-down");
    }
  }
}

} // namespace

const char *node_op_name(NodeOp op) {
  switch (op) {
  case NodeOp::BeginCoarseStep:
    return "BeginCoarseStep";
  case NodeOp::MaybeRegrid:
    return "MaybeRegrid";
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

const char *time_point_name(TimePoint time) {
  switch (time) {
  case TimePoint::Start:
    return "t";
  case TimePoint::Midpoint:
    return "t+dt/2";
  case TimePoint::End:
    return "t+dt";
  }
  return "unknown";
}

const char *safe_point_name(SafePoint safe_point) {
  switch (safe_point) {
  case SafePoint::AfterCoarseStep:
    return "AFTER_COARSE_STEP";
  }
  return "unknown";
}

ResourceBinding bind_resource(ComponentInstance const &instance,
                              std::string const &name,
                              std::vector<StorageBinding> const &storage,
                              std::string_view contribution_bundle = {},
                              int read_ghost_cells = -1) {
  std::string semantic_type_id = resolve_resource(instance, name);
  for (std::string_view const prefix :
       {std::string_view("next:"), std::string_view("flux:"),
        std::string_view("source:")}) {
    if (semantic_type_id.starts_with(prefix)) {
      semantic_type_id.erase(0, prefix.size());
      break;
    }
  }
  auto const found = std::find_if(
      storage.begin(), storage.end(), [&](StorageBinding const &candidate) {
        return candidate.semantic_type_id == semantic_type_id;
      });
  if (found == storage.end()) {
    throw GraphFailure("cannot bind runtime resource " + name);
  }
  return ResourceBinding{
      semantic_type_id,
      contribution_bundle.empty() ? found->bundle
                                  : std::string(contribution_bundle),
      found->component_offset, found->components,
      read_ghost_cells >= 0 ? read_ghost_cells : found->ghost_cells};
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
      int const task_ghost_cells = std::max(std::abs(task.footprint_lower),
                                            std::abs(task.footprint_upper));
      InvocationBinding invocation;
      invocation.instance_id = instance.instance_id;
      invocation.task_id = task.id;
      invocation.api_address = instance.api_address;
      for (auto const &resource : task.reads) {
        invocation.reads.push_back(
            bind_resource(instance, resource, storage, {}, task_ghost_cells));
      }
      for (auto const &resource : task.creates) {
        invocation.creates.push_back(
            bind_resource(instance, resource, storage));
      }
      for (auto const &resource : task.flux_contributions) {
        invocation.flux_contributions.push_back(
            bind_resource(instance, resource, storage, "face_flux"));
      }
      for (auto const &resource : task.source_contributions) {
        invocation.source_contributions.push_back(
            bind_resource(instance, resource, storage, "cell_source"));
      }
      result.push_back(std::move(invocation));
    }
  }
  return result;
}

std::vector<BoundNode>
bind_nodes(std::vector<ResolvedNode> const &nodes,
           std::vector<ComponentInstance> const &instances,
           std::vector<StorageBinding> const &storage) {
  std::vector<BoundNode> result;
  result.reserve(nodes.size());
  for (auto const &node : nodes) {
    BoundNode bound;
    bound.op = node.op;
    if (node.op == NodeOp::Advance) {
      bound.invocations = bind_invocations("operator", instances, storage);
      bound.stage_index = node.stage_index;
      bound.stage_count = node.stage_count;
      bound.start_weight = node.start_weight;
      bound.input_weight = node.input_weight;
      bound.rhs_weight = node.rhs_weight;
      bound.flux_weight = node.flux_weight;
      if (node.stage_index >= 0)
        bound.time_offset = node.stage_time;
    } else if (node.op == NodeOp::Diagnostics) {
      bound.invocations = bind_invocations("diagnostic", instances, storage);
    }
    bound.level = node.level.value_or(0);
    if (node.time && node.stage_index < 0) {
      switch (*node.time) {
      case TimePoint::Start:
        bound.time_offset = 0.0;
        break;
      case TimePoint::Midpoint:
        bound.time_offset = 0.5;
        break;
      case TimePoint::End:
        bound.time_offset = 1.0;
        break;
      }
    }
    if (node.dt_divisor) {
      bound.dt_scale = 1.0 / static_cast<double>(*node.dt_divisor);
    }
    bound.coarse_temporal_interpolation = node.coarse_temporal_interpolation;
    bound.safe_point = node.safe_point;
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

namespace {

class JsonParser {
public:
  explicit JsonParser(std::string_view input) : input_(input) {}

  Value parse() {
    Value result = value();
    whitespace();
    if (position_ != input_.size()) {
      fail("trailing content");
    }
    return result;
  }

private:
  [[noreturn]] void fail(std::string_view message) const {
    throw GraphFailure("invalid JSON at byte " + std::to_string(position_) +
                       ": " + std::string(message));
  }

  void whitespace() {
    while (position_ < input_.size() &&
           (input_[position_] == ' ' || input_[position_] == '\n' ||
            input_[position_] == '\r' || input_[position_] == '\t')) {
      ++position_;
    }
  }

  bool take(char character) {
    whitespace();
    if (position_ < input_.size() && input_[position_] == character) {
      ++position_;
      return true;
    }
    return false;
  }

  Value value() {
    whitespace();
    if (position_ >= input_.size()) {
      fail("expected value");
    }
    switch (input_[position_]) {
    case 'n':
      literal("null");
      return nullptr;
    case 't':
      literal("true");
      return true;
    case 'f':
      literal("false");
      return false;
    case '"':
      return string();
    case '[':
      return array();
    case '{':
      return object();
    default:
      return number();
    }
  }

  void literal(std::string_view expected) {
    if (input_.substr(position_, expected.size()) != expected) {
      fail("invalid literal");
    }
    position_ += expected.size();
  }

  unsigned int unicode_code_unit() {
    if (position_ + 4 > input_.size()) {
      fail("truncated unicode escape");
    }
    unsigned int code = 0;
    for (int digit = 0; digit < 4; ++digit) {
      char const hex = input_[position_++];
      code <<= 4U;
      if (hex >= '0' && hex <= '9')
        code += static_cast<unsigned int>(hex - '0');
      else if (hex >= 'a' && hex <= 'f')
        code += static_cast<unsigned int>(hex - 'a' + 10);
      else if (hex >= 'A' && hex <= 'F')
        code += static_cast<unsigned int>(hex - 'A' + 10);
      else
        fail("invalid unicode escape");
    }
    return code;
  }

  void append_utf8(std::string &result, unsigned int code) {
    if (code <= 0x7fU) {
      result += static_cast<char>(code);
    } else if (code <= 0x7ffU) {
      result += static_cast<char>(0xc0U | (code >> 6U));
      result += static_cast<char>(0x80U | (code & 0x3fU));
    } else if (code <= 0xffffU) {
      result += static_cast<char>(0xe0U | (code >> 12U));
      result += static_cast<char>(0x80U | ((code >> 6U) & 0x3fU));
      result += static_cast<char>(0x80U | (code & 0x3fU));
    } else {
      result += static_cast<char>(0xf0U | (code >> 18U));
      result += static_cast<char>(0x80U | ((code >> 12U) & 0x3fU));
      result += static_cast<char>(0x80U | ((code >> 6U) & 0x3fU));
      result += static_cast<char>(0x80U | (code & 0x3fU));
    }
  }

  std::string string() {
    if (!take('"')) {
      fail("expected string");
    }
    std::string result;
    while (position_ < input_.size()) {
      char character = input_[position_++];
      if (character == '"') {
        return result;
      }
      if (static_cast<unsigned char>(character) < 0x20U) {
        fail("unescaped control character");
      }
      if (character != '\\') {
        result += character;
        continue;
      }
      if (position_ >= input_.size()) {
        fail("truncated escape");
      }
      char const escaped = input_[position_++];
      switch (escaped) {
      case '"':
      case '\\':
      case '/':
        result += escaped;
        break;
      case 'b':
        result += '\b';
        break;
      case 'f':
        result += '\f';
        break;
      case 'n':
        result += '\n';
        break;
      case 'r':
        result += '\r';
        break;
      case 't':
        result += '\t';
        break;
      case 'u': {
        unsigned int code = unicode_code_unit();
        if (code >= 0xd800U && code <= 0xdbffU) {
          if (position_ + 2 > input_.size() || input_[position_] != '\\' ||
              input_[position_ + 1] != 'u') {
            fail("high surrogate has no low surrogate");
          }
          position_ += 2;
          unsigned int const low = unicode_code_unit();
          if (low < 0xdc00U || low > 0xdfffU) {
            fail("invalid low surrogate");
          }
          code = 0x10000U + ((code - 0xd800U) << 10U) + (low - 0xdc00U);
        } else if (code >= 0xdc00U && code <= 0xdfffU) {
          fail("unexpected low surrogate");
        }
        append_utf8(result, code);
        break;
      }
      default:
        fail("invalid escape");
      }
    }
    fail("unterminated string");
  }

  Value array() {
    take('[');
    Value::Array result;
    if (take(']'))
      return result;
    do {
      result.push_back(value());
    } while (take(','));
    if (!take(']'))
      fail("expected array terminator");
    return result;
  }

  Value object() {
    take('{');
    Value::Object result;
    if (take('}'))
      return result;
    do {
      whitespace();
      if (position_ >= input_.size() || input_[position_] != '"')
        fail("expected object key");
      auto key = string();
      if (!take(':'))
        fail("expected key separator");
      if (!result.emplace(std::move(key), value()).second)
        fail("duplicate object key");
    } while (take(','));
    if (!take('}'))
      fail("expected object terminator");
    return result;
  }

  Value number() {
    whitespace();
    std::size_t const begin = position_;
    if (position_ < input_.size() && input_[position_] == '-') {
      ++position_;
    }
    if (position_ >= input_.size())
      fail("expected number");
    if (input_[position_] == '0') {
      ++position_;
      if (position_ < input_.size() && input_[position_] >= '0' &&
          input_[position_] <= '9') {
        fail("leading zero in number");
      }
    } else if (input_[position_] >= '1' && input_[position_] <= '9') {
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    } else {
      fail("expected number");
    }
    if (position_ < input_.size() && input_[position_] == '.') {
      ++position_;
      std::size_t const digits = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (position_ == digits)
        fail("fraction has no digits");
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) {
        ++position_;
      }
      std::size_t const digits = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (position_ == digits)
        fail("exponent has no digits");
    }
    auto const token = input_.substr(begin, position_ - begin);
    if (token.find_first_of(".eE") == std::string_view::npos) {
      std::int64_t integer = 0;
      auto const [end, error] =
          std::from_chars(token.data(), token.data() + token.size(), integer);
      if (error == std::errc{} && end == token.data() + token.size())
        return integer;
    }
    std::string const owned(token);
    char *end = nullptr;
    double const real = std::strtod(owned.c_str(), &end);
    if (end != owned.c_str() + owned.size() || !std::isfinite(real))
      fail("invalid number");
    return real;
  }

  std::string_view input_;
  std::size_t position_ = 0;
};

} // namespace

Value parse_json(std::string_view json) { return JsonParser(json).parse(); }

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

std::vector<std::string> ResolvedNode::logical_reads() const {
  if (op != NodeOp::Advance || stage_index < 0 || !level)
    return {};
  std::string const prefix = "state:level=" + std::to_string(*level) + ":";
  std::vector<std::string> result{
      prefix + (stage_index == 0 ? "step_start"
                                 : "stage=" + std::to_string(stage_index))};
  if (start_weight != 0.0 && stage_index != 0)
    result.push_back(prefix + "step_start");
  return result;
}

std::vector<std::string> ResolvedNode::logical_creates() const {
  if (op != NodeOp::Advance || stage_index < 0 || !level)
    return {};
  std::string const prefix = "state:level=" + std::to_string(*level) + ":";
  return {prefix + (stage_index + 1 == stage_count
                        ? "next"
                        : "stage=" + std::to_string(stage_index + 1))};
}

Value ResolvedNode::canonical() const {
  auto strings = [](std::vector<std::string> const &values) {
    Value::Array result;
    for (auto const &value : values)
      result.emplace_back(value);
    return result;
  };
  auto const creates = logical_creates();
  Value::Object result{{"contributes", Value::Array{}},
                       {"creates", strings(creates)},
                       {"index", index},
                       {"kind", node_op_name(op)},
                       {"level", level ? Value(*level) : Value(nullptr)},
                       {"produces", strings(creates)},
                       {"reads", strings(logical_reads())},
                       {"requires", Value::Array{}}};
  if (time)
    result["time"] = time_point_name(*time);
  if (dt_divisor) {
    result["dt"] = *dt_divisor == 1
                       ? Value("dt")
                       : Value("dt/" + std::to_string(*dt_divisor));
  }
  if (stage_index >= 0) {
    result["time"] = stage_time;
    result["stage"] = stage_index;
    result["stage_count"] = stage_count;
    result["start_weight"] = start_weight;
    result["input_weight"] = input_weight;
    result["rhs_weight"] = rhs_weight;
    result["flux_weight"] = flux_weight;
  }
  Value::Object metadata;
  if (coarse_temporal_interpolation)
    metadata["coarse_temporal_interpolation"] = true;
  if (safe_point)
    metadata["safe_point"] = safe_point_name(*safe_point);
  if (!metadata.empty())
    result["metadata"] = std::move(metadata);
  return result;
}

Value StorageBinding::canonical() const {
  return Value::Object{
      {"bundle", bundle},         {"component_offset", component_offset},
      {"components", components}, {"ghost_cells", ghost_cells},
      {"reason", reason},         {"semantic_type_id", semantic_type_id}};
}

Value MeshConfiguration::canonical() const {
  return Value::Object{{"base_cells", numbers(base_cells)},
                       {"dimension", dimension},
                       {"lower", numbers(lower)},
                       {"max_grid_size", max_grid_size},
                       {"max_level", max_level},
                       {"periodic", numbers(periodic)},
                       {"refinement_ratio", refinement_ratio},
                       {"regrid_interval", regrid_interval},
                       {"subcycling", subcycling},
                       {"upper", numbers(upper)}};
}

Value RuntimeParameterBinding::canonical() const {
  Value::Object result{{"instance_id", instance_id},
                       {"kind", kind},
                       {"name", name},
                       {"value", value}};
  result["mutable_at"] = mutable_at ? Value(*mutable_at) : Value(nullptr);
  return result;
}

Value ResourceBinding::canonical() const {
  return Value::Object{{"bundle", bundle},
                       {"component_offset", component_offset},
                       {"components", components},
                       {"ghost_cells", ghost_cells},
                       {"semantic_type_id", semantic_type_id}};
}

Value InvocationBinding::canonical() const {
  auto resources = [](std::vector<ResourceBinding> const &bindings) {
    Value::Array result;
    for (auto const &binding : bindings) {
      result.push_back(binding.canonical());
    }
    return result;
  };
  return Value::Object{
      {"creates", resources(creates)},
      {"flux_contributions", resources(flux_contributions)},
      {"instance_id", instance_id},
      {"source_contributions", resources(source_contributions)},
      {"task_id", task_id},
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
    result["safe_point"] = safe_point_name(*safe_point);
  }
  if (stage_index >= 0) {
    result["stage"] = stage_index;
    result["stage_count"] = stage_count;
    result["start_weight"] = start_weight;
    result["input_weight"] = input_weight;
    result["rhs_weight"] = rhs_weight;
    result["flux_weight"] = flux_weight;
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
  for (auto const &artifact : compiled_components)
    artifacts.emplace_back(artifact);
  return Value::Object{{"components", std::move(component_values)},
                       {"dimension", dimension},
                       {"fields", std::move(field_values)},
                       {"mesh", mesh.canonical()},
                       {"mesh_epoch", mesh_epoch},
                       {"nodes", std::move(node_values)},
                       {"compiled_components", std::move(artifacts)},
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
  Value::Array parameter_values;
  for (auto const &parameter : parameters)
    parameter_values.push_back(parameter.canonical());
  Value::Array bound_node_values;
  for (auto const &node : bound_nodes)
    bound_node_values.push_back(node.canonical());
  return Value::Object{{"mesh_epoch", mesh_epoch},
                       {"bound_nodes", std::move(bound_node_values)},
                       {"mesh", mesh.canonical()},
                       {"parameters", std::move(parameter_values)},
                       {"storage", std::move(storage_values)}};
}

std::string ExecutionPlan::sha256() const {
  return sha256_hex(canonical_json(canonical()));
}

std::string CompiledPlan::plan_hash() const { return execution_plan.sha256(); }

CompiledPlan compile(CompileInput const &input) {
  if (input.dimension != PYQUOKKA_SPACEDIM ||
      input.mesh.dimension != input.dimension) {
    throw ContractFailure("simulation dimension does not match the compiled "
                          "PyQuokka backend");
  }
  auto const dimensions = static_cast<std::size_t>(input.dimension);
  if (input.mesh.lower.size() != dimensions ||
      input.mesh.upper.size() != dimensions ||
      input.mesh.base_cells.size() != dimensions ||
      input.mesh.periodic.size() != dimensions ||
      input.mesh.max_grid_size <= 0 || input.mesh.max_level < 0 ||
      input.mesh.refinement_ratio <= 0 || input.mesh.regrid_interval == 0 ||
      input.mesh.regrid_interval < -1) {
    throw ContractFailure("compiled mesh configuration is invalid");
  }
  for (std::size_t axis = 0; axis < dimensions; ++axis) {
    if (!(input.mesh.upper[axis] > input.mesh.lower[axis]) ||
        input.mesh.base_cells[axis] <= 0 ||
        (input.mesh.periodic[axis] != 0 && input.mesh.periodic[axis] != 1)) {
      throw ContractFailure("compiled mesh configuration is invalid");
    }
  }
  std::map<std::string, SemanticType> semantic_types;
  std::map<std::string, FieldSchema> fields;
  std::map<std::string, std::vector<std::string>> owners;
  std::map<std::string, std::vector<std::string>> providers;
  int integrators = 0;
  int operators = 0;

  for (auto const &instance : input.components) {
    if (instance.contract.kind != instance.role) {
      throw ContractFailure(instance.contract.component_id + " is a " +
                            instance.contract.kind + ", not " + instance.role);
    }
    integrators += instance.role == "integrator" ? 1 : 0;
    operators += instance.role == "operator" ? 1 : 0;
    for (auto const &[name, value] : instance.supplied_parameters) {
      auto const policy = instance.contract.parameters.find(name);
      if (policy == instance.contract.parameters.end()) {
        throw ContractFailure("unknown parameters for " +
                              instance.contract.component_id + ": " + name);
      }
      if (!value_matches_kind(value, policy->second.kind)) {
        throw ContractFailure(instance.instance_id + "." + name +
                              " does not match declared kind " +
                              policy->second.kind);
      }
    }
    for (auto const &descriptor : instance.contract.semantic_types) {
      auto const found = semantic_types.find(descriptor.id);
      if (found != semantic_types.end() && found->second != descriptor) {
        throw ContractFailure("incompatible descriptors registered for " +
                              descriptor.id);
      }
      semantic_types[descriptor.id] = descriptor;
    }
    for (auto const &field : instance.contract.fields) {
      if (field.scalar_type != "float64" || field.centering != "cell" ||
          field.persistence != "checkpointed") {
        throw ContractFailure(
            "the native runtime currently supports checkpointed float64 "
            "cell fields only: " +
            field.semantic_type_id);
      }
      if (field.checkpoint_policy != "always" ||
          field.transfer_policy != "conservative_cell_average") {
        throw ContractFailure(
            "the native runtime does not implement field policy for " +
            field.semantic_type_id);
      }
      auto const found = fields.find(field.semantic_type_id);
      if (found != fields.end() && found->second != field) {
        throw ContractFailure("incompatible field schemas registered for " +
                              field.semantic_type_id);
      }
      fields[field.semantic_type_id] = field;
      if (!semantic_types.contains(field.semantic_type_id)) {
        throw ContractFailure("field " + field.semantic_type_id +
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
  if (operators == 0) {
    throw ContractFailure("a simulation requires at least one operator");
  }
  for (auto const &[semantic_type_id, candidates] : owners) {
    if (candidates.size() != 1) {
      std::string joined;
      for (auto const &candidate : candidates) {
        if (!joined.empty())
          joined += ", ";
        joined += candidate;
      }
      throw ContractFailure(semantic_type_id + " must have one owner; found " +
                            joined);
    }
  }
  for (auto const &instance : input.components) {
    if (instance.contract.kind == "operator" &&
        instance.contract.tasks.empty()) {
      throw ContractFailure("operator " + instance.instance_id +
                            " must declare at least one level task");
    }
    if (instance.contract.kind == "diagnostic" &&
        instance.contract.tasks.size() != 1) {
      throw ContractFailure("diagnostic " + instance.instance_id +
                            " must declare exactly one hierarchy task");
    }
    for (auto const &required : instance.contract.requirements) {
      auto const resolved_required = resolve_resource(instance, required);
      auto const found = providers.find(resolved_required);
      auto const count = found == providers.end() ? 0 : found->second.size();
      if (count != 1) {
        throw ContractFailure(instance.instance_id + " requires " +
                              resolved_required + ", but found " +
                              std::to_string(count) + " providers");
      }
    }
    for (auto const &task : instance.contract.tasks) {
      if (instance.contract.kind == "operator" && task.scope != "level") {
        throw ContractFailure("operator task " + task.id +
                              " must have level scope");
      }
      if (instance.contract.kind == "operator" &&
          task.integration_form != "method_of_lines") {
        throw ContractFailure("operator task " + task.id +
                              " must declare method-of-lines integration");
      }
      if (instance.contract.kind == "diagnostic" && task.scope != "hierarchy") {
        throw ContractFailure("diagnostic task " + task.id +
                              " must have hierarchy scope");
      }
      if (instance.contract.kind == "operator" && !task.creates.empty()) {
        throw ContractFailure("operator task " + task.id +
                              " cannot create next state; Advance owns the "
                              "finite-volume stage update");
      }
      for (auto const &created : task.creates) {
        if (!contains(instance.contract.create_authority, created)) {
          throw ContractFailure("task " + task.id + " exceeds " +
                                instance.instance_id +
                                " authority: " + created);
        }
      }
      std::set<std::string> flux_targets;
      for (auto const &contributed : task.flux_contributions) {
        auto const resolved = resolve_resource(instance, contributed);
        if (!resolved.starts_with("flux:")) {
          throw ContractFailure("task " + task.id +
                                " declares a non-flux Resource as a transport "
                                "flux: " +
                                resolved);
        }
        if (!contains_resolved(instance,
                               instance.contract.flux_contribute_authority,
                               resolved) ||
            !contains_resolved(instance, instance.contract.provides,
                               resolved)) {
          throw ContractFailure("task " + task.id +
                                " lacks transport-flux "
                                "authority: " +
                                resolved);
        }
        flux_targets.insert(semantic_type_id_from_resource(resolved));
      }
      std::set<std::string> source_targets;
      for (auto const &contributed : task.source_contributions) {
        auto const resolved = resolve_resource(instance, contributed);
        if (!resolved.starts_with("source:")) {
          throw ContractFailure("task " + task.id +
                                " declares a non-source Resource as a local "
                                "source: " +
                                resolved);
        }
        auto const target = semantic_type_id_from_resource(resolved);
        auto const capability = "effect:physical_source:" + target;
        if (!contains_resolved(instance,
                               instance.contract.source_contribute_authority,
                               resolved) ||
            !contains_resolved(instance, instance.contract.provides,
                               capability)) {
          throw ContractFailure("task " + task.id +
                                " lacks physical-source authority: " + target);
        }
        source_targets.insert(target);
      }
      if (!task.source_contributions.empty() &&
          (task.footprint_lower != 0 || task.footprint_upper != 0)) {
        throw ContractFailure("local-source task " + task.id +
                              " must have zero-width spatial footprint");
      }
      for (auto const &target : source_targets) {
        if (flux_targets.contains(target)) {
          throw ContractFailure("task " + task.id +
                                " contributes both a "
                                "transport flux and local source for " +
                                target);
        }
      }
      if (instance.contract.kind == "diagnostic" &&
          (!task.creates.empty() || !task.flux_contributions.empty() ||
           !task.source_contributions.empty())) {
        throw ContractFailure("diagnostic " + instance.instance_id +
                              " requests state write access");
      }
    }
  }

  std::set<std::string> persistent;
  for (auto const &[semantic_type_id, field] : fields) {
    if (field.persistence == "checkpointed")
      persistent.insert(semantic_type_id);
  }
  std::vector<std::string> missing;
  for (auto const &semantic_type_id : persistent) {
    if (!input.initial_conditions.contains(semantic_type_id))
      missing.push_back(semantic_type_id);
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
  if (input.refinement_field && !persistent.contains(*input.refinement_field)) {
    throw ContractFailure(
        "refinement policy references unknown persistent field " +
        *input.refinement_field);
  }
  if (input.refinement_field && !input.refinement_policy) {
    throw ContractFailure("refinement field requires a refinement policy");
  }

  auto storage = plan_storage(input.components, fields);
  validate_dependencies(input.integrator_nodes, input.components,
                        input.mesh.max_level);

  Value::Array semantic_components;
  std::vector<Value::Object> component_records;
  std::vector<RuntimeParameterBinding> runtime_parameters;
  for (auto const &instance : input.components) {
    Value::Object parameters;
    for (auto const &[name, policy] : instance.contract.parameters) {
      parameters[name] = policy.default_value;
    }
    for (auto const &[name, value] : instance.supplied_parameters) {
      parameters[name] = value;
    }
    for (auto const &[name, policy] : instance.contract.parameters) {
      auto const value = parameter_value(instance, name);
      if (!value_matches_kind(value, policy.kind)) {
        throw ContractFailure(instance.instance_id + "." + name +
                              " does not match declared kind " + policy.kind);
      }
      if (policy.kind == "semantic_type") {
        auto const &semantic_type_id = std::get<std::string>(value.storage);
        if (!fields.contains(semantic_type_id)) {
          throw ContractFailure(instance.instance_id + "." + name +
                                " references unknown field " +
                                semantic_type_id);
        }
      }
      if (policy.kind != "null") {
        runtime_parameters.push_back({instance.instance_id, name, policy.kind,
                                      value, policy.mutable_at});
      }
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
  for (auto const &[semantic_type_id, field] : fields) {
    auto const owner = owners.at(semantic_type_id).front();
    semantic_fields.emplace_back(Value::Object{
        {"owner", owner}, {"semantic_type_id", semantic_type_id}});
    auto const binding = std::find_if(
        storage.begin(), storage.end(), [&](StorageBinding const &candidate) {
          return candidate.semantic_type_id == semantic_type_id;
        });
    field_records.push_back({{"centering", field.centering},
                             {"checkpoint_policy", field.checkpoint_policy},
                             {"components", field.components},
                             {"persistence", field.persistence},
                             {"scalar_type", field.scalar_type},
                             {"semantic_type_id", semantic_type_id},
                             {"storage", binding->canonical()},
                             {"transfer_policy", field.transfer_policy}});
  }

  Value::Array initial;
  for (auto const &[semantic_type_id, callback] : input.initial_conditions) {
    initial.emplace_back(Value::Object{{"callback", callback},
                                       {"semantic_type_id", semantic_type_id}});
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
                    {"refinement_field", input.refinement_field
                                             ? Value(*input.refinement_field)
                                             : Value(nullptr)},
                    {"steering_handlers", std::move(steering)}};

  std::vector<std::string> safe_points;
  for (auto const &node : input.integrator_nodes) {
    if (node.safe_point) {
      safe_points.emplace_back(safe_point_name(*node.safe_point));
    }
  }
  ResolvedPlan resolved{input.dimension,
                        0,
                        input.mesh,
                        std::move(component_records),
                        std::move(field_records),
                        input.integrator_nodes,
                        std::move(safe_points),
                        input.compiled_components};
  ExecutionPlan execution{0, input.mesh, std::move(storage),
                          std::move(runtime_parameters)};
  execution.bound_nodes =
      bind_nodes(input.integrator_nodes, input.components, execution.storage);
  return CompiledPlan{SemanticGraph{std::move(semantic)}, std::move(resolved),
                      std::move(execution)};
}

} // namespace pyquokka::compiler
