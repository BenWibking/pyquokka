#include "plugin_catalog.hpp"

#include <pyquokka/generated/sdk_build_identity.hpp>
#include <pyquokka/plugin_abi.hpp>

#include <mpi.h>

#include <dlfcn.h>

#include <array>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <stdexcept>

namespace pyquokka::runtime {
namespace {

std::string read_file(std::string const &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("plugin DSO does not exist: " + path);
  return {std::istreambuf_iterator<char>(stream),
          std::istreambuf_iterator<char>()};
}

std::string manifest_from_bytes(std::string const &bytes,
                                std::string const &path) {
  constexpr std::string_view begin = "PYQUOKKA_MANIFEST_V1_BEGIN\n";
  constexpr std::string_view end = "\nPYQUOKKA_MANIFEST_V1_END";
  auto const start = bytes.find(begin);
  if (start == std::string::npos) {
    throw std::runtime_error("plugin DSO has no embedded manifest: " + path);
  }
  auto const content = start + begin.size();
  auto const finish = bytes.find(end, content);
  if (finish == std::string::npos ||
      bytes.find(begin, content) != std::string::npos) {
    throw std::runtime_error("plugin DSO has an invalid embedded manifest: " +
                             path);
  }
  return bytes.substr(content, finish - content);
}

std::string json_string(std::string const &json, std::string const &key) {
  std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*\\\"([^\\\"]*)\\\"");
  std::smatch match;
  if (!std::regex_search(json, match, pattern)) {
    throw std::runtime_error("plugin manifest is missing " + key);
  }
  return match[1].str();
}

std::vector<std::string> span_strings(pyquokka_string_span_v2 span) {
  if (span.size != 0 && span.data == nullptr) {
    throw std::runtime_error("plugin contract contains a null string span");
  }
  std::vector<std::string> result;
  result.reserve(span.size);
  for (std::size_t index = 0; index < span.size; ++index) {
    if (span.data[index] == nullptr) {
      throw std::runtime_error("plugin contract contains a null string");
    }
    result.emplace_back(span.data[index]);
  }
  return result;
}

std::string centering(pyquokka_centering_v2 value) {
  switch (value) {
  case PYQUOKKA_CENTERING_CELL_V2:
    return "cell";
  case PYQUOKKA_CENTERING_FACE_V2:
    return "face";
  }
  throw std::runtime_error("plugin contract has an invalid centering");
}

std::string persistence(pyquokka_persistence_v2 value) {
  switch (value) {
  case PYQUOKKA_PERSISTENCE_CHECKPOINTED_V2:
    return "checkpointed";
  case PYQUOKKA_PERSISTENCE_TRANSIENT_V2:
    return "transient";
  }
  throw std::runtime_error("plugin contract has an invalid persistence");
}

compiler::Value parameter_default(pyquokka_parameter_v2 const &value) {
  switch (value.kind) {
  case PYQUOKKA_PARAMETER_NULL_V2:
    return nullptr;
  case PYQUOKKA_PARAMETER_INT_V2:
    return value.default_int;
  case PYQUOKKA_PARAMETER_REAL_V2:
    return value.default_real;
  case PYQUOKKA_PARAMETER_REAL_VECTOR_V2: {
    if (value.default_real_vector.size != 0 &&
        value.default_real_vector.data == nullptr) {
      throw std::runtime_error("plugin parameter has a null vector default");
    }
    compiler::Value::Array result;
    for (std::size_t index = 0; index < value.default_real_vector.size;
         ++index) {
      result.emplace_back(value.default_real_vector.data[index]);
    }
    return result;
  }
  }
  throw std::runtime_error("plugin parameter has an invalid default kind");
}

compiler::ComponentContract
copy_contract(pyquokka_component_v2 const &component) {
  if (component.contract == nullptr || component.contract->api_version != 2 ||
      component.contract->struct_size <
          sizeof(pyquokka_component_contract_v2)) {
    throw std::runtime_error(
        "plugin registered an incompatible typed contract");
  }
  auto const &source = *component.contract;
  compiler::ComponentContract result;
  if (component.component_id == nullptr) {
    throw std::runtime_error("plugin registered a null component ID");
  }
  result.component_id = component.component_id;
  switch (component.kind) {
  case PYQUOKKA_COMPONENT_OPERATOR_V1:
    result.kind = "operator";
    break;
  case PYQUOKKA_COMPONENT_INTEGRATOR_V1:
    result.kind = "integrator";
    break;
  case PYQUOKKA_COMPONENT_DIAGNOSTIC_V1:
    result.kind = "diagnostic";
    break;
  default:
    throw std::runtime_error("plugin registered an invalid component kind");
  }
  if (source.semantic_count != 0 && source.semantics == nullptr) {
    throw std::runtime_error("plugin contract contains a null semantics array");
  }
  for (std::size_t index = 0; index < source.semantic_count; ++index) {
    auto const &item = source.semantics[index];
    std::vector<int> shape;
    if (item.shape.size != 0 && item.shape.data == nullptr) {
      throw std::runtime_error("plugin semantic contains a null shape");
    }
    shape.assign(item.shape.data, item.shape.data + item.shape.size);
    result.semantics.push_back({item.id, item.scalar_type, std::move(shape),
                                item.dimensions, centering(item.centering),
                                item.sampling, persistence(item.persistence),
                                item.conservation_role});
  }
  if (source.field_count != 0 && source.fields == nullptr) {
    throw std::runtime_error("plugin contract contains a null field array");
  }
  for (std::size_t index = 0; index < source.field_count; ++index) {
    auto const &item = source.fields[index];
    result.fields.push_back({item.semantic_id, centering(item.centering),
                             item.components, item.scalar_type,
                             persistence(item.persistence),
                             item.checkpoint_policy, item.transfer_policy});
  }
  result.owns = span_strings(source.owns);
  result.provides = span_strings(source.provides);
  result.requirements = span_strings(source.requirements);
  result.create_authority = span_strings(source.create_authority);
  result.contribute_authority = span_strings(source.contribute_authority);
  if (source.task_count != 0 && source.tasks == nullptr) {
    throw std::runtime_error("plugin contract contains a null task array");
  }
  for (std::size_t index = 0; index < source.task_count; ++index) {
    auto const &item = source.tasks[index];
    result.tasks.push_back(
        {item.id, span_strings(item.reads), span_strings(item.creates),
         span_strings(item.contributes), item.footprint_lower,
         item.footprint_upper, item.scope,
         item.requires_synchronized_hierarchy != 0});
  }
  if (source.parameter_count != 0 && source.parameters == nullptr) {
    throw std::runtime_error("plugin contract contains a null parameter array");
  }
  for (std::size_t index = 0; index < source.parameter_count; ++index) {
    auto const &item = source.parameters[index];
    result.parameters.emplace(
        item.name, compiler::ParameterPolicy{
                       parameter_default(item),
                       item.mutable_at == nullptr
                           ? std::nullopt
                           : std::optional<std::string>(item.mutable_at)});
  }
  if (source.exposed_field_count != 0 && source.exposed_fields == nullptr) {
    throw std::runtime_error(
        "plugin contract contains a null exposed-field array");
  }
  for (std::size_t index = 0; index < source.exposed_field_count; ++index) {
    auto const &item = source.exposed_fields[index];
    result.exposed_fields.emplace(item.name, item.semantic_id);
  }
  return result;
}

void verify_rank_hash(std::string const &hash) {
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized == 0)
    return;
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size <= 1)
    return;
  std::vector<char> hashes(static_cast<std::size_t>(size) * 64U);
  MPI_Allgather(hash.data(), 64, MPI_CHAR, hashes.data(), 64, MPI_CHAR,
                MPI_COMM_WORLD);
  for (int rank = 0; rank < size; ++rank) {
    if (std::string_view(hashes.data() + static_cast<std::size_t>(rank) * 64U,
                         64) != hash) {
      throw std::runtime_error("MPI ranks see different plugin DSO bytes");
    }
  }
}

struct RegistrationContext {
  std::map<std::string, LoadedComponent> components;
  std::string error;
};

int accept_component(void *raw_context,
                     pyquokka_component_v2 const *component) {
  auto &context = *static_cast<RegistrationContext *>(raw_context);
  try {
    if (component == nullptr || component->api_version != 2 ||
        component->struct_size < sizeof(pyquokka_component_v2)) {
      return 2;
    }
    auto contract = copy_contract(*component);
    if (context.components.contains(contract.component_id))
      return 3;
    auto const component_id = contract.component_id;
    context.components.emplace(
        component_id,
        LoadedComponent{std::move(contract), reinterpret_cast<std::uintptr_t>(
                                                 component->component_api)});
    return 0;
  } catch (std::exception const &error) {
    context.error = error.what();
    return 1;
  }
}

compiler::Node resolved_node(pyquokka_graph_node_v2 const &source,
                             std::int64_t index, bool has_fine_level) {
  compiler::Node node;
  node.index = index;
  if (source.level >= 0)
    node.level = source.level;
  auto time = [&]() -> std::optional<std::string> {
    switch (source.time) {
    case PYQUOKKA_TIME_NONE_V2:
      return std::nullopt;
    case PYQUOKKA_TIME_T_V2:
      return "t";
    case PYQUOKKA_TIME_HALF_V2:
      return "t+dt/2";
    case PYQUOKKA_TIME_FULL_V2:
      return "t+dt";
    }
    throw std::runtime_error("integrator emitted an invalid time point");
  }();
  node.time = time;
  if (source.dt_divisor > 0) {
    node.dt = source.dt_divisor == 1
                  ? "dt"
                  : "dt/" + std::to_string(source.dt_divisor);
  }
  switch (source.kind) {
  case PYQUOKKA_NODE_BEGIN_COARSE_STEP_V2:
    node.kind = "BeginCoarseStep";
    node.produces = {"CoarseStepOpen"};
    break;
  case PYQUOKKA_NODE_ZERO_FLUX_REGISTER_V2:
    node.kind = "ZeroFluxRegister";
    node.produces = {"FluxDebt[L0/L1]=0"};
    break;
  case PYQUOKKA_NODE_FILL_GHOSTS_V2:
    node.kind = "FillGhosts";
    node.reads = {"U[L0,old]"};
    node.produces = {"GhostValidity[U,L0,old,1]"};
    break;
  case PYQUOKKA_NODE_ADVANCE_V2: {
    node.kind = "Advance";
    auto const level = source.level;
    node.reads = {"U[L" + std::to_string(level) + ",old]",
                  "GhostValidity[U,L" + std::to_string(level) + ",old,1]"};
    node.creates = {"U[L" + std::to_string(level) + ",new]"};
    if (has_fine_level)
      node.contributes = {"FluxDebt[L0/L1]"};
    break;
  }
  case PYQUOKKA_NODE_FILL_PATCH_V2:
    node.kind = "FillPatch";
    node.reads = {"U[L1,old]", "U[L0,old]"};
    if (source.coarse_temporal_interpolation != 0) {
      node.reads.push_back("U[L0,new]");
      node.metadata["coarse_temporal_interpolation"] = true;
    }
    node.produces = {"GhostValidity[U,L1,old,1]"};
    break;
  case PYQUOKKA_NODE_COMMIT_FINE_SUBSTEP_V2:
    node.kind = "CommitFineSubstep";
    node.reads = {"U[L1,new]"};
    node.produces = {"U[L1,old]"};
    break;
  case PYQUOKKA_NODE_REFLUX_V2:
    node.kind = "Reflux";
    node.reads = {"FluxDebt[L0/L1]", "U[L0,new]"};
    node.produces = {"FluxDebt[L0/L1]=0", "U[L0,new,refluxed]"};
    break;
  case PYQUOKKA_NODE_AVERAGE_DOWN_V2:
    node.kind = "AverageDown";
    node.reads = {"U[L1,old]", "U[L0,new,refluxed]"};
    node.produces = {"SynchronizedAMRHierarchy"};
    break;
  case PYQUOKKA_NODE_DIAGNOSTICS_V2:
    node.kind = "Diagnostics";
    if (has_fine_level) {
      node.requirements = {"SynchronizedAMRHierarchy"};
    } else {
      node.produces = {"SynchronizedAMRHierarchy"};
    }
    break;
  case PYQUOKKA_NODE_STEERING_SAFE_POINT_V2:
    node.kind = "SteeringSafePoint";
    node.requirements = {"SynchronizedAMRHierarchy"};
    node.metadata["safe_point"] = "AFTER_COARSE_STEP";
    break;
  case PYQUOKKA_NODE_OPTIONAL_CHECKPOINT_V2:
    node.kind = "OptionalCheckpoint";
    node.requirements = {"SynchronizedAMRHierarchy"};
    if (has_fine_level)
      node.requirements.push_back("FluxDebt[L0/L1]=0");
    break;
  case PYQUOKKA_NODE_COMMIT_COARSE_STEP_V2:
    node.kind = "CommitCoarseStep";
    node.reads = {has_fine_level ? "U[L0,new,refluxed]" : "U[L0,new]"};
    node.produces = {"U[L0,old]", "CoarseStepClosed"};
    break;
  default:
    throw std::runtime_error("integrator emitted an invalid node kind");
  }
  return node;
}

} // namespace

LoadedPlugin::LoadedPlugin(std::string distribution_, std::string path_,
                           std::string manifest_json_, std::string dso_sha256_,
                           std::map<std::string, LoadedComponent> components_,
                           void *handle)
    : distribution(std::move(distribution_)), path(std::move(path_)),
      manifest_json(std::move(manifest_json_)),
      dso_sha256(std::move(dso_sha256_)), components(std::move(components_)),
      handle_(handle) {}

LoadedPlugin::~LoadedPlugin() {
  if (handle_ != nullptr)
    dlclose(handle_);
}

std::shared_ptr<LoadedPlugin> load_plugin(std::string const &distribution,
                                          std::string const &path) {
  auto const bytes = read_file(path);
  auto const manifest = manifest_from_bytes(bytes, path);
  auto const sdk_build_id = json_string(manifest, "sdk_build_id");
  auto const plugin_id = json_string(manifest, "plugin_id");
  if (sdk_build_id != PYQUOKKA_SDK_BUILD_ID) {
    throw std::runtime_error("plugin " + plugin_id + " was built for SDK " +
                             sdk_build_id + "; runtime requires " +
                             PYQUOKKA_SDK_BUILD_ID +
                             " (rejected before loading)");
  }
  auto const hash = compiler::sha256_hex(bytes);
  verify_rank_hash(hash);
  void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    throw std::runtime_error("failed to load plugin " + path + ": " +
                             dlerror());
  }
  auto register_plugin = reinterpret_cast<pyquokka_register_plugin_fn_v2>(
      dlsym(handle, "pyquokka_register_plugin_v2"));
  if (register_plugin == nullptr) {
    dlclose(handle);
    throw std::runtime_error(path +
                             " does not export pyquokka_register_plugin_v2");
  }
  RegistrationContext context;
  pyquokka_plugin_registry_v2 registry{sizeof(registry), 2, &context,
                                       accept_component};
  int const status = register_plugin(&registry);
  if (status != 0 || !context.error.empty()) {
    dlclose(handle);
    throw std::runtime_error(!context.error.empty()
                                 ? context.error
                                 : "plugin " + plugin_id +
                                       " registration failed with status " +
                                       std::to_string(status));
  }
  if (context.components.empty()) {
    dlclose(handle);
    throw std::runtime_error("plugin " + plugin_id +
                             " registered no components");
  }
  return std::make_shared<LoadedPlugin>(distribution, path, manifest, hash,
                                        std::move(context.components), handle);
}

std::vector<compiler::Node> expand_integrator(std::uintptr_t api_pointer,
                                              int max_level,
                                              int refinement_ratio,
                                              bool subcycling) {
  if (api_pointer == 0)
    throw std::runtime_error("integrator has a null API");
  auto const &api =
      *reinterpret_cast<pyquokka_integrator_api_v2 const *>(api_pointer);
  if (api.api_version != 2 || api.struct_size < sizeof(api) ||
      api.expand == nullptr) {
    throw std::runtime_error("integrator registered an incompatible API");
  }
  std::vector<pyquokka_graph_node_v2> logical;
  auto append = [](void *context, pyquokka_graph_node_v2 const *node) {
    if (node == nullptr)
      return 1;
    static_cast<std::vector<pyquokka_graph_node_v2> *>(context)->push_back(
        *node);
    return 0;
  };
  pyquokka_graph_builder_v2 builder{sizeof(builder), 2, &logical, append};
  int const status = api.expand(max_level, refinement_ratio,
                                static_cast<int>(subcycling), &builder);
  if (status != 0) {
    throw std::runtime_error(
        "native integrator rejected the requested hierarchy");
  }
  std::vector<compiler::Node> result;
  result.reserve(logical.size());
  bool const has_fine_level = max_level > 0;
  for (std::size_t index = 0; index < logical.size(); ++index) {
    result.push_back(resolved_node(
        logical[index], static_cast<std::int64_t>(index), has_fine_level));
  }
  return result;
}

} // namespace pyquokka::runtime
