#pragma once

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pyquokka::plugin {

using CellReads = pyquokka_cell_read_span_v3;
using CellWrites = pyquokka_cell_write_span_v3;
using FaceFluxes = pyquokka_face_flux_span_v3;
using TaskContext = pyquokka_task_context_v3;
using Parameters = pyquokka_runtime_parameters_v3;
using ParameterValue = pyquokka_runtime_parameter_value_v3;
using GraphBuilder = pyquokka_graph_builder_v3;
using GraphNode = pyquokka_graph_node_v3;

enum class Centering { cell, face };
enum class Persistence { checkpointed, transient };
enum class Scope { level, hierarchy };

class Semantic {
public:
  explicit Semantic(std::string id) : id_(std::move(id)) {}

  Semantic &scalar_type(std::string value) {
    scalar_type_ = std::move(value);
    return *this;
  }
  Semantic &shape(std::initializer_list<int> value) {
    shape_ = value;
    return *this;
  }
  Semantic &dimensions(std::string value) {
    dimensions_ = std::move(value);
    return *this;
  }
  Semantic &centering(Centering value, std::string sampling) {
    centering_ = value;
    sampling_ = std::move(sampling);
    return *this;
  }
  Semantic &persistence(Persistence value) {
    persistence_ = value;
    return *this;
  }
  Semantic &conservation_role(std::string value) {
    conservation_role_ = std::move(value);
    return *this;
  }

private:
  friend class Component;
  std::string id_;
  std::string scalar_type_ = "float64";
  std::vector<int> shape_;
  std::string dimensions_;
  Centering centering_ = Centering::cell;
  std::string sampling_;
  Persistence persistence_ = Persistence::transient;
  std::string conservation_role_ = "none";
};

class Field {
public:
  explicit Field(std::string semantic_id)
      : semantic_id_(std::move(semantic_id)) {}

  Field &centering(Centering value) {
    centering_ = value;
    return *this;
  }
  Field &components(int value) {
    components_ = value;
    return *this;
  }
  Field &scalar_type(std::string value) {
    scalar_type_ = std::move(value);
    return *this;
  }
  Field &persistence(Persistence value) {
    persistence_ = value;
    return *this;
  }
  Field &checkpoint_policy(std::string value) {
    checkpoint_policy_ = std::move(value);
    return *this;
  }
  Field &transfer_policy(std::string value) {
    transfer_policy_ = std::move(value);
    return *this;
  }

private:
  friend class Component;
  std::string semantic_id_;
  Centering centering_ = Centering::cell;
  int components_ = 1;
  std::string scalar_type_ = "float64";
  Persistence persistence_ = Persistence::checkpointed;
  std::string checkpoint_policy_ = "always";
  std::string transfer_policy_ = "conservative_cell_average";
};

class Task {
public:
  explicit Task(std::string id) : id_(std::move(id)) {}

  Task &reads(std::initializer_list<std::string_view> values) {
    append(reads_, values);
    return *this;
  }
  Task &creates(std::initializer_list<std::string_view> values) {
    append(creates_, values);
    return *this;
  }
  Task &contributes(std::initializer_list<std::string_view> values) {
    append(contributes_, values);
    return *this;
  }
  Task &footprint(int lower, int upper) {
    footprint_lower_ = lower;
    footprint_upper_ = upper;
    return *this;
  }
  Task &scope(Scope value) {
    scope_ = value;
    return *this;
  }
  Task &requires_synchronized_hierarchy(bool value = true) {
    requires_synchronized_hierarchy_ = value;
    return *this;
  }

private:
  friend class Component;
  static void append(std::vector<std::string> &destination,
                     std::initializer_list<std::string_view> values) {
    for (auto const value : values)
      destination.emplace_back(value);
  }

  std::string id_;
  std::vector<std::string> reads_;
  std::vector<std::string> creates_;
  std::vector<std::string> contributes_;
  int footprint_lower_ = 0;
  int footprint_upper_ = 0;
  Scope scope_ = Scope::level;
  bool requires_synchronized_hierarchy_ = false;
};

class Parameter {
public:
  static Parameter integer(std::string name, std::int64_t default_value) {
    return Parameter(std::move(name), PYQUOKKA_PARAMETER_INT_V3, default_value,
                     0.0);
  }
  static Parameter real(std::string name, amrex::Real default_value) {
    return Parameter(std::move(name), PYQUOKKA_PARAMETER_REAL_V3, 0,
                     default_value);
  }
  static Parameter real_vector(std::string name,
                               std::initializer_list<amrex::Real> value) {
    Parameter result(std::move(name), PYQUOKKA_PARAMETER_REAL_VECTOR_V3, 0,
                     0.0);
    result.default_real_vector_ = value;
    return result;
  }
  static Parameter semantic(std::string name, std::string default_value = {}) {
    Parameter result(std::move(name), PYQUOKKA_PARAMETER_SEMANTIC_V3, 0, 0.0);
    result.default_semantic_ = std::move(default_value);
    return result;
  }

  Parameter &mutable_at(std::string value) {
    mutable_at_ = std::move(value);
    return *this;
  }

private:
  friend class Component;
  Parameter(std::string name, pyquokka_parameter_kind_v3 kind,
            std::int64_t default_int, amrex::Real default_real)
      : name_(std::move(name)), kind_(kind), default_int_(default_int),
        default_real_(default_real) {}

  std::string name_;
  pyquokka_parameter_kind_v3 kind_ = PYQUOKKA_PARAMETER_NULL_V3;
  std::int64_t default_int_ = 0;
  amrex::Real default_real_ = 0.0;
  std::vector<amrex::Real> default_real_vector_;
  std::string default_semantic_;
  std::string mutable_at_;
};

struct OperatorCallbacks {
  pyquokka_dt_constraint_fn_v3 timestep;
  pyquokka_advance_fn_v3 advance;
};

struct IntegratorCallbacks {
  pyquokka_expand_integrator_fn_v3 expand;
};

struct DiagnosticCallbacks {
  std::vector<std::string> result_names;
  std::size_t accumulator_size;
  std::size_t state_size;
  pyquokka_diagnostic_initialize_accumulator_fn_v3 initialize_accumulator;
  pyquokka_diagnostic_accumulate_fn_v3 accumulate;
  pyquokka_diagnostic_combine_fn_v3 combine;
  pyquokka_diagnostic_initialize_state_fn_v3 initialize_state;
  pyquokka_diagnostic_finalize_fn_v3 finalize;
};

class Component {
public:
  static Component operator_component(std::string id,
                                      OperatorCallbacks callbacks) {
    Component result(PYQUOKKA_COMPONENT_OPERATOR_V3, std::move(id));
    result.operator_callbacks_ = callbacks;
    return result;
  }
  static Component integrator_component(std::string id,
                                        IntegratorCallbacks callbacks) {
    Component result(PYQUOKKA_COMPONENT_INTEGRATOR_V3, std::move(id));
    result.integrator_callbacks_ = callbacks;
    return result;
  }
  static Component diagnostic_component(std::string id,
                                        DiagnosticCallbacks callbacks) {
    Component result(PYQUOKKA_COMPONENT_DIAGNOSTIC_V3, std::move(id));
    result.diagnostic_callbacks_ = std::move(callbacks);
    return result;
  }

  Component &semantic(Semantic value) {
    semantics_.push_back(std::move(value));
    return *this;
  }
  Component &field(Field value) {
    fields_.push_back(std::move(value));
    return *this;
  }
  Component &owns(std::initializer_list<std::string_view> values) {
    append(owns_, values);
    return *this;
  }
  Component &provides(std::initializer_list<std::string_view> values) {
    append(provides_, values);
    return *this;
  }
  Component &requirements(std::initializer_list<std::string_view> values) {
    append(requirements_, values);
    return *this;
  }
  Component &task(Task value) {
    tasks_.push_back(std::move(value));
    return *this;
  }
  Component &parameter(Parameter value) {
    parameters_.push_back(std::move(value));
    return *this;
  }
  Component &expose_field(std::string name, std::string semantic_id) {
    exposed_fields_.push_back({std::move(name), std::move(semantic_id)});
    return *this;
  }

private:
  friend class Plugin;
  struct ExposedField {
    std::string name;
    std::string semantic_id;
  };
  struct LoweredTaskStrings {
    std::vector<const char *> reads;
    std::vector<const char *> creates;
    std::vector<const char *> contributes;
  };

  Component(pyquokka_component_kind_v3 kind, std::string id)
      : kind_(kind), id_(std::move(id)) {}

  static void append(std::vector<std::string> &destination,
                     std::initializer_list<std::string_view> values) {
    for (auto const value : values)
      destination.emplace_back(value);
  }
  static pyquokka_centering_v3 lower(Centering value) {
    return value == Centering::cell ? PYQUOKKA_CENTERING_CELL_V3
                                    : PYQUOKKA_CENTERING_FACE_V3;
  }
  static pyquokka_persistence_v3 lower(Persistence value) {
    return value == Persistence::checkpointed
               ? PYQUOKKA_PERSISTENCE_CHECKPOINTED_V3
               : PYQUOKKA_PERSISTENCE_TRANSIENT_V3;
  }
  static void lower_strings(std::vector<std::string> const &source,
                            std::vector<const char *> &destination) {
    destination.clear();
    destination.reserve(source.size());
    for (auto const &value : source)
      destination.push_back(value.c_str());
  }
  static void append_unique_strings(std::vector<std::string> const &source,
                                    std::vector<const char *> &destination) {
    for (auto const &value : source) {
      bool const present = std::any_of(
          destination.begin(), destination.end(),
          [&](char const *candidate) { return value == candidate; });
      if (!present)
        destination.push_back(value.c_str());
    }
  }
  static pyquokka_string_span_v3 span(std::vector<const char *> const &value) {
    return {value.size(), value.empty() ? nullptr : value.data()};
  }

  void prepare() const {
    lowered_semantics_.clear();
    lowered_semantics_.reserve(semantics_.size());
    for (auto const &value : semantics_) {
      lowered_semantics_.push_back(
          {value.id_.c_str(),
           value.scalar_type_.c_str(),
           {value.shape_.size(),
            value.shape_.empty() ? nullptr : value.shape_.data()},
           value.dimensions_.c_str(),
           lower(value.centering_),
           value.sampling_.c_str(),
           lower(value.persistence_),
           value.conservation_role_.c_str()});
    }

    lowered_fields_.clear();
    lowered_fields_.reserve(fields_.size());
    for (auto const &value : fields_) {
      lowered_fields_.push_back(
          {value.semantic_id_.c_str(), lower(value.centering_),
           value.components_, value.scalar_type_.c_str(),
           lower(value.persistence_), value.checkpoint_policy_.c_str(),
           value.transfer_policy_.c_str()});
    }

    lower_strings(owns_, lowered_owns_);
    lower_strings(provides_, lowered_provides_);
    lower_strings(requirements_, lowered_requirements_);
    lowered_create_authority_.clear();
    lowered_contribute_authority_.clear();
    for (auto const &task : tasks_) {
      append_unique_strings(task.creates_, lowered_create_authority_);
      append_unique_strings(task.contributes_, lowered_contribute_authority_);
    }

    lowered_task_strings_.clear();
    lowered_task_strings_.resize(tasks_.size());
    lowered_tasks_.clear();
    lowered_tasks_.reserve(tasks_.size());
    for (std::size_t index = 0; index < tasks_.size(); ++index) {
      auto const &value = tasks_[index];
      auto &strings = lowered_task_strings_[index];
      lower_strings(value.reads_, strings.reads);
      lower_strings(value.creates_, strings.creates);
      lower_strings(value.contributes_, strings.contributes);
      lowered_tasks_.push_back(
          {value.id_.c_str(), span(strings.reads), span(strings.creates),
           span(strings.contributes), value.footprint_lower_,
           value.footprint_upper_,
           value.scope_ == Scope::level ? "level" : "hierarchy",
           value.requires_synchronized_hierarchy_ ? 1 : 0});
    }

    lowered_parameters_.clear();
    lowered_parameters_.reserve(parameters_.size());
    for (auto const &value : parameters_) {
      lowered_parameters_.push_back(
          {value.name_.c_str(),
           value.kind_,
           value.default_int_,
           value.default_real_,
           {value.default_real_vector_.size(),
            value.default_real_vector_.empty()
                ? nullptr
                : value.default_real_vector_.data()},
           value.default_semantic_.empty() ? nullptr
                                           : value.default_semantic_.c_str(),
           value.mutable_at_.empty() ? nullptr : value.mutable_at_.c_str()});
    }

    lowered_exposed_fields_.clear();
    lowered_exposed_fields_.reserve(exposed_fields_.size());
    for (auto const &value : exposed_fields_) {
      lowered_exposed_fields_.push_back(
          {value.name.c_str(), value.semantic_id.c_str()});
    }

    lowered_contract_ = {
        sizeof(pyquokka_component_contract_v3),
        3,
        lowered_semantics_.empty() ? nullptr : lowered_semantics_.data(),
        lowered_semantics_.size(),
        lowered_fields_.empty() ? nullptr : lowered_fields_.data(),
        lowered_fields_.size(),
        span(lowered_owns_),
        span(lowered_provides_),
        span(lowered_requirements_),
        span(lowered_create_authority_),
        span(lowered_contribute_authority_),
        lowered_tasks_.empty() ? nullptr : lowered_tasks_.data(),
        lowered_tasks_.size(),
        lowered_parameters_.empty() ? nullptr : lowered_parameters_.data(),
        lowered_parameters_.size(),
        lowered_exposed_fields_.empty() ? nullptr
                                        : lowered_exposed_fields_.data(),
        lowered_exposed_fields_.size()};

    switch (kind_) {
    case PYQUOKKA_COMPONENT_OPERATOR_V3:
      lowered_operator_api_ = {sizeof(pyquokka_operator_api_v3), 3,
                               operator_callbacks_.timestep,
                               operator_callbacks_.advance};
      lowered_api_ = &lowered_operator_api_;
      break;
    case PYQUOKKA_COMPONENT_INTEGRATOR_V3:
      lowered_integrator_api_ = {sizeof(pyquokka_integrator_api_v3), 3,
                                 integrator_callbacks_.expand};
      lowered_api_ = &lowered_integrator_api_;
      break;
    case PYQUOKKA_COMPONENT_DIAGNOSTIC_V3:
      lowered_result_names_.clear();
      lowered_result_names_.reserve(diagnostic_callbacks_.result_names.size());
      for (auto const &value : diagnostic_callbacks_.result_names)
        lowered_result_names_.push_back(value.c_str());
      lowered_diagnostic_api_ = {sizeof(pyquokka_diagnostic_api_v3),
                                 3,
                                 span(lowered_result_names_),
                                 diagnostic_callbacks_.accumulator_size,
                                 diagnostic_callbacks_.state_size,
                                 diagnostic_callbacks_.initialize_accumulator,
                                 diagnostic_callbacks_.accumulate,
                                 diagnostic_callbacks_.combine,
                                 diagnostic_callbacks_.initialize_state,
                                 diagnostic_callbacks_.finalize};
      lowered_api_ = &lowered_diagnostic_api_;
      break;
    }
  }

  pyquokka_component_kind_v3 kind_;
  std::string id_;
  OperatorCallbacks operator_callbacks_{};
  IntegratorCallbacks integrator_callbacks_{};
  DiagnosticCallbacks diagnostic_callbacks_{};
  std::vector<Semantic> semantics_;
  std::vector<Field> fields_;
  std::vector<std::string> owns_;
  std::vector<std::string> provides_;
  std::vector<std::string> requirements_;
  std::vector<Task> tasks_;
  std::vector<Parameter> parameters_;
  std::vector<ExposedField> exposed_fields_;

  mutable std::vector<pyquokka_semantic_descriptor_v3> lowered_semantics_;
  mutable std::vector<pyquokka_field_schema_v3> lowered_fields_;
  mutable std::vector<const char *> lowered_owns_;
  mutable std::vector<const char *> lowered_provides_;
  mutable std::vector<const char *> lowered_requirements_;
  mutable std::vector<const char *> lowered_create_authority_;
  mutable std::vector<const char *> lowered_contribute_authority_;
  mutable std::vector<LoweredTaskStrings> lowered_task_strings_;
  mutable std::vector<pyquokka_task_contract_v3> lowered_tasks_;
  mutable std::vector<pyquokka_parameter_v3> lowered_parameters_;
  mutable std::vector<pyquokka_exposed_field_v3> lowered_exposed_fields_;
  mutable std::vector<const char *> lowered_result_names_;
  mutable pyquokka_component_contract_v3 lowered_contract_{};
  mutable pyquokka_operator_api_v3 lowered_operator_api_{};
  mutable pyquokka_integrator_api_v3 lowered_integrator_api_{};
  mutable pyquokka_diagnostic_api_v3 lowered_diagnostic_api_{};
  mutable void const *lowered_api_ = nullptr;
};

class Plugin {
public:
  Component &add(Component component) {
    components_.push_back(std::move(component));
    return components_.back();
  }

  int register_with(pyquokka_plugin_registry_v3 *registry) const {
    if (registry == nullptr || registry->api_version != 3 ||
        registry->struct_size < sizeof(pyquokka_plugin_registry_v3) ||
        registry->register_component == nullptr) {
      return 1;
    }
    if (std::strcmp(pyquokka_runtime_sdk_build_id_v1(),
                    PYQUOKKA_SDK_BUILD_ID) != 0) {
      return 2;
    }
    try {
      for (auto const &component : components_) {
        component.prepare();
        pyquokka_component_v3 const lowered = {sizeof(pyquokka_component_v3),
                                               3,
                                               component.kind_,
                                               component.id_.c_str(),
                                               &component.lowered_contract_,
                                               component.lowered_api_};
        int const status =
            registry->register_component(registry->context, &lowered);
        if (status != 0)
          return status;
      }
    } catch (...) {
      return 3;
    }
    return 0;
  }

private:
  std::vector<Component> components_;
};

} // namespace pyquokka::plugin

#define PYQUOKKA_PLUGIN(FACTORY)                                               \
  extern "C" PYQUOKKA_EXPORT int pyquokka_register_plugin_v3(                  \
      pyquokka_plugin_registry_v3 *registry) {                                 \
    try {                                                                      \
      static const ::pyquokka::plugin::Plugin definition = FACTORY();          \
      return definition.register_with(registry);                               \
    } catch (...) {                                                            \
      return 3;                                                                \
    }                                                                          \
  }
