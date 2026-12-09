// ABOUTME: Umbrella header for PyQuokka source interface v1 plugins.
// ABOUTME: Declares Task, Component, Plugin, and direct C++ catalog registration.
#pragma once

#include <pyquokka/generated/build_identity.hpp>
#include <pyquokka/source/v1/contracts.hpp>
#include <pyquokka/source/v1/invocations.hpp>
#include <pyquokka/source/v1/schedule.hpp>

static_assert(PYQUOKKA_SOURCE_INTERFACE_VERSION == 1,
              "this plugin source requires PyQuokka source interface v1");

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pyquokka::plugin {
class Plugin;
} // namespace pyquokka::plugin

namespace pyquokka::runtime {
void register_compiled_plugin(plugin::Plugin (*factory)()) noexcept;
} // namespace pyquokka::runtime

namespace pyquokka::plugin {

class Task {
public:
  explicit Task(std::string id) : id_(std::move(id)) {}

  Task &reads(std::initializer_list<Resource> v) {
    append(reads_, v);
    return *this;
  }
  Task &reads(std::initializer_list<std::string_view> v) {
    append(reads_, v);
    return *this;
  }
  Task &creates(std::initializer_list<Resource> v) {
    append(creates_, v);
    return *this;
  }
  Task &creates(std::initializer_list<std::string_view> v) {
    append(creates_, v);
    return *this;
  }
  Task &contributes_flux(std::initializer_list<Resource> v) {
    append(flux_contributions_, v);
    return *this;
  }
  Task &contributes_flux(std::initializer_list<std::string_view> v) {
    append(flux_contributions_, v);
    return *this;
  }
  Task &contributes_source(std::initializer_list<Resource> v) {
    append(source_contributions_, v);
    return *this;
  }
  Task &contributes_source(std::initializer_list<std::string_view> v) {
    append(source_contributions_, v);
    return *this;
  }
  Task &footprint(int lower, int upper) {
    footprint_lower_ = lower;
    footprint_upper_ = upper;
    return *this;
  }
  Task &scope(Scope v) {
    scope_ = v;
    return *this;
  }
  Task &method_of_lines() {
    integration_form_ = "method_of_lines";
    return *this;
  }
  Task &requires_synchronized_hierarchy(bool v = true) {
    requires_synchronized_hierarchy_ = v;
    return *this;
  }
  Task &timestep(std::function<amrex::Real(OperatorInvocation const &)> v) {
    timestep_ = std::move(v);
    return *this;
  }
  Task &evaluate_rhs(std::function<int(OperatorInvocation const &)> v) {
    evaluate_rhs_ = std::move(v);
    return *this;
  }
  Task &
  evaluate(std::function<DiagnosticResults(DiagnosticInvocation const &)> v) {
    diagnostic_ = std::move(v);
    return *this;
  }

  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] std::string const &integration_form() const noexcept {
    return integration_form_;
  }
  [[nodiscard]] std::vector<std::string> const &reads_list() const noexcept {
    return reads_;
  }
  [[nodiscard]] std::vector<std::string> const &creates_list() const noexcept {
    return creates_;
  }
  [[nodiscard]] std::vector<std::string> const &
  flux_contributions_list() const noexcept {
    return flux_contributions_;
  }
  [[nodiscard]] std::vector<std::string> const &
  source_contributions_list() const noexcept {
    return source_contributions_;
  }
  [[nodiscard]] int footprint_lower() const noexcept {
    return footprint_lower_;
  }
  [[nodiscard]] int footprint_upper() const noexcept {
    return footprint_upper_;
  }
  [[nodiscard]] Scope scope_value() const noexcept { return scope_; }
  [[nodiscard]] bool requires_synchronized_hierarchy_value() const noexcept {
    return requires_synchronized_hierarchy_;
  }
  [[nodiscard]] bool has_timestep() const noexcept {
    return static_cast<bool>(timestep_);
  }
  [[nodiscard]] bool has_evaluate_rhs() const noexcept {
    return static_cast<bool>(evaluate_rhs_);
  }
  [[nodiscard]] bool has_diagnostic() const noexcept {
    return static_cast<bool>(diagnostic_);
  }

private:
  friend class Component;
  static void append(std::vector<std::string> &to,
                     std::initializer_list<Resource> v) {
    for (auto const &x : v) {
      to.push_back(x.wire_name());
    }
  }
  static void append(std::vector<std::string> &to,
                     std::initializer_list<std::string_view> v) {
    for (auto x : v) {
      to.emplace_back(x);
    }
  }

  std::string id_;
  std::string integration_form_;
  std::vector<std::string> reads_;
  std::vector<std::string> creates_;
  std::vector<std::string> flux_contributions_;
  std::vector<std::string> source_contributions_;
  int footprint_lower_ = 0;
  int footprint_upper_ = 0;
  Scope scope_ = Scope::level;
  bool requires_synchronized_hierarchy_ = false;
  std::function<amrex::Real(OperatorInvocation const &)> timestep_;
  std::function<int(OperatorInvocation const &)> evaluate_rhs_;
  std::function<DiagnosticResults(DiagnosticInvocation const &)> diagnostic_;
};

class Component {
public:
  struct ExposedField {
    std::string name;
    std::string semantic_type_id;
  };

  static Component operator_component(std::string id) {
    return Component(ComponentKind::operator_component, std::move(id));
  }
  static Component integrator_component(
      std::string id,
      std::function<void(IntegratorContext const &, ScheduleBuilder &)>
          expand) {
    Component result(ComponentKind::integrator, std::move(id));
    result.integrator_expansion_ = std::move(expand);
    return result;
  }
  static Component diagnostic_component(std::string id,
                                        DiagnosticDefinition definition) {
    Component result(ComponentKind::diagnostic, std::move(id));
    result.diagnostic_result_names_ = std::move(definition.result_names_);
    result.diagnostic_state_size_ = definition.state_size_;
    result.diagnostic_initialize_state_ =
        std::move(definition.initialize_state_);
    return result;
  }

  Component &semantic_type(SemanticType v) {
    semantic_types_.push_back(std::move(v));
    return *this;
  }
  Component &field(Field v) {
    owns_.push_back(v.id());
    provides_.push_back(Capability::field(v).wire_name());
    fields_.push_back(std::move(v));
    return *this;
  }
  Component &provides(std::initializer_list<Capability> v) {
    for (auto const &x : v) {
      provides_.push_back(x.wire_name());
    }
    return *this;
  }
  Component &provides(std::initializer_list<std::string_view> v) {
    append(provides_, v);
    return *this;
  }
  Component &requirements(std::initializer_list<Capability> v) {
    for (auto const &x : v) {
      requirements_.push_back(x.wire_name());
    }
    return *this;
  }
  Component &requirements(std::initializer_list<std::string_view> v) {
    append(requirements_, v);
    return *this;
  }
  Component &task(Task v) {
    tasks_.push_back(std::move(v));
    return *this;
  }
  Component &parameter(Parameter v) {
    parameters_.push_back(std::move(v));
    return *this;
  }
  Component &expose_field(std::string name, Field const &field) {
    exposed_fields_.push_back({std::move(name), field.id()});
    return *this;
  }

  [[nodiscard]] ComponentKind kind() const noexcept { return kind_; }
  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] std::vector<SemanticType> const &
  semantic_types() const noexcept {
    return semantic_types_;
  }
  [[nodiscard]] std::vector<Field> const &fields() const noexcept {
    return fields_;
  }
  [[nodiscard]] std::vector<std::string> const &owns() const noexcept {
    return owns_;
  }
  [[nodiscard]] std::vector<std::string> const &provides_list() const noexcept {
    return provides_;
  }
  [[nodiscard]] std::vector<std::string> const &
  requirements_list() const noexcept {
    return requirements_;
  }
  [[nodiscard]] std::vector<Task> const &tasks() const noexcept {
    return tasks_;
  }
  [[nodiscard]] std::vector<Parameter> const &parameters() const noexcept {
    return parameters_;
  }
  [[nodiscard]] std::vector<ExposedField> const &
  exposed_fields() const noexcept {
    return exposed_fields_;
  }
  [[nodiscard]] std::vector<std::string> const &
  diagnostic_result_names() const noexcept {
    return diagnostic_result_names_;
  }
  [[nodiscard]] std::size_t diagnostic_state_size() const noexcept {
    return diagnostic_state_size_;
  }
  [[nodiscard]] bool has_diagnostic_initializer() const noexcept {
    return static_cast<bool>(diagnostic_initialize_state_);
  }
  [[nodiscard]] bool has_integrator_expansion() const noexcept {
    return static_cast<bool>(integrator_expansion_);
  }

  [[nodiscard]] Task const *find_task(std::string_view task_id) const noexcept {
    Task const *found = nullptr;
    for (auto const &task : tasks_) {
      if (task.id_ == task_id) {
        if (found != nullptr) {
          return nullptr;
        }
        found = &task;
      }
    }
    return found;
  }

  [[nodiscard]] bool has_diagnostic_callback() const noexcept {
    std::size_t count = 0;
    for (auto const &task : tasks_) {
      if (task.diagnostic_) {
        ++count;
      }
    }
    return count == 1;
  }

  [[nodiscard]] amrex::Real
  invoke_timestep(std::span<NamedCellReadView const> reads, TaskContext context,
                  RuntimeParameterSpan parameters) const {
    try {
      auto const &task = operator_task(context);
      if (!task.timestep_) {
        amrex::Abort("missing timestep callback");
      }
      return task.timestep_(
          OperatorInvocation(reads, {}, {}, context, parameters));
    } catch (std::exception const &error) {
      amrex::Abort(std::string("plugin timestep callback failed: ") +
                   error.what());
    } catch (...) {
      amrex::Abort("plugin timestep callback failed with an unknown exception");
    }
    return -1.0;
  }

  [[nodiscard]] int invoke_rhs(std::span<NamedCellReadView const> reads,
                               std::span<NamedFaceFluxView const> fluxes,
                               std::span<NamedCellSourceView const> sources,
                               TaskContext context,
                               RuntimeParameterSpan parameters) const {
    try {
      auto const &task = operator_task(context);
      if (!task.evaluate_rhs_) {
        amrex::Abort("missing right-hand-side callback");
      }
      return task.evaluate_rhs_(
          OperatorInvocation(reads, fluxes, sources, context, parameters));
    } catch (std::exception const &error) {
      amrex::Abort(std::string("plugin right-hand-side callback failed: ") +
                   error.what());
    } catch (...) {
      amrex::Abort(
          "plugin right-hand-side callback failed with an unknown exception");
    }
    return 1;
  }

  void initialize_diagnostic_state(RuntimeParameterSpan parameters,
                                   std::span<std::byte> state) const {
    try {
      if (state.size() != diagnostic_state_size_) {
        amrex::Abort("diagnostic state size mismatch");
      }
      if (diagnostic_initialize_state_) {
        diagnostic_initialize_state_(parameters, state);
      }
    } catch (std::exception const &error) {
      amrex::Abort(
          std::string("plugin diagnostic initialization callback failed: ") +
          error.what());
    } catch (...) {
      amrex::Abort("plugin diagnostic initialization callback failed with an "
                   "unknown exception");
    }
  }

  [[nodiscard]] std::map<std::string, amrex::Real>
  invoke_diagnostic(DiagnosticHierarchy const &hierarchy,
                    RuntimeParameterSpan parameters,
                    std::span<std::byte> state) const {
    try {
      Task const *selected = nullptr;
      for (auto const &task : tasks_) {
        if (task.diagnostic_) {
          if (selected != nullptr) {
            amrex::Abort("multiple diagnostic callbacks");
          }
          selected = &task;
        }
      }
      if (selected == nullptr) {
        amrex::Abort("missing diagnostic callback");
      }
      if (state.size() != diagnostic_state_size_) {
        amrex::Abort("diagnostic state size mismatch");
      }
      std::vector<std::byte> next_state(state.begin(), state.end());
      auto const values = selected->diagnostic_(
          DiagnosticInvocation(hierarchy, parameters, next_state));
      if (values.entries().size() != diagnostic_result_names_.size()) {
        amrex::Abort("diagnostic returned the wrong result count");
      }
      std::map<std::string, amrex::Real> named;
      for (auto const &[name, value] : values.entries()) {
        if (std::find(diagnostic_result_names_.begin(),
                      diagnostic_result_names_.end(),
                      name) == diagnostic_result_names_.end()) {
          amrex::Abort("diagnostic returned an unknown result");
        }
        if (!named.emplace(name, value).second) {
          amrex::Abort("diagnostic returned a duplicate result");
        }
      }
      if (named.size() != diagnostic_result_names_.size()) {
        amrex::Abort("diagnostic omitted a result");
      }
      std::copy(next_state.begin(), next_state.end(), state.begin());
      return named;
    } catch (std::exception const &error) {
      amrex::Abort(
          std::string("plugin diagnostic evaluation callback failed: ") +
          error.what());
    } catch (...) {
      amrex::Abort("plugin diagnostic evaluation callback failed with an "
                   "unknown exception");
    }
    return {};
  }

  [[nodiscard]] std::vector<ScheduleNode>
  expand_integrator(int max_level, int refinement_ratio,
                    bool subcycling) const {
    if (!integrator_expansion_) {
      throw std::invalid_argument("missing integrator expansion");
    }
    std::vector<ScheduleNode> nodes;
    IntegratorContext const context(max_level, refinement_ratio, subcycling);
    ScheduleBuilder schedule(nodes, context);
    integrator_expansion_(context, schedule);
    return nodes;
  }

private:
  Component(ComponentKind kind, std::string id)
      : kind_(kind), id_(std::move(id)) {}

  static void append(std::vector<std::string> &to,
                     std::initializer_list<std::string_view> v) {
    for (auto x : v) {
      to.emplace_back(x);
    }
  }

  Task const &operator_task(TaskContext const &context) const {
    if (context.task_id.empty()) {
      amrex::Abort("missing task id");
    }
    Task const *found = nullptr;
    for (auto const &task : tasks_) {
      if (task.id_ == context.task_id) {
        if (found != nullptr) {
          amrex::Abort("duplicate task id");
        }
        found = &task;
      }
    }
    if (found == nullptr) {
      amrex::Abort("unknown task id");
    }
    return *found;
  }

  ComponentKind kind_;
  std::string id_;
  std::function<void(IntegratorContext const &, ScheduleBuilder &)>
      integrator_expansion_;
  std::vector<std::string> diagnostic_result_names_;
  std::size_t diagnostic_state_size_ = 0;
  std::function<void(RuntimeParameterSpan, std::span<std::byte>)>
      diagnostic_initialize_state_;
  std::vector<SemanticType> semantic_types_;
  std::vector<Field> fields_;
  std::vector<std::string> owns_;
  std::vector<std::string> provides_;
  std::vector<std::string> requirements_;
  std::vector<Task> tasks_;
  std::vector<Parameter> parameters_;
  std::vector<ExposedField> exposed_fields_;
};

class Plugin {
public:
  Plugin(std::string id, std::string version)
      : id_(std::move(id)), version_(std::move(version)) {}

  Component &add(Component component) {
    components_.push_back(std::move(component));
    return components_.back();
  }
  [[nodiscard]] std::string const &id() const noexcept { return id_; }
  [[nodiscard]] std::string const &version() const noexcept { return version_; }
  [[nodiscard]] std::vector<Component> const &components() const noexcept {
    return components_;
  }

private:
  std::string id_;
  std::string version_;
  std::vector<Component> components_;
};

} // namespace pyquokka::plugin

#define PYQUOKKA_COMPILED_PLUGIN(FACTORY)                                      \
  namespace {                                                                  \
  struct PyQuokkaCompiledPluginRegistrar {                                     \
    PyQuokkaCompiledPluginRegistrar() {                                        \
      ::pyquokka::runtime::register_compiled_plugin(&(FACTORY));               \
    }                                                                          \
  };                                                                           \
  PyQuokkaCompiledPluginRegistrar const pyquokka_compiled_plugin_registrar{};  \
  }
