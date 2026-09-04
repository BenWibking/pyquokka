#include <pyquokka/source/v1/plugin.hpp>

#include "runtime_environment.hpp"
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace pyquokka::plugin;

struct FirstComponent;
struct SecondComponent;
struct IntegratorComponent;
struct DiagnosticComponent;

bool throw_rhs = false;
int first_advances = 0;
int second_advances = 0;

Plugin definition() {
  Field density("density");
  density.dimensions("mass_per_volume")
      .centering(Centering::cell, "cell_average")
      .persistence(Persistence::checkpointed)
      .conservation_role("conserved");
  RealParameter cfl("cfl", 0.8);
  cfl.mutable_at("AFTER_COARSE_STEP");
  SemanticTypeParameter selected_field("field", "density");

  Plugin plugin("test.source", "1.0.0");
  auto &first =
      plugin.add(Component::operator_component<FirstComponent>("test:first"));
  first.field(density)
      .provides({Capability::dt_constraint(density), Capability::flux(density)})
      .requirements({Capability::field(selected_field.resource())})
      .task(Task("shared")
                .method_of_lines()
                .reads({density})
                .contributes_flux({density.flux()})
                .footprint(-1, 1)
                .timestep([cfl](OperatorInvocation const &call) {
                  return call.get(cfl);
                })
                .evaluate_rhs([](OperatorInvocation const &) {
                  if (throw_rhs)
                    throw std::runtime_error("injected plugin exception");
                  ++first_advances;
                  return 0;
                }))
      .task(Task("second").method_of_lines().timestep(
          [](OperatorInvocation const &) { return 7.0; }))
      .parameter(cfl)
      .parameter(selected_field)
      .expose_field("density", density);

  auto &second =
      plugin.add(Component::operator_component<SecondComponent>("test:second"));
  second.provides({Capability::physical_source(selected_field.resource())})
      .task(Task("source")
                .method_of_lines()
                .reads({selected_field.resource()})
                .contributes_source({selected_field.local_source()})
                .timestep([](OperatorInvocation const &) { return 42.0; })
                .evaluate_rhs([](OperatorInvocation const &) {
                  ++second_advances;
                  return 0;
                }));

  auto &integrator =
      plugin.add(Component::integrator_component<IntegratorComponent>(
          "test:integrator",
          [](IntegratorContext const &hierarchy, ScheduleBuilder &schedule) {
            if (hierarchy.max_level() != 1 ||
                hierarchy.refinement_ratio() != 2 || !hierarchy.subcycling()) {
              throw std::invalid_argument("unsupported hierarchy");
            }
            auto const coarse = Timestep::coarse();
            schedule.begin_coarse_step()
                .maybe_regrid(0)
                .zero_flux_register(0)
                .fill_ghosts(0, TimePoint::start)
                .integrate(0, coarse, ExplicitMethod::forward_euler())
                .fill_patch(1, TimePoint::midpoint, true)
                .integrate(1, coarse.refined_by(2),
                           ExplicitMethod::forward_euler())
                .commit_fine_substep(1)
                .reflux(0)
                .average_down(0)
                .diagnostics()
                .steering_safe_point()
                .optional_checkpoint()
                .commit_coarse_step();
          }));
  integrator.provides({Capability::service("SynchronizedAMRHierarchy")});

  auto &diagnostic =
      plugin.add(Component::diagnostic_component<DiagnosticComponent>(
          "test:diagnostic",
          DiagnosticDefinition({"value"}).state(amrex::Real{0.0})));
  diagnostic
      .task(Task("diagnostic")
                .reads({selected_field.resource()})
                .scope(Scope::hierarchy)
                .requires_synchronized_hierarchy()
                .evaluate([](DiagnosticInvocation const &) {
                  return DiagnosticResults{{"value", 1.0}};
                }))
      .parameter(selected_field);
  return plugin;
}

struct NodeCapture {
  std::vector<GraphNode> nodes;
  bool reject = false;
};

int append_node(void *context, GraphNode const *node) {
  auto &capture = *static_cast<NodeCapture *>(context);
  if (capture.reject || node == nullptr)
    return 1;
  capture.nodes.push_back(*node);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  std::string const failure = argc > 1 ? argv[1] : "";
  pyquokka::runtime::RuntimeEnvironment environment(32);
  throw_rhs = failure == "callback_exception";
  std::vector<pyquokka_component_v1> components;
  auto plugin = definition();
  plugin.visit_components([&](pyquokka_component_v1 const &component) {
    components.push_back(component);
  });
  assert(components.size() == 4);

  auto const &component = components[0];
  auto const &contract = *component.contract;
  assert(component.kind == PYQUOKKA_COMPONENT_OPERATOR_V1);
  assert(std::strcmp(component.component_id, "test:first") == 0);
  assert(contract.semantic_type_count == 1);
  assert(contract.field_count == 1);
  assert(std::strcmp(contract.semantic_types[0].id, "density") == 0);
  assert(std::strcmp(contract.semantic_types[0].dimensions,
                     "mass_per_volume") == 0);
  assert(contract.semantic_types[0].centering == PYQUOKKA_CENTERING_CELL_V1);
  assert(contract.semantic_types[0].persistence ==
         PYQUOKKA_PERSISTENCE_CHECKPOINTED_V1);
  assert(std::strcmp(contract.fields[0].semantic_type_id, "density") == 0);
  assert(contract.fields[0].components == 1);
  assert(contract.fields[0].centering == contract.semantic_types[0].centering);
  assert(contract.fields[0].persistence ==
         contract.semantic_types[0].persistence);
  assert(contract.task_count == 2);
  assert(contract.create_authority.size == 0);
  assert(contract.flux_contribute_authority.size == 1);
  assert(std::strcmp(contract.flux_contribute_authority.data[0],
                     "flux:density") == 0);
  assert(contract.source_contribute_authority.size == 0);
  assert(contract.parameter_count == 2);
  assert(contract.exposed_field_count == 1);
  assert(std::strcmp(contract.provides.data[0], "field:density") == 0);
  assert(std::strcmp(contract.provides.data[1], "dt_constraint:density") == 0);
  assert(std::strcmp(contract.requirements.data[0], "field:$field") == 0);
  assert(std::strcmp(contract.tasks[0].reads.data[0], "density") == 0);
  assert(std::strcmp(contract.tasks[0].integration_form, "method_of_lines") ==
         0);
  assert(contract.tasks[0].creates.size == 0);
  assert(std::strcmp(contract.tasks[0].flux_contributions.data[0],
                     "flux:density") == 0);
  assert(contract.tasks[0].source_contributions.size == 0);

  auto const &source_contract = *components[1].contract;
  assert(source_contract.flux_contribute_authority.size == 0);
  assert(source_contract.source_contribute_authority.size == 1);
  assert(std::strcmp(source_contract.source_contribute_authority.data[0],
                     "source:$field") == 0);
  assert(std::strcmp(source_contract.tasks[0].source_contributions.data[0],
                     "source:$field") == 0);

  auto const &first_api =
      *static_cast<pyquokka_operator_api_v1 const *>(component.component_api);
  auto const &second_api = *static_cast<pyquokka_operator_api_v1 const *>(
      components[1].component_api);
  pyquokka_runtime_parameter_value_v1 parameter{};
  parameter.name = "cfl";
  parameter.kind = PYQUOKKA_PARAMETER_INT_V1;
  parameter.integer = 2;
  Parameters parameters{1, &parameter};
  TaskContext context{};

  context.task_id = "shared";
  assert(first_api.dt_constraint({}, context, parameters) == 2.0);
  context.task_id = "source";
  assert(second_api.dt_constraint({}, context, {}) == 42.0);
  context.task_id = "shared";
  assert(first_api.evaluate_rhs({}, {}, {}, context, {}) == 0);
  context.task_id = "source";
  assert(second_api.evaluate_rhs({}, {}, {}, context, {}) == 0);
  assert(first_advances == 1);
  assert(second_advances == 1);

  context.task_id = "second";
  assert(first_api.dt_constraint({}, context, {}) == 7.0);
  if (failure == "unknown_task") {
    context.task_id = "unknown";
    first_api.evaluate_rhs({}, {}, {}, context, {});
  }
  if (failure == "missing_task") {
    context.task_id = nullptr;
    first_api.dt_constraint({}, context, {});
  }
  if (failure == "parameter_kind") {
    parameter.kind = PYQUOKKA_PARAMETER_REAL_VECTOR_V1;
    context.task_id = "shared";
    first_api.dt_constraint({}, context, parameters);
  }
  auto const &integrator_api = *static_cast<pyquokka_integrator_api_v1 const *>(
      components[2].component_api);
  NodeCapture nodes;
  GraphBuilder builder{&nodes, append_node};
  assert(integrator_api.expand(1, 2, 1, &builder) == 0);
  assert(nodes.nodes.size() == 14);
  assert(nodes.nodes[0].kind == PYQUOKKA_NODE_BEGIN_COARSE_STEP_V1);
  assert(nodes.nodes[3].kind == PYQUOKKA_NODE_FILL_GHOSTS_V1);
  assert(nodes.nodes[3].time == PYQUOKKA_TIME_T_V1);
  assert(nodes.nodes[4].kind == PYQUOKKA_NODE_ADVANCE_V1);
  assert(nodes.nodes[4].dt_divisor == 1);
  assert(nodes.nodes[4].stage_index == 0);
  assert(nodes.nodes[4].stage_count == 1);
  assert(nodes.nodes[4].flux_weight == 1.0);
  assert(nodes.nodes[5].kind == PYQUOKKA_NODE_FILL_PATCH_V1);
  assert(nodes.nodes[5].level == 1);
  assert(nodes.nodes[5].time == PYQUOKKA_TIME_HALF_V1);
  assert(nodes.nodes[5].coarse_temporal_interpolation == 1);
  assert(nodes.nodes[6].kind == PYQUOKKA_NODE_ADVANCE_V1);
  assert(nodes.nodes[6].dt_divisor == 2);
  assert(nodes.nodes.back().kind == PYQUOKKA_NODE_COMMIT_COARSE_STEP_V1);
  assert(nodes.nodes.back().level == 0);

  assert(integrator_api.expand(1, 2, 2, &builder) != 0);
  assert(integrator_api.expand(2, 2, 1, &builder) != 0);
  assert(integrator_api.expand(1, 2, 1, nullptr) != 0);
  GraphBuilder incompatible{&nodes, nullptr};
  assert(integrator_api.expand(1, 2, 1, &incompatible) != 0);
  nodes.reject = true;
  assert(integrator_api.expand(1, 2, 1, &builder) != 0);

  auto const &diagnostic_api = *static_cast<pyquokka_diagnostic_api_v1 const *>(
      components[3].component_api);
  assert(diagnostic_api.result_names.size == 1);
  assert(std::strcmp(diagnostic_api.result_names.data[0], "value") == 0);
  assert(diagnostic_api.state_size == sizeof(amrex::Real));
  amrex::Real diagnostic_state = -1.0;
  assert(diagnostic_api.initialize_state({}, &diagnostic_state,
                                         sizeof(diagnostic_state)) == 0);
  assert(diagnostic_state == 0.0);
  if (failure == "diagnostic_state") {
    diagnostic_api.initialize_state({}, &diagnostic_state, 0);
  }

  bool rejected_timestep = false;
  try {
    static_cast<void>(Timestep::coarse().refined_by(0));
  } catch (std::invalid_argument const &) {
    rejected_timestep = true;
  }
  assert(rejected_timestep);
  rejected_timestep = false;
  try {
    auto const large =
        Timestep::coarse().refined_by(std::numeric_limits<int>::max());
    static_cast<void>(large.refined_by(2));
  } catch (std::invalid_argument const &) {
    rejected_timestep = true;
  }
  assert(rejected_timestep);
  if (!failure.empty()) {
    std::cout << "FATAL_CASE_RETURNED" << std::endl;
  }
}
