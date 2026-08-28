#include <pyquokka/plugin.hpp>

#include <cassert>
#include <cstring>
#include <vector>

namespace {

using namespace pyquokka::plugin;

struct FirstComponent;
struct SecondComponent;

int first_advances = 0;
int second_advances = 0;

struct Capture {
  std::vector<pyquokka_component_v3> components;
};

int capture(void *context, pyquokka_component_v3 const *component) {
  static_cast<Capture *>(context)->components.push_back(*component);
  return 0;
}

Plugin definition() {
  Semantic density("density");
  density.dimensions("mass_per_volume")
      .centering(Centering::cell, "cell_average")
      .persistence(Persistence::checkpointed)
      .conservation_role("conserved");
  RealParameter cfl("cfl", 0.8);
  cfl.mutable_at("AFTER_COARSE_STEP");
  SemanticParameter selected_field("field", "density");

  Plugin plugin;
  auto &first =
      plugin.add(Component::operator_component<FirstComponent>("test:first"));
  first.semantic(density)
      .field(Field(density))
      .owns({density})
      .provides({Capability::field(density),
                 Capability::explicit_advance(density),
                 Capability::dt_constraint(density), Capability::flux(density)})
      .requirements({Capability::field(selected_field.resource())})
      .task(Task("shared")
                .reads({density})
                .creates({density.next()})
                .contributes({density.flux()})
                .footprint(-1, 1)
                .timestep([cfl](OperatorInvocation const &call) {
                  return call.get(cfl);
                })
                .advance([](OperatorInvocation const &) {
                  ++first_advances;
                  return 0;
                }))
      .task(Task("second").timestep(
          [](OperatorInvocation const &) { return 7.0; }))
      .parameter(cfl)
      .parameter(selected_field)
      .expose_field("density", density);

  auto &second =
      plugin.add(Component::operator_component<SecondComponent>("test:second"));
  second.task(Task("shared")
                  .timestep([](OperatorInvocation const &) { return 42.0; })
                  .advance([](OperatorInvocation const &) {
                    ++second_advances;
                    return 0;
                  }));
  return plugin;
}

} // namespace

int main() {
  Capture capture_context;
  pyquokka_plugin_registry_v3 registry = {sizeof(pyquokka_plugin_registry_v3),
                                          3, &capture_context, capture};
  auto plugin = definition();
  assert(plugin.register_with(&registry) == 0);
  assert(capture_context.components.size() == 2);

  auto const &component = capture_context.components[0];
  auto const &contract = *component.contract;
  assert(component.kind == PYQUOKKA_COMPONENT_OPERATOR_V3);
  assert(std::strcmp(component.component_id, "test:first") == 0);
  assert(contract.semantic_count == 1);
  assert(contract.field_count == 1);
  assert(contract.task_count == 2);
  assert(contract.create_authority.size == 1);
  assert(std::strcmp(contract.create_authority.data[0], "next:density") == 0);
  assert(contract.contribute_authority.size == 1);
  assert(std::strcmp(contract.contribute_authority.data[0], "flux:density") ==
         0);
  assert(contract.parameter_count == 2);
  assert(contract.exposed_field_count == 1);
  assert(std::strcmp(contract.provides.data[0], "field:density") == 0);
  assert(std::strcmp(contract.provides.data[1],
                     "effect:explicit_advance:density") == 0);
  assert(std::strcmp(contract.requirements.data[0], "field:$field") == 0);
  assert(std::strcmp(contract.tasks[0].reads.data[0], "density") == 0);
  assert(std::strcmp(contract.tasks[0].creates.data[0], "next:density") == 0);
  assert(std::strcmp(contract.tasks[0].contributes.data[0], "flux:density") ==
         0);

  auto const &first_api =
      *static_cast<pyquokka_operator_api_v3 const *>(component.component_api);
  auto const &second_api = *static_cast<pyquokka_operator_api_v3 const *>(
      capture_context.components[1].component_api);
  pyquokka_runtime_parameter_value_v3 parameter{};
  parameter.name = "cfl";
  parameter.kind = PYQUOKKA_PARAMETER_INT_V3;
  parameter.integer = 2;
  Parameters parameters{1, &parameter};
  TaskContext context{};

  context.task_id = "shared";
  assert(first_api.dt_constraint({}, context, parameters) == 2.0);
  assert(second_api.dt_constraint({}, context, {}) == 42.0);
  assert(first_api.advance({}, {}, {}, context, {}) == 0);
  assert(second_api.advance({}, {}, {}, context, {}) == 0);
  assert(first_advances == 1);
  assert(second_advances == 1);

  context.task_id = "second";
  assert(first_api.dt_constraint({}, context, {}) == 7.0);
  context.task_id = "unknown";
  assert(first_api.dt_constraint({}, context, {}) < 0.0);
  assert(first_api.advance({}, {}, {}, context, {}) != 0);
  context.task_id = nullptr;
  assert(first_api.dt_constraint({}, context, {}) < 0.0);

  parameter.kind = PYQUOKKA_PARAMETER_REAL_VECTOR_V3;
  context.task_id = "shared";
  assert(first_api.dt_constraint({}, context, parameters) < 0.0);
}
