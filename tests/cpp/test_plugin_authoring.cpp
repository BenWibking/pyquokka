#include <pyquokka/plugin.hpp>

#include <cassert>
#include <cstring>

namespace {

using namespace pyquokka::plugin;

amrex::Real timestep(CellReads, TaskContext, Parameters) { return 1.0; }
int advance(CellReads, CellWrites, FaceFluxes, TaskContext, Parameters) {
  return 0;
}

struct Capture {
  pyquokka_component_v3 component{};
  bool called = false;
};

int capture(void *context, pyquokka_component_v3 const *component) {
  auto &result = *static_cast<Capture *>(context);
  result.component = *component;
  result.called = true;
  return 0;
}

Plugin definition() {
  Plugin plugin;
  auto &component = plugin.add(Component::operator_component(
      "org.pyquokka.test:authoring", {timestep, advance}));
  component
      .semantic(Semantic("density")
                    .dimensions("mass_per_volume")
                    .centering(Centering::cell, "cell_average")
                    .persistence(Persistence::checkpointed)
                    .conservation_role("conserved"))
      .field(Field("density"))
      .owns({"density"})
      .provides({"field:density"})
      .task(Task("AdvanceDensity")
                .reads({"density"})
                .creates({"next:density"})
                .contributes({"flux:density"})
                .footprint(-1, 1)
                .scope(Scope::level))
      .parameter(Parameter::real("cfl", 0.8).mutable_at("AFTER_COARSE_STEP"))
      .expose_field("density", "density");
  return plugin;
}

} // namespace

int main() {
  Capture capture_context;
  pyquokka_plugin_registry_v3 registry = {sizeof(pyquokka_plugin_registry_v3),
                                          3, &capture_context, capture};
  auto plugin = definition();
  assert(plugin.register_with(&registry) == 0);
  assert(capture_context.called);

  auto const &component = capture_context.component;
  assert(component.kind == PYQUOKKA_COMPONENT_OPERATOR_V3);
  assert(std::strcmp(component.component_id, "org.pyquokka.test:authoring") ==
         0);
  assert(component.contract->semantic_count == 1);
  assert(component.contract->field_count == 1);
  assert(component.contract->task_count == 1);
  assert(component.contract->create_authority.size == 1);
  assert(std::strcmp(component.contract->create_authority.data[0],
                     "next:density") == 0);
  assert(component.contract->contribute_authority.size == 1);
  assert(std::strcmp(component.contract->contribute_authority.data[0],
                     "flux:density") == 0);
  assert(component.contract->parameter_count == 1);
  assert(component.contract->exposed_field_count == 1);

  auto const &task = component.contract->tasks[0];
  assert(std::strcmp(task.id, "AdvanceDensity") == 0);
  assert(task.reads.size == 1);
  assert(std::strcmp(task.reads.data[0], "density") == 0);
  assert(task.creates.size == 1);
  assert(task.contributes.size == 1);
  assert(task.footprint_lower == -1);
  assert(task.footprint_upper == 1);

  auto const &api =
      *static_cast<pyquokka_operator_api_v3 const *>(component.component_api);
  assert(api.dt_constraint == timestep);
  assert(api.advance == advance);
}
