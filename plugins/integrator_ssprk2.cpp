// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <pyquokka/source/v1/plugin.hpp>

namespace {

void expand(pyquokka::plugin::IntegratorContext const &,
            pyquokka::plugin::ScheduleBuilder &schedule) {
  schedule.subcycled_amr(pyquokka::plugin::ExplicitMethod::ssprk2());
}

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Plugin plugin("org.pyquokka.integrator.ssprk2", "0.1.0");
  auto &component = plugin.add(Component::integrator_component(
      "org.pyquokka.integrator:ssprk2", expand));
  component.provides({Capability::service("SynchronizedAMRHierarchy")});
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
