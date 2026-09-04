#include <pyquokka/source/v1/plugin.hpp>

namespace {

void expand(pyquokka::plugin::IntegratorContext const &,
            pyquokka::plugin::ScheduleBuilder &schedule) {
  schedule.subcycled_amr(pyquokka::plugin::ExplicitMethod::ssprk2());
}

struct SSPRK2Component;

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Plugin plugin("org.pyquokka.integrator.ssprk2", "0.1.0");
  auto &component = plugin.add(Component::integrator_component<SSPRK2Component>(
      "org.pyquokka.integrator:ssprk2", expand));
  component.provides({Capability::service("SynchronizedAMRHierarchy")});
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
