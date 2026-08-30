#include <pyquokka/plugin.hpp>

#include <stdexcept>

PYQUOKKA_EMBED_MANIFEST(
    "{\"amrex_version\":\"26.08\",\"backend\":\"CPU\","
    "\"dimension\":" PYQUOKKA_STRINGIFY(
        PYQUOKKA_SPACEDIM) ",\"header_sha256\":\"" PYQUOKKA_SDK_HEADER_SHA256
                           "\",\"manifest_schema\":1,\"plugin_id\":\"org."
                           "pyquokka.integrator\","
                           "\"plugin_version\":\"0.1.0\",\"pyamrex_version\":"
                           "\"26.08\","
                           "\"real_precision\":\"double\",\"sdk_build_id\":"
                           "\"" PYQUOKKA_SDK_BUILD_ID "\"}")

namespace {

void expand(pyquokka::plugin::IntegratorContext const &hierarchy,
            pyquokka::plugin::ScheduleBuilder &schedule) {
  if (hierarchy.max_level() < 0 || hierarchy.max_level() > 2 ||
      hierarchy.refinement_ratio() != 2 || !hierarchy.subcycling()) {
    throw std::invalid_argument("unsupported AMR hierarchy");
  }

  schedule.begin_coarse_step();
  auto append_level = [&](auto const &self, int level,
                          pyquokka::plugin::Timestep timestep) -> void {
    if (level < hierarchy.max_level()) {
      schedule.maybe_regrid(level).zero_flux_register(level);
    }
    if (level == 0) {
      schedule.fill_ghosts(level);
    } else {
      schedule.fill_patch(level);
    }
    schedule.advance(level, timestep);
    if (level < hierarchy.max_level()) {
      for (int substep = 0; substep < hierarchy.refinement_ratio(); ++substep) {
        self(self, level + 1,
             timestep.refined_by(hierarchy.refinement_ratio()));
      }
      schedule.reflux(level).average_down(level);
    }
    if (level > 0) {
      schedule.commit_fine_substep(level);
    }
  };
  append_level(append_level, 0, pyquokka::plugin::Timestep::coarse());
  schedule.diagnostics()
      .steering_safe_point()
      .optional_checkpoint()
      .commit_coarse_step();
}

struct ForwardEulerComponent;

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Plugin plugin;
  auto &component =
      plugin.add(Component::integrator_component<ForwardEulerComponent>(
          "org.pyquokka.integrator:subcycled_forward_euler", expand));
  component.provides({Capability::service("SynchronizedAMRHierarchy")});
  return plugin;
}

} // namespace

PYQUOKKA_PLUGIN(plugin_definition)
