// ABOUTME: Tests native hierarchy ownership without Python or pybind11.
// ABOUTME: Covers AMR data motion, time slots, validation, and run outcomes.
#include "amr_hierarchy.hpp"
#include "checkpoint.hpp"
#include "execution_runtime.hpp"

#include <pyquokka/plugin_abi.hpp>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Reduce.H>
#include <AMReX_TagBox.H>

#include <cassert>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

amrex::Real timestep(amrex::Real dx, amrex::Real, amrex::Real cfl) {
  return dx * cfl;
}

int advance(pyquokka::RealCellReadView1D const &old_state,
            pyquokka::RealCellWriteView1D const &next_state,
            pyquokka::RealFaceFluxView1D const &face_flux, amrex::Real dx,
            amrex::Real dt, amrex::Real velocity) {
  auto const old = old_state.array();
  auto const next = next_state.array();
  auto const flux = face_flux.array();
  auto const valid = next_state.region();
  auto const faces = face_flux.region();
  amrex::ParallelFor(faces, [=](int i, int j, int k) noexcept {
    flux(i, j, k) = velocity * old(i - 1, j, k);
  });
  amrex::Real const scale = dt / dx;
  amrex::ParallelFor(valid, [=](int i, int j, int k) noexcept {
    next(i, j, k) = old(i, j, k) - scale * (flux(i + 1, j, k) - flux(i, j, k));
  });
  amrex::Gpu::streamSynchronize();
  return 0;
}

pyquokka_advection_api_v1 const test_operator{sizeof(pyquokka_advection_api_v1),
                                              1, &timestep, &advance};

amrex::Real diagnostic_mass(pyquokka::RealCellReadView1D const &values,
                            pyquokka::CellMaskReadView1D const &included,
                            amrex::Real cell_volume) {
  auto const data = values.array();
  auto const mask = included.array();
  amrex::Reducer<amrex::ReduceOpSum, amrex::Real> reducer;
  using Reduction = decltype(reducer)::Result_t;
  reducer.eval(values.region(),
               [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Reduction {
                 return {mask(i, j, k) != 0 ? data(i, j, k) : 0.0};
               });
  return amrex::get<0>(reducer.getResult()) * cell_volume;
}

pyquokka_diagnostic_api_v1 const test_diagnostic{
    sizeof(pyquokka_diagnostic_api_v1), 1, &diagnostic_mass};

pyquokka::runtime::AmrHierarchy make_hierarchy() {
  pyquokka::runtime::AmrHierarchyCallbacks callbacks;
  callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                            amrex::MultiFab &state) { state.setVal(1.0); };
  callbacks.tag_cells = [](int level, amrex::Geometry const &,
                           amrex::TagBoxArray &tags) {
    if (level == 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(16), amrex::IntVect(47)), 0);
    }
  };
  return pyquokka::runtime::AmrHierarchy(
      pyquokka::runtime::AmrHierarchyConfig{0.0, 1.0, 64, 1, 2, 1, true},
      std::move(callbacks));
}

pyquokka::runtime::RunSession
make_session(pyquokka::runtime::AmrHierarchy &hierarchy,
             std::filesystem::path const &checkpoint_root,
             std::uintptr_t operator_api =
                 reinterpret_cast<std::uintptr_t>(&test_operator)) {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  static pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{NodeOp::BeginCoarseStep, -1},
      BoundNode{NodeOp::ZeroFluxRegister, 0},
      BoundNode{NodeOp::FillGhosts, 0},
      BoundNode{NodeOp::Advance, 0, std::nullopt, 1.0},
      BoundNode{NodeOp::FillPatch, 1, 0.0},
      BoundNode{NodeOp::Advance, 1, std::nullopt, 0.5},
      BoundNode{NodeOp::CommitFineSubstep, 1},
      BoundNode{NodeOp::FillPatch, 1, 0.5},
      BoundNode{NodeOp::Advance, 1, std::nullopt, 0.5},
      BoundNode{NodeOp::CommitFineSubstep, 1},
      BoundNode{NodeOp::Reflux, 0},
      BoundNode{NodeOp::AverageDown, 0},
      BoundNode{NodeOp::Diagnostics, -1},
      BoundNode{NodeOp::SteeringSafePoint, -1, std::nullopt, std::nullopt,
                false, std::string("AFTER_COARSE_STEP")},
      BoundNode{NodeOp::OptionalCheckpoint, -1},
      BoundNode{NodeOp::CommitCoarseStep, 0},
  };

  pyquokka::compiler::Value::Array velocity{1.0};
  std::vector<pyquokka::runtime::ParameterBinding> parameters{
      {"operator", "velocity", std::move(velocity), std::nullopt},
      {"operator", "cfl", 0.8, std::string("AFTER_COARSE_STEP")},
      {"diagnostic", "every", 1, std::string("AFTER_COARSE_STEP")},
  };
  pyquokka::runtime::RunCallbacks callbacks;
  callbacks.steering_commands = [](int step, double, std::string_view) {
    if (step == 1) {
      return std::vector<pyquokka::runtime::SteeringCommand>{
          {pyquokka::runtime::SteeringCommandKind::SetParameter, "operator",
           "cfl", 0.4},
          {pyquokka::runtime::SteeringCommandKind::RequestCheckpoint},
      };
    }
    return std::vector<pyquokka::runtime::SteeringCommand>{};
  };
  return pyquokka::runtime::RunSession(
      plan, hierarchy, operator_api,
      reinterpret_cast<std::uintptr_t>(&test_diagnostic), "operator",
      "diagnostic", std::move(parameters), checkpoint_root, "{\"identity\":1}",
      "{\"plan\":1}", "plan-hash", std::move(callbacks));
}

} // namespace

int main(int argc, char **argv) {
  char argument0[] = "pyquokka_execution_runtime_test";
  char argument1[] = "amrex.verbose=0";
  char argument2[] = "tiny_profiler.enabled=0";
  char argument3[] = "amr.max_grid_size=32";
  char argument4[] = "amr.blocking_factor=1";
  char argument5[] = "amr.n_error_buf=0";
  char *arguments[] = {argument0, argument1, argument2, argument3,
                       argument4, argument5, nullptr};
  argc = 6;
  argv = arguments;
  amrex::Initialize(argc, argv);
  {
    auto hierarchy = make_hierarchy();
    hierarchy.initialize_from_scratch(0.0);
    assert(hierarchy.level_count() == 2);
    assert(hierarchy.flux_register() != nullptr);
    assert((hierarchy.fine_coarse_bounds() == std::pair{16, 48}));
    assert(hierarchy.old_state(0).min(0) == 1.0);
    assert(hierarchy.old_state(1).max(0) == 1.0);

    auto *initial_old = &hierarchy.old_state(0);
    auto *initial_new = &hierarchy.new_state(0);
    assert(initial_old != initial_new);
    hierarchy.swap_time_slots(0);
    assert(&hierarchy.old_state(0) == initial_new);
    assert(&hierarchy.new_state(0) == initial_old);
    hierarchy.swap_time_slots(0);

    auto const nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    auto const checkpoint_root =
        std::filesystem::temp_directory_path() /
        ("pyquokka-native-checkpoint-" + std::to_string(nonce));
    auto session = make_session(hierarchy, checkpoint_root);
    double const initial_mass = session.initialize();
    assert(initial_mass == 1.0);
    auto const outcome = session.run(0.0125, 0, 0.0, initial_mass);
    assert(outcome.final_time == 0.0125);
    assert(outcome.coarse_steps == 1);
    assert(outcome.checkpoints.size() == 1);
    assert(std::filesystem::is_regular_file(outcome.checkpoints[0] / "Level_0" /
                                            "CellState_old_H"));
    assert(std::filesystem::is_regular_file(outcome.checkpoints[0] / "Level_1" /
                                            "CellState_old_H"));
    assert(outcome.dt_history.size() == 1);
    assert(outcome.diagnostics.size() == 2);
    assert(outcome.steering_log.size() == 2);
    assert(std::get<double>(session.parameter("operator", "cfl").storage) ==
           0.4);
    assert(hierarchy.old_state(0).min(0) == 1.0);
    assert(hierarchy.old_state(1).max(0) == 1.0);

    hierarchy.old_state(0).setVal(9.0);
    hierarchy.old_state(1).setVal(9.0);
    auto const restored = session.restore_fields(outcome.checkpoints[0]);
    assert(!restored.header_json.empty());
    assert(hierarchy.old_state(0).min(0) == 1.0);
    assert(hierarchy.old_state(1).max(0) == 1.0);

    bool collision_rejected = false;
    try {
      pyquokka::runtime::CheckpointManager checkpoint_manager(
          checkpoint_root, "{\"identity\":1}", "{\"plan\":1}");
      checkpoint_manager.write(1, 0.0125, 1.0, hierarchy,
                               hierarchy.old_state(0), {"[]", ""});
    } catch (pyquokka::runtime::CheckpointExists const &) {
      collision_rejected = true;
    }
    assert(collision_rejected);

    {
      std::ofstream manifest(outcome.checkpoints[0] / "SoftwareManifest.json",
                             std::ios::trunc);
      manifest << "{\"identity\":0}\n";
    }
    hierarchy.old_state(0).setVal(7.0);
    bool identity_rejected = false;
    try {
      pyquokka::runtime::CheckpointManager::restore(
          outcome.checkpoints[0], hierarchy, "{\"identity\":1}",
          "{\"plan\":1}");
    } catch (pyquokka::runtime::CheckpointMismatch const &) {
      identity_rejected = true;
    }
    assert(identity_rejected);
    assert(hierarchy.old_state(0).min(0) == 7.0);

    bool rejected = false;
    try {
      auto invalid = make_session(hierarchy, checkpoint_root, 0);
    } catch (std::invalid_argument const &) {
      rejected = true;
    }
    assert(rejected);
    hierarchy.clear();
    std::filesystem::remove_all(checkpoint_root);
  }
  amrex::Finalize();
}
