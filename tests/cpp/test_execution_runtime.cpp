// ABOUTME: Tests native hierarchy ownership without Python or nanobind.
// ABOUTME: Covers AMR data motion, time slots, validation, and run outcomes.
#include "amr_execution.hpp"
#include "amr_hierarchy.hpp"
#include "boundary_ledger.hpp"
#include "checkpoint.hpp"
#include "execution_runtime.hpp"
#include "runtime_environment.hpp"

#include <pyquokka/source/v1/plugin.hpp>

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>
#include <AMReX_TagBox.H>
#include <AMReX_VisMF.H>

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

std::string failure_case;
bool check_mask_reuse = false;
std::vector<amrex::iMultiFab const *> previous_masks;

bool failing_rank() {
  return amrex::ParallelDescriptor::MyProc() ==
         (amrex::ParallelDescriptor::NProcs() > 1 ? 1 : 0);
}

void throwing_error_handler(char const *message) {
  throw std::runtime_error(message);
}

void test_json_parser() {
  auto const parsed =
      pyquokka::compiler::parse_json(R"({"text":"\u0394\ud83d\ude80"})");
  auto const &object =
      std::get<pyquokka::compiler::Value::Object>(parsed.storage);
  assert(std::get<std::string>(object.at("text").storage) ==
         "\xce\x94\xf0\x9f\x9a\x80");
  std::string const deep_json =
      std::string(200, '[') + std::string(200, ']');
  for (std::string_view const invalid :
       {std::string_view(R"({"key":1,"key":2})"),
        std::string_view(R"({"key":1} trailing)"), std::string_view("01"),
        std::string_view("1e999"), std::string_view("\"line\nfeed\""),
        std::string_view(deep_json)}) {
    bool rejected = false;
    try {
      (void)pyquokka::compiler::parse_json(invalid);
    } catch (pyquokka::compiler::GraphFailure const &) {
      rejected = true;
    }
    assert(rejected);
  }
  assert(pyquokka::common::value_matches_kind(
      pyquokka::common::Value(nullptr), "null"));
  assert(pyquokka::common::value_matches_kind(
      pyquokka::common::Value("field@1"), "semantic_type"));
  assert(!pyquokka::common::value_matches_kind(
      pyquokka::common::Value(std::numeric_limits<double>::quiet_NaN()),
      "real"));
  assert(!pyquokka::common::value_matches_kind(
      pyquokka::common::Value(pyquokka::common::Value::Array{
          1.0, std::numeric_limits<double>::infinity()}),
      "real_vector"));
}

template <typename T> std::array<T, AMREX_SPACEDIM> uniform_array(T value) {
  std::array<T, AMREX_SPACEDIM> result{};
  result.fill(value);
  return result;
}

pyquokka::plugin::Component const &test_operator_component() {
  using namespace pyquokka::plugin;
  static Component const component = [] {
    RealParameter cfl("cfl", 0.8);
    RealVectorParameter<1> velocity("velocity", {1.0});
    Component c = Component::operator_component("test:operator");
    c.task(
        Task("advance")
            .method_of_lines()
            .timestep([cfl](OperatorInvocation const &invocation) {
              if (failure_case == "timestep_nan" && failing_rank()) {
                return std::numeric_limits<amrex::Real>::quiet_NaN();
              }
              auto const &context = invocation.context();
              auto const raw_reads = detail::InvocationAccess::raw_reads(invocation);
              if (raw_reads.size() != 1 ||
                  !raw_reads[0].view.ok() ||
                  context.task_id != "advance" || context.level < 0 ||
                  context.time < 0.0) {
                return amrex::Real{-1.0};
              }
              bool unit_periodic_domain = true;
              pyquokka::for_each_axis([&](auto axis_tag) {
                constexpr auto A = axis_tag.value;
                unit_periodic_domain = unit_periodic_domain &&
                                       context.lower_bound.along<A>() == 0.0 &&
                                       context.upper_bound.along<A>() == 1.0 &&
                                       context.periodic.along<A>() == 1;
              });
              if (!unit_periodic_domain) {
                return amrex::Real{-1.0};
              }
              return context.dx.along<pyquokka::Axis::x>() *
                     invocation.get(cfl);
            })
            .evaluate_rhs([velocity](OperatorInvocation const &invocation) {
              if (failing_rank()) {
                if (failure_case == "operator_status") {
                  return 17;
                }
                if (failure_case == "operator_exception") {
                  throw std::runtime_error("injected native operator exception");
                }
              }
              auto const raw_reads = detail::InvocationAccess::raw_reads(invocation);
              auto const raw_fluxes = detail::InvocationAccess::raw_fluxes(invocation);
              auto const raw_sources = detail::InvocationAccess::raw_sources(invocation);
              if (raw_reads.size() != 1 ||
                  raw_fluxes.size() != AMREX_SPACEDIM ||
                  !raw_sources.empty()) {
                return 1;
              }
              auto const &old_state = raw_reads[0].view;
              pyquokka::RealFaceFluxView const *face_flux = nullptr;
              for (auto const &entry : raw_fluxes) {
                if (entry.view.direction() == 0) {
                  face_flux = &entry.view;
                } else {
                  auto const other_flux = entry.view.array();
                  amrex::ParallelFor(
                      entry.view.region(),
                      [=](int i, int j, int k) noexcept {
                        other_flux(i, j, k) = 0.0;
                      });
                }
              }
              if (face_flux == nullptr || !face_flux->ok()) {
                return 1;
              }
              amrex::Real const speed = invocation.get(velocity)[0];
              auto const old = old_state.array();
              auto const flux = face_flux->array();
              auto const faces = face_flux->region();
              amrex::ParallelFor(faces, [=](int i, int j, int k) noexcept {
                flux(i, j, k) = speed * old(i - 1, j, k);
              });
              amrex::Gpu::streamSynchronize();
              return 0;
            }));
    return c;
  }();
  return component;
}

pyquokka::plugin::Component const &source_operator_component() {
  using namespace pyquokka::plugin;
  static Component const component = [] {
    Component c = Component::operator_component("test:source");
    c.task(Task("local_source")
               .method_of_lines()
               .timestep([](OperatorInvocation const &) {
                 return amrex::Real{0.1};
               })
               .evaluate_rhs([](OperatorInvocation const &invocation) {
                 auto const raw_reads = detail::InvocationAccess::raw_reads(invocation);
                 auto const raw_fluxes = detail::InvocationAccess::raw_fluxes(invocation);
                 auto const raw_sources = detail::InvocationAccess::raw_sources(invocation);
                 if (!raw_reads.empty() || !raw_fluxes.empty() ||
                     raw_sources.size() != 1) {
                   return 1;
                 }
                 auto const source = raw_sources[0].view;
                 auto const values = source.array();
                 amrex::ParallelFor(source.region(),
                                    [=](int i, int j, int k) noexcept {
                                      values(i, j, k) = 2.0;
                                    });
                 amrex::Gpu::streamSynchronize();
                 return 0;
               }));
    return c;
  }();
  return component;
}

pyquokka::plugin::Component const &growth_operator_component() {
  using namespace pyquokka::plugin;
  static Component const component = [] {
    Component c = Component::operator_component("test:growth");
    c.task(Task("growth")
               .method_of_lines()
               .timestep([](OperatorInvocation const &) {
                 return amrex::Real{0.1};
               })
               .evaluate_rhs([](OperatorInvocation const &invocation) {
                 auto const raw_reads = detail::InvocationAccess::raw_reads(invocation);
                 auto const raw_fluxes = detail::InvocationAccess::raw_fluxes(invocation);
                 auto const raw_sources = detail::InvocationAccess::raw_sources(invocation);
                 if (raw_reads.size() != 1 || !raw_fluxes.empty() ||
                     raw_sources.size() != 1) {
                   return 1;
                 }
                 auto const input = raw_reads[0].view.array();
                 auto const source = raw_sources[0].view;
                 auto const output = source.array();
                 amrex::ParallelFor(source.region(),
                                    [=](int i, int j, int k) noexcept {
                                      output(i, j, k) = input(i, j, k);
                                    });
                 amrex::Gpu::streamSynchronize();
                 return 0;
               }));
    return c;
  }();
  return component;
}

pyquokka::plugin::Component const &test_diagnostic_component() {
  using namespace pyquokka::plugin;
  static Component const component = [] {
    Component c = Component::diagnostic_component(
        "test:diagnostic",
        DiagnosticDefinition({"mass", "evaluations"}).state(amrex::Real{0.0}));
    c.task(Task("diagnostic")
               .scope(Scope::hierarchy)
               .requires_synchronized_hierarchy()
               .evaluate([](DiagnosticInvocation const &invocation) {
                 if (check_mask_reuse) {
                   std::vector<amrex::iMultiFab const *> current_masks;
                   invocation.for_each_level(
                       [&](DiagnosticLevel const &level) {
                         current_masks.push_back(
                             &detail::DiagnosticAccess::included(level));
                       });
                   if (previous_masks.empty()) {
                     previous_masks = std::move(current_masks);
                   } else {
                     assert(previous_masks == current_masks);
                     previous_masks.clear();
                   }
                 }
                 amrex::Real local_mass = 0.0;
                 invocation.for_each_level([&](DiagnosticLevel const &entry) {
                   auto const values =
                       detail::DiagnosticAccess::scalar_read(entry, "scalar");
                   local_mass +=
                       entry.cell_volume() *
                       entry.reduce_uncovered<amrex::ReduceOpSum>(
                           [=] AMREX_GPU_DEVICE(
                               DiagnosticCell cell) noexcept {
                             return values.at(cell);
                           });
                 });
                 auto const mass = invocation.reduce_sum(local_mass);
                 auto evaluations = invocation.load_state<amrex::Real>();
                 evaluations += 1.0;
                 invocation.store_state(evaluations);
                 return DiagnosticResults{
                     {"mass", mass},
                     {"evaluations",
                      invocation.derived_from(mass, evaluations)}};
               }));
    return c;
  }();
  return component;
}

pyquokka::compiler::InvocationBinding operator_invocation(
    pyquokka::plugin::Component const *component = &test_operator_component()) {
  return {"operator", "advance",
          component,  {{"scalar", "cell_state", 0, 1, 1}},
          {},         {{"scalar", "face_flux", 0, 1, 0}},
          {}};
}

pyquokka::compiler::InvocationBinding diagnostic_invocation(
    pyquokka::plugin::Component const *component =
        &test_diagnostic_component()) {
  return {"diagnostic", "diagnostic", component,
          {{"scalar", "cell_state", 0, 1, 0}},
          {},           {},           {}};
}

void test_local_source_stage_update() {
  pyquokka::runtime::AmrHierarchyCallbacks callbacks;
  callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                            amrex::MultiFab &state) { state.setVal(1.0); };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(8), 0, 2, 1, 0, uniform_array<int>(1)},
      std::move(callbacks));
  hierarchy.initialize_from_scratch(0.0);
  auto const &old_state = hierarchy.old_state(0);
  auto &next_state = hierarchy.new_state(0);
  amrex::MultiFab source(old_state.boxArray(), old_state.DistributionMap(), 1,
                         0);
  source.setVal(0.0);
  amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> flux{};
  amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> const_flux{};
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    flux[direction] = &hierarchy.face_flux(0, direction);
    flux[direction]->setVal(0.0);
    const_flux[direction] = flux[direction];
  }
  pyquokka::compiler::InvocationBinding invocation{
      "source",
      "local_source",
      &source_operator_component(),
      {},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::plugin::TaskContext context{};
  context.task_id = "local_source";
  context.level = 0;
  context.dt = 0.25;
  context.dx = hierarchy.geometry(0).CellSizeArray();
  pyquokka::runtime::invoke_operator(invocation, old_state, flux, source,
                                     context, {});
  pyquokka::runtime::apply_stage_update(old_state, next_state, const_flux,
                                        source, hierarchy.geometry(0),
                                        context.dt);
  assert(next_state.min(0) == 1.5);
  assert(next_state.max(0) == 1.5);
  hierarchy.clear();
}

void test_ssprk2_stage_execution() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
  hierarchy_callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                                      amrex::MultiFab &state) {
    state.setVal(1.0);
  };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(8), 0, 8, 1, 0, uniform_array<int>(1)},
      std::move(hierarchy_callbacks));
  hierarchy.initialize_from_scratch(0.0);

  pyquokka::compiler::InvocationBinding invocation{
      "growth",
      "growth",
      &growth_operator_component(),
      {{"scalar", "cell_state", 0, 1, 0}},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{NodeOp::BeginCoarseStep, -1},
      BoundNode{NodeOp::FillGhosts, 0},
      BoundNode{NodeOp::Advance,
                0,
                0.0,
                1.0,
                false,
                std::nullopt,
                {invocation},
                0,
                2,
                0.0,
                1.0,
                1.0,
                0.5},
      BoundNode{NodeOp::Advance,
                0,
                1.0,
                1.0,
                false,
                std::nullopt,
                {invocation},
                1,
                2,
                0.5,
                0.5,
                0.5,
                0.5},
      BoundNode{NodeOp::CommitCoarseStep, 0},
  };
  pyquokka::runtime::RunCallbacks callbacks;
  callbacks.steering_commands = [](int, double, std::string_view) {
    return std::vector<pyquokka::runtime::SteeringCommand>{};
  };
  pyquokka::runtime::RunSession session(
      plan, hierarchy, std::filesystem::temp_directory_path(),
      pyquokka::compiler::Value::Object{{"identity", 1}},
      pyquokka::compiler::Value::Object{{"plan", 1}}, "ssprk2-test",
      std::move(callbacks));
  session.initialize();
  auto const outcome = session.run(0.1, 0, 0.0);
  assert(outcome.coarse_steps == 1);
  assert(std::abs(hierarchy.old_state(0).min(0) - 1.105) < 1.0e-14);
  assert(std::abs(hierarchy.old_state(0).max(0) - 1.105) < 1.0e-14);
  hierarchy.clear();
}

// Growth (rate u) and a constant source (rate 2) do not commute. The result
// shows the order: growth, constant, stages, constant, growth, each for half a
// step and each on the state the previous one left.
void test_split_sources_are_symmetric() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
  hierarchy_callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                                      amrex::MultiFab &state) {
    state.setVal(1.0);
  };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(8), 0, 8, 1, 0, uniform_array<int>(1)},
      std::move(hierarchy_callbacks));
  hierarchy.initialize_from_scratch(0.0);
  pyquokka::compiler::InvocationBinding const growth{
      "growth",
      "growth",
      &growth_operator_component(),
      {{"scalar", "cell_state", 0, 1, 0}},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::InvocationBinding const constant{
      "source",
      "local_source",
      &source_operator_component(),
      {},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{NodeOp::BeginCoarseStep, -1},
      BoundNode{NodeOp::ApplySplitSources, 0, 0.0, 0.5, false, std::nullopt,
                {growth, constant}},
      BoundNode{NodeOp::FillGhosts, 0},
      BoundNode{NodeOp::Advance, 0, 0.0, 1.0, false, std::nullopt, {growth}, 0,
                1},
      BoundNode{NodeOp::ApplySplitSources, 0, 1.0, 0.5, false, std::nullopt,
                {growth, constant}},
      BoundNode{NodeOp::CommitCoarseStep, 0},
  };
  pyquokka::runtime::RunCallbacks callbacks;
  callbacks.steering_commands = [](int, double, std::string_view) {
    return std::vector<pyquokka::runtime::SteeringCommand>{};
  };
  pyquokka::runtime::RunSession session(
      plan, hierarchy, std::filesystem::temp_directory_path(),
      pyquokka::compiler::Value::Object{{"identity", 1}},
      pyquokka::compiler::Value::Object{{"plan", 1}}, "split-test",
      std::move(callbacks));
  session.initialize();
  auto const outcome = session.run(0.1, 0, 0.0);
  assert(outcome.coarse_steps == 1);
  double const expected = ((1.0 * 1.05 + 0.1) * 1.1 + 0.1) * 1.05;
  assert(std::abs(hierarchy.old_state(0).min(0) - expected) < 1.0e-14);
  assert(std::abs(hierarchy.old_state(0).max(0) - expected) < 1.0e-14);
  hierarchy.clear();
}

// A plan whose only operators are split sources (empty Advance invocations)
// is valid according to schedule validation and must execute via RunSession.
void test_split_source_only_plan_runs() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
  hierarchy_callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                                      amrex::MultiFab &state) {
    state.setVal(1.0);
  };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(8), 0, 8, 1, 0, uniform_array<int>(1)},
      std::move(hierarchy_callbacks));
  hierarchy.initialize_from_scratch(0.0);
  pyquokka::compiler::InvocationBinding const growth{
      "growth",
      "growth",
      &growth_operator_component(),
      {{"scalar", "cell_state", 0, 1, 0}},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::InvocationBinding const constant{
      "source",
      "local_source",
      &source_operator_component(),
      {},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{NodeOp::BeginCoarseStep, -1},
      BoundNode{NodeOp::ApplySplitSources, 0, 0.0, 0.5, false, std::nullopt,
                {growth, constant}},
      BoundNode{NodeOp::FillGhosts, 0},
      BoundNode{NodeOp::Advance, 0, 0.0, 1.0, false, std::nullopt, {}, 0, 1},
      BoundNode{NodeOp::ApplySplitSources, 0, 1.0, 0.5, false, std::nullopt,
                {growth, constant}},
      BoundNode{NodeOp::CommitCoarseStep, 0},
  };
  pyquokka::runtime::RunCallbacks callbacks;
  callbacks.steering_commands = [](int, double, std::string_view) {
    return std::vector<pyquokka::runtime::SteeringCommand>{};
  };
  pyquokka::runtime::RunSession session(
      plan, hierarchy, std::filesystem::temp_directory_path(),
      pyquokka::compiler::Value::Object{{"identity", 1}},
      pyquokka::compiler::Value::Object{{"plan", 1}}, "split-only-test",
      std::move(callbacks));
  session.initialize();
  auto const outcome = session.run(0.1, 0, 0.0);
  assert(outcome.coarse_steps == 1);
  double const expected = (1.0 * 1.05 + 0.1 + 0.1) * 1.05;
  assert(std::abs(hierarchy.old_state(0).min(0) - expected) < 1.0e-14);
  assert(std::abs(hierarchy.old_state(0).max(0) - expected) < 1.0e-14);
  hierarchy.clear();
}

// Exact-flow multiplicative split source: u(t + dt) = u(t) * exp(dt), so its
// rate over dt is u * (exp(dt) - 1) / dt (exact inverse under -dt).
pyquokka::plugin::Component const &exp_growth_operator_component() {
  using namespace pyquokka::plugin;
  static Component const component = [] {
    Component c = Component::operator_component("test:exp_growth");
    c.task(
        Task("exp_growth")
            .split_source()
            .timestep([](OperatorInvocation const &) { return amrex::Real{0.4}; })
            .evaluate_rhs([](OperatorInvocation const &invocation) {
              amrex::Real const dt = invocation.context().dt;
              amrex::Real const factor =
                  dt == 0.0 ? amrex::Real{1.0} : std::expm1(dt) / dt;
              auto const reads =
                  detail::InvocationAccess::raw_reads(invocation);
              auto const sources =
                  detail::InvocationAccess::raw_sources(invocation);
              auto const in = reads[0].view.array();
              auto const out = sources[0].view.array();
              amrex::ParallelFor(
                  sources[0].view.region(),
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    out(i, j, k, 0) = factor * in(i, j, k, 0);
                  });
              return 0;
            }));
    return c;
  }();
  return component;
}

// Two non-commuting split sources (exp_growth then constant) on 2 AMR levels
// with SSP-RK2: both forward (c = 0, ahead = +dt_fine/2) and backward (c = 1,
// ahead = -dt_fine/2, undoing the reversed post-stage kick) coarse-to-fine
// ghost shifts must apply sources in forward order (exp_growth then constant).
void test_split_sources_undo_in_exact_order_on_amr() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  using namespace pyquokka::plugin;
  std::vector<std::pair<double, amrex::Real>> recorded_ghosts;
  Component observer = Component::operator_component("test:ghost_observer");
  observer.task(
      Task("observe")
          .method_of_lines()
          .timestep([](OperatorInvocation const &) { return amrex::Real{0.4}; })
          .evaluate_rhs([&](OperatorInvocation const &invocation) {
            auto const &context = invocation.context();
            if (context.level == 1) {
              auto const reads =
                  detail::InvocationAccess::raw_reads(invocation);
              auto const valid = amrex::grow(reads[0].view.region(), -1);
              if (valid.smallEnd() == amrex::IntVect(8)) {
                amrex::IntVect ghost = valid.smallEnd();
                ghost[0] -= 1;
                recorded_ghosts.emplace_back(
                    context.time, reads[0].view.array()(ghost, 0));
              }
            }
            return 0;
          }));

  pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
  hierarchy_callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                                      amrex::MultiFab &state) {
    state.setVal(1.0);
  };
  hierarchy_callbacks.tag_cells = [](int level, amrex::Geometry const &,
                                     amrex::MultiFab const &,
                                     amrex::TagBoxArray &tags) {
    if (level == 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(4), amrex::IntVect(11)), 0);
    }
  };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(16), 1, 2, 1, 1, uniform_array<int>(1)},
      std::move(hierarchy_callbacks));
  hierarchy.initialize_from_scratch(0.0);

  pyquokka::compiler::InvocationBinding const exp_growth{
      "exp_growth",
      "exp_growth",
      &exp_growth_operator_component(),
      {{"scalar", "cell_state", 0, 1, 0}},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::InvocationBinding const constant{
      "source",
      "local_source",
      &source_operator_component(),
      {},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::InvocationBinding const observe{
      "observer",
      "observe",
      &observer,
      {{"scalar", "cell_state", 0, 1, 1}},
      {},
      {},
      {}};
  pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{.op = NodeOp::BeginCoarseStep, .level = -1},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 0,
                .time_offset = 0.0,
                .dt_scale = 0.5,
                .invocations = {exp_growth, constant}},
      BoundNode{.op = NodeOp::FillGhosts, .level = 0},
      BoundNode{.op = NodeOp::Advance,
                .level = 0,
                .time_offset = 0.0,
                .dt_scale = 1.0,
                .invocations = {observe},
                .stage_index = 0,
                .stage_count = 2,
                .start_weight = 0.0,
                .input_weight = 1.0,
                .rhs_weight = 1.0,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::Advance,
                .level = 0,
                .time_offset = 1.0,
                .dt_scale = 1.0,
                .invocations = {observe},
                .stage_index = 1,
                .stage_count = 2,
                .start_weight = 0.5,
                .input_weight = 0.5,
                .rhs_weight = 0.5,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 0,
                .time_offset = 1.0,
                .dt_scale = 0.5,
                .invocations = {exp_growth, constant}},
      BoundNode{.op = NodeOp::BeginSubcycle, .level = 1, .repeat_count = 2},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 1,
                .time_offset = 0.0,
                .dt_scale = 0.25,
                .invocations = {exp_growth, constant}},
      BoundNode{.op = NodeOp::FillPatch,
                .level = 1,
                .coarse_temporal_interpolation = true},
      BoundNode{.op = NodeOp::Advance,
                .level = 1,
                .time_offset = 0.0,
                .dt_scale = 0.5,
                .invocations = {observe},
                .stage_index = 0,
                .stage_count = 2,
                .start_weight = 0.0,
                .input_weight = 1.0,
                .rhs_weight = 1.0,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::Advance,
                .level = 1,
                .time_offset = 1.0,
                .dt_scale = 0.5,
                .invocations = {observe},
                .stage_index = 1,
                .stage_count = 2,
                .start_weight = 0.5,
                .input_weight = 0.5,
                .rhs_weight = 0.5,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 1,
                .time_offset = 1.0,
                .dt_scale = 0.25,
                .invocations = {exp_growth, constant}},
      BoundNode{.op = NodeOp::CommitFineSubstep, .level = 1},
      BoundNode{.op = NodeOp::EndSubcycle, .level = 1},
      BoundNode{.op = NodeOp::AverageDown, .level = 0},
      BoundNode{.op = NodeOp::CommitCoarseStep, .level = 0},
  };
  pyquokka::runtime::RunCallbacks callbacks;
  callbacks.steering_commands = [](int, double, std::string_view) {
    return std::vector<pyquokka::runtime::SteeringCommand>{};
  };
  pyquokka::runtime::RunSession session(
      plan, hierarchy, std::filesystem::temp_directory_path(),
      pyquokka::compiler::Value::Object{{"identity", 1}},
      pyquokka::compiler::Value::Object{{"plan", 1}}, "split-amr-order-test",
      std::move(callbacks));
  session.initialize();
  auto const outcome = session.run(0.1, 0, 0.0);
  assert(outcome.coarse_steps == 1);
  // Two substeps x two stages on level 1 -> 4 recorded ghosts on the owning rank.
  int recorded_count = static_cast<int>(recorded_ghosts.size());
  amrex::ParallelDescriptor::ReduceIntSum(recorded_count);
  assert(recorded_count == 4);
  if (!recorded_ghosts.empty()) {
    assert(recorded_ghosts.size() == 4);
    double const dt = 0.1;
    double const h_fine = 0.25 * dt;
    // Substep 1, stage 0 (t = 0, ahead = +h_fine): S_1(+h) o S_0(+h) on u = 1.
    double const expected_start = 1.0 * std::exp(h_fine) + 2.0 * h_fine;
    assert(std::abs(recorded_ghosts[0].second - expected_start) < 1.0e-13);
    // Coarse state at t = dt after Start(exp, const) and End(const, exp):
    //   u_coarse(dt) = exp(dt/2) * (1.0 * exp(dt/2) + 2*(dt/2) + 2*(dt/2))
    double const u_coarse_end =
        (std::exp(0.5 * dt) + 2.0 * dt) * std::exp(0.5 * dt);
    // Substep 2, stage 1 (t = dt, ahead = -h_fine): exact inverse of
    // End = exp(+h) o const(+h) is const(-h) o exp(-h), i.e., exp(-h) FIRST.
    // Passing reversed = true would give (u_coarse_end - 2*h_fine) * exp(-h_fine),
    // which differs by ~1.23e-3 here.
    double const expected_end =
        u_coarse_end * std::exp(-h_fine) - 2.0 * h_fine;
    assert(std::abs(recorded_ghosts[3].second - expected_end) < 1.0e-13);
  }
  hierarchy.clear();
}

// In lockstep the second half of a split source acts after averaging down. A
// source that is not linear in the state does not commute with averaging, so
// without another pass covered coarse cells would keep the wrong value. The
// source is du/dt = u^2 with its exact step, on a state that varies from cell to
// cell. Fine cells start as copies of their coarse cell plus a zero-mean
// difference.
void test_lockstep_averages_down_after_split_sources() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  using namespace pyquokka::plugin;
  constexpr double dt = 0.1;
  Component square = Component::operator_component("test:square");
  square.task(
      Task("square")
          .split_source()
          .timestep([](OperatorInvocation const &) { return amrex::Real{dt}; })
          .evaluate_rhs([](OperatorInvocation const &invocation) {
            amrex::Real const step = invocation.context().dt;
            assert(step >= 0.0); // Lockstep never undoes a source.
            auto const reads = detail::InvocationAccess::raw_reads(invocation);
            auto const sources =
                detail::InvocationAccess::raw_sources(invocation);
            auto const in = reads[0].view.array();
            auto const out = sources[0].view.array();
            amrex::ParallelFor(sources[0].view.region(),
                               [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                 amrex::Real const u = in(i, j, k, 0);
                                 out(i, j, k, 0) = u * u / (1.0 - step * u);
                               });
            return 0;
          }));
  auto start_value = [](int level, int i) {
    return level == 0 ? 1.0 : (i % 2 == 0 ? 0.5 : 1.5);
  };
  pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
  hierarchy_callbacks.initialize = [&](int level, amrex::Real,
                                       amrex::Geometry const &,
                                       amrex::MultiFab &state) {
    for (amrex::MFIter it(state); it.isValid(); ++it) {
      auto const out = state.array(it);
      amrex::LoopOnCpu(it.fabbox(), [&](int i, int j, int k) {
        out(i, j, k, 0) = start_value(level, i);
      });
    }
  };
  hierarchy_callbacks.tag_cells = [](int level, amrex::Geometry const &,
                                     amrex::MultiFab const &,
                                     amrex::TagBoxArray &tags) {
    if (level == 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(4), amrex::IntVect(11)), 0);
    }
  };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(16), 1, 2, 1, 1, uniform_array<int>(1)},
      std::move(hierarchy_callbacks));
  hierarchy.initialize_from_scratch(0.0);

  pyquokka::compiler::InvocationBinding const binding{
      "square",
      "square",
      &square,
      {{"scalar", "cell_state", 0, 1, 0}},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  auto kick = [&](int level, double time) {
    return BoundNode{.op = NodeOp::ApplySplitSources,
                     .level = level,
                     .time_offset = time,
                     .dt_scale = 0.5,
                     .invocations = {binding}};
  };
  auto advance = [](int level) {
    return BoundNode{.op = NodeOp::Advance,
                     .level = level,
                     .time_offset = 0.0,
                     .dt_scale = 1.0,
                     .stage_index = 0,
                     .stage_count = 1,
                     .start_weight = 0.0,
                     .input_weight = 1.0,
                     .rhs_weight = 1.0,
                     .flux_weight = 1.0};
  };
  pyquokka::compiler::ExecutionPlan plan;
  plan.mesh.subcycling = false;
  plan.bound_nodes = {
      BoundNode{.op = NodeOp::BeginCoarseStep},
      BoundNode{.op = NodeOp::MaybeRegrid},
      BoundNode{.op = NodeOp::SelectTimestep},
      kick(0, 0.0),
      kick(1, 0.0),
      BoundNode{.op = NodeOp::FillGhosts},
      advance(0),
      BoundNode{.op = NodeOp::FillPatch, .level = 1},
      advance(1),
      BoundNode{.op = NodeOp::CommitFineSubstep, .level = 1},
      BoundNode{.op = NodeOp::AverageDown},
      kick(0, 1.0),
      kick(1, 1.0),
      BoundNode{.op = NodeOp::AverageDown},
      BoundNode{.op = NodeOp::CommitCoarseStep},
  };
  pyquokka::runtime::RunCallbacks callbacks;
  callbacks.steering_commands = [](int, double, std::string_view) {
    return std::vector<pyquokka::runtime::SteeringCommand>{};
  };
  pyquokka::runtime::RunSession session(
      plan, hierarchy, std::filesystem::temp_directory_path(),
      pyquokka::compiler::Value::Object{{"identity", 1}},
      pyquokka::compiler::Value::Object{{"plan", 1}}, "lockstep-average-test",
      std::move(callbacks));
  session.initialize();
  assert(session.run(dt, 0, 0.0).coarse_steps == 1);

  // Both halves together are the exact solution over dt, on every level.
  auto grown = [](double u) { return u / (1.0 - dt * u); };
  double const averaged = 0.5 * (grown(0.5) + grown(1.5));
  assert(std::abs(averaged - grown(1.0)) > 1.0e-3);
  for (int level = 0; level < 2; ++level) {
    auto const &state = hierarchy.old_state(level);
    for (amrex::MFIter it(state); it.isValid(); ++it) {
      auto const values = state.const_array(it);
      amrex::LoopOnCpu(it.validbox(), [&](int i, int j, int k) {
        amrex::Box const covered(amrex::IntVect(4), amrex::IntVect(11));
        double const expected =
            level == 0 && covered.contains(amrex::IntVect(AMREX_D_DECL(i, j, k)))
                ? averaged
                : grown(start_value(level, i));
        assert(std::abs(values(i, j, k, 0) - expected) < 1.0e-13);
      });
    }
  }
  hierarchy.clear();
}

// In lockstep a fine stage at the start of the step reads ghosts from the coarse
// start state, and one at the end reads them from the coarse end state. With
// du/dt = 2 the two differ by 2 dt.
void test_lockstep_ghosts_match_the_stage_time() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  using namespace pyquokka::plugin;
  constexpr double dt = 0.1;
  std::vector<amrex::Real> ghosts;
  Component observer = Component::operator_component("test:lockstep_ghosts");
  observer.task(
      Task("observe")
          .method_of_lines()
          .timestep([](OperatorInvocation const &) { return amrex::Real{dt}; })
          .evaluate_rhs([&](OperatorInvocation const &invocation) {
            auto const reads = detail::InvocationAccess::raw_reads(invocation);
            auto const valid = amrex::grow(reads[0].view.region(), -1);
            if (invocation.context().level == 1 &&
                valid.smallEnd() == amrex::IntVect(8)) {
              amrex::IntVect ghost = valid.smallEnd();
              ghost[0] -= 1;
              ghosts.push_back(reads[0].view.array()(ghost, 0));
            }
            return 0;
          }));
  pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
  hierarchy_callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                                      amrex::MultiFab &state) {
    state.setVal(1.0);
  };
  hierarchy_callbacks.tag_cells = [](int level, amrex::Geometry const &,
                                     amrex::MultiFab const &,
                                     amrex::TagBoxArray &tags) {
    if (level == 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(4), amrex::IntVect(11)), 0);
    }
  };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(16), 1, 2, 1, 1, uniform_array<int>(1)},
      std::move(hierarchy_callbacks));
  hierarchy.initialize_from_scratch(0.0);
  pyquokka::compiler::InvocationBinding const source{
      "source", "local_source", &source_operator_component(), {}, {}, {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::InvocationBinding const observe{
      "observer", "observe", &observer, {{"scalar", "cell_state", 0, 1, 1}},
      {},         {},        {}};
  auto stage = [&](int level, int index) {
    double const weight = index == 0 ? 1.0 : 0.5;
    return BoundNode{.op = NodeOp::Advance,
                     .level = level,
                     .time_offset = static_cast<double>(index),
                     .dt_scale = 1.0,
                     .invocations = {source, observe},
                     .stage_index = index,
                     .stage_count = 2,
                     .start_weight = 1.0 - weight,
                     .input_weight = weight,
                     .rhs_weight = weight,
                     .flux_weight = 0.5};
  };
  pyquokka::compiler::ExecutionPlan plan;
  plan.mesh.subcycling = false;
  plan.bound_nodes = {
      BoundNode{.op = NodeOp::BeginCoarseStep},
      BoundNode{.op = NodeOp::SelectTimestep},
      BoundNode{.op = NodeOp::FillGhosts},
      stage(0, 0),
      stage(0, 1),
      BoundNode{.op = NodeOp::FillPatch, .level = 1},
      stage(1, 0),
      stage(1, 1),
      BoundNode{.op = NodeOp::CommitFineSubstep, .level = 1},
      BoundNode{.op = NodeOp::AverageDown},
      BoundNode{.op = NodeOp::CommitCoarseStep},
  };
  pyquokka::runtime::StepExecutor executor;
  pyquokka::runtime::ParameterStore parameters(plan);
  std::vector<std::int64_t> level_steps(2, 0);
  std::vector<std::int64_t> last_regrid_steps(2, 0);
  executor.execute_coarse_step(plan, hierarchy, parameters, level_steps,
                               last_regrid_steps, dt, 1, dt, {});
  int count = static_cast<int>(ghosts.size());
  amrex::ParallelDescriptor::ReduceIntSum(count);
  assert(count == 2);
  if (!ghosts.empty()) {
    assert(std::abs(ghosts[0] - 1.0) < 1.0e-14);
    assert(std::abs(ghosts[1] - (1.0 + 2.0 * dt)) < 1.0e-14);
  }
  hierarchy.clear();
}

// Regression test for PR #55: when floating-point rounding gives
// (coarse_time + dt/2) + dt/2 > coarse_time + dt on substep 2 stage 1,
// fill_fine_state must snap to coarse new_state rather than extrapolating with
// a negative weight (which turns steep positive states negative).
void test_split_source_fill_fine_state_does_not_extrapolate_at_endpoint() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  using namespace pyquokka::plugin;
  constexpr double start_time = 1.0;
  constexpr double dt = 3.0 * std::numeric_limits<double>::epsilon();
  assert((start_time + 0.5 * dt) + 0.5 * dt > start_time + dt);
  constexpr double high_state = 1.0e4;
  constexpr double low_state = 1.0;

  Component zero_split = Component::operator_component("test:zero_split");
  zero_split.task(
      Task("zero_split")
          .split_source()
          .timestep([](OperatorInvocation const &) { return amrex::Real{dt}; })
          .evaluate_rhs([](OperatorInvocation const &invocation) {
            auto const sources =
                detail::InvocationAccess::raw_sources(invocation);
            auto const out = sources[0].view.array();
            amrex::ParallelFor(
                sources[0].view.region(),
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                  out(i, j, k, 0) = 0.0;
                });
            return 0;
          }));

  std::vector<amrex::Real> recorded_ghosts;
  Component drop_and_observe =
      Component::operator_component("test:drop_and_observe");
  drop_and_observe.task(
      Task("drop_and_observe")
          .method_of_lines()
          .timestep([](OperatorInvocation const &) { return amrex::Real{dt}; })
          .evaluate_rhs([&](OperatorInvocation const &invocation) {
            auto const &context = invocation.context();
            auto const reads = detail::InvocationAccess::raw_reads(invocation);
            auto const sources =
                detail::InvocationAccess::raw_sources(invocation);
            auto const out = sources[0].view.array();
            if (context.level == 0) {
              amrex::Real const rate = -(high_state - low_state) / dt;
              amrex::ParallelFor(
                  sources[0].view.region(),
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    out(i, j, k, 0) = rate;
                  });
            } else {
              auto const valid = amrex::grow(reads[0].view.region(), -1);
              if (valid.smallEnd() == amrex::IntVect(8)) {
                amrex::IntVect ghost = valid.smallEnd();
                ghost[0] -= 1;
                recorded_ghosts.push_back(reads[0].view.array()(ghost, 0));
              }
              amrex::ParallelFor(
                  sources[0].view.region(),
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    out(i, j, k, 0) = 0.0;
                  });
            }
            return 0;
          }));

  pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
  hierarchy_callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                                      amrex::MultiFab &state) {
    state.setVal(high_state);
  };
  hierarchy_callbacks.tag_cells = [](int level, amrex::Geometry const &,
                                     amrex::MultiFab const &,
                                     amrex::TagBoxArray &tags) {
    if (level == 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(4), amrex::IntVect(11)), 0);
    }
  };
  pyquokka::runtime::AmrHierarchy hierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(16), 1, 2, 1, 1, uniform_array<int>(1)},
      std::move(hierarchy_callbacks));
  hierarchy.initialize_from_scratch(start_time);

  pyquokka::compiler::InvocationBinding const split_binding{
      "zero_split",
      "zero_split",
      &zero_split,
      {},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::InvocationBinding const step_binding{
      "drop_and_observe",
      "drop_and_observe",
      &drop_and_observe,
      {{"scalar", "cell_state", 0, 1, 1}},
      {},
      {},
      {{"scalar", "cell_source", 0, 1, 0}}};
  pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{.op = NodeOp::BeginCoarseStep, .level = -1},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 0,
                .time_offset = 0.0,
                .dt_scale = 0.5,
                .invocations = {split_binding}},
      BoundNode{.op = NodeOp::FillGhosts, .level = 0},
      BoundNode{.op = NodeOp::Advance,
                .level = 0,
                .time_offset = 0.0,
                .dt_scale = 1.0,
                .invocations = {step_binding},
                .stage_index = 0,
                .stage_count = 2,
                .start_weight = 0.0,
                .input_weight = 1.0,
                .rhs_weight = 1.0,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::Advance,
                .level = 0,
                .time_offset = 1.0,
                .dt_scale = 1.0,
                .invocations = {step_binding},
                .stage_index = 1,
                .stage_count = 2,
                .start_weight = 0.5,
                .input_weight = 0.5,
                .rhs_weight = 0.5,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 0,
                .time_offset = 1.0,
                .dt_scale = 0.5,
                .invocations = {split_binding}},
      BoundNode{.op = NodeOp::BeginSubcycle, .level = 1, .repeat_count = 2},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 1,
                .time_offset = 0.0,
                .dt_scale = 0.25,
                .invocations = {split_binding}},
      BoundNode{.op = NodeOp::FillPatch,
                .level = 1,
                .coarse_temporal_interpolation = true},
      BoundNode{.op = NodeOp::Advance,
                .level = 1,
                .time_offset = 0.0,
                .dt_scale = 0.5,
                .invocations = {step_binding},
                .stage_index = 0,
                .stage_count = 2,
                .start_weight = 0.0,
                .input_weight = 1.0,
                .rhs_weight = 1.0,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::Advance,
                .level = 1,
                .time_offset = 1.0,
                .dt_scale = 0.5,
                .invocations = {step_binding},
                .stage_index = 1,
                .stage_count = 2,
                .start_weight = 0.5,
                .input_weight = 0.5,
                .rhs_weight = 0.5,
                .flux_weight = 0.5},
      BoundNode{.op = NodeOp::ApplySplitSources,
                .level = 1,
                .time_offset = 1.0,
                .dt_scale = 0.25,
                .invocations = {split_binding}},
      BoundNode{.op = NodeOp::CommitFineSubstep, .level = 1},
      BoundNode{.op = NodeOp::EndSubcycle, .level = 1},
      BoundNode{.op = NodeOp::AverageDown, .level = 0},
      BoundNode{.op = NodeOp::CommitCoarseStep, .level = 0},
  };
  pyquokka::runtime::StepExecutor executor;
  pyquokka::runtime::ParameterStore parameters(plan);
  std::vector<std::int64_t> level_steps(2, 0);
  std::vector<std::int64_t> last_regrid_steps(2, 0);
  pyquokka::runtime::StepCallbacks step_callbacks;
  executor.execute_coarse_step(plan, hierarchy, parameters, level_steps,
                               last_regrid_steps, dt, 1, start_time + dt,
                               step_callbacks);
  int recorded_count = static_cast<int>(recorded_ghosts.size());
  amrex::ParallelDescriptor::ReduceIntSum(recorded_count);
  assert(recorded_count == 4);
  if (!recorded_ghosts.empty()) {
    assert(recorded_ghosts.size() == 4);
    // Unclamped LinComb yields ~ -3332 on substep 2 stage 1; snapping yields
    // exact coarse new_state == low_state (> 0).
    for (amrex::Real const value : recorded_ghosts) {
      assert(std::isfinite(value));
      assert(value >= low_state * 0.99 && value <= high_state * 1.01);
    }
    assert(std::abs(recorded_ghosts[3] - low_state) <= 1.0e-8);
  }
  hierarchy.clear();

  // Direct StepExecutor guards: invalid split-source time_offset and unpaired
  // End node on a single-level plan must abort cleanly.
  if (amrex::ParallelDescriptor::NProcs() == 1) {
    using pyquokka::runtime::FatalError;
    using pyquokka::runtime::FatalErrorPolicy;
    pyquokka::runtime::RuntimeEnvironment raising(
        32, false, FatalErrorPolicy::RaiseWhenSerial);
    auto expect_abort = [](auto &&fn, std::string_view expected) {
      bool caught = false;
      try {
        fn();
      } catch (FatalError const &error) {
        caught = std::string(error.what()).find(expected) != std::string::npos;
      }
      assert(caught);
    };
    pyquokka::runtime::AmrHierarchyCallbacks single_callbacks;
    single_callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                                     amrex::MultiFab &state) {
      state.setVal(1.0);
    };
    pyquokka::runtime::AmrHierarchy single_hierarchy(
        {uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
         uniform_array<int>(8), 0, 2, 1, 1, uniform_array<int>(1)},
        std::move(single_callbacks));
    single_hierarchy.initialize_from_scratch(0.0);
    auto run_plan = [&](std::vector<BoundNode> nodes) {
      pyquokka::compiler::ExecutionPlan bad_plan;
      bad_plan.bound_nodes = std::move(nodes);
      pyquokka::runtime::StepExecutor bad_executor;
      pyquokka::runtime::ParameterStore bad_parameters(bad_plan);
      std::vector<std::int64_t> steps(1, 0);
      std::vector<std::int64_t> regrid_steps(1, 0);
      pyquokka::runtime::StepCallbacks cbs;
      bad_executor.execute_coarse_step(bad_plan, single_hierarchy,
                                       bad_parameters, steps, regrid_steps,
                                       0.1, 1, 0.1, cbs);
    };
    expect_abort(
        [&] {
          run_plan({BoundNode{.op = NodeOp::ApplySplitSources,
                              .level = 0,
                              .time_offset = 0.5,
                              .dt_scale = 0.5,
                              .invocations = {split_binding}}});
        },
        "start or end of a step");
    expect_abort(
        [&] {
          run_plan({BoundNode{.op = NodeOp::Advance,
                              .level = 0,
                              .time_offset = 0.0,
                              .dt_scale = 1.0,
                              .invocations = {},
                              .stage_index = 0,
                              .stage_count = 1,
                              .start_weight = 0.0,
                              .input_weight = 1.0,
                              .rhs_weight = 1.0,
                              .flux_weight = 1.0},
                    BoundNode{.op = NodeOp::ApplySplitSources,
                              .level = 0,
                              .time_offset = 1.0,
                              .dt_scale = 0.5,
                              .invocations = {split_binding}}});
        },
        "no matching start split sources");
    single_hierarchy.clear();
  }
}

// Component n < AMREX_SPACEDIM is the momentum along axis n; the last is a
// scalar. `kinds` holds the lower and upper rule of each axis for a scalar.
using BoundaryKinds = std::array<std::array<int, 2>, AMREX_SPACEDIM>;

amrex::Vector<amrex::BCRec> vector_conditions(BoundaryKinds const &kinds) {
  amrex::Vector<amrex::BCRec> result(AMREX_SPACEDIM + 1);
  for (int n = 0; n < static_cast<int>(result.size()); ++n) {
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      auto const rule = [&](int kind) -> int {
        return kind == amrex::BCType::reflect_even && n == axis
                   ? amrex::BCType::reflect_odd
                   : kind;
      };
      result[n].setLo(axis, rule(kinds[axis][0]));
      result[n].setHi(axis, rule(kinds[axis][1]));
    }
  }
  return result;
}

// Pushes mass toward +x through every face, whatever the state is.
pyquokka::plugin::Component const &pushing_operator_component() {
  using namespace pyquokka::plugin;
  static Component const component = [] {
    Component c = Component::operator_component("test:pushing");
    c.task(
        Task("push")
            .method_of_lines()
            .timestep([](OperatorInvocation const &) { return amrex::Real{0.1}; })
            .evaluate_rhs([](OperatorInvocation const &invocation) {
              auto const fluxes =
                  detail::InvocationAccess::raw_fluxes(invocation);
              for (auto const &entry : fluxes) {
                auto const flux = entry.view;
                auto const values = flux.array();
                int const comps = flux.components();
                bool const is_x = flux.direction() == 0;
                amrex::ParallelFor(
                    flux.region(), [=](int i, int j, int k) noexcept {
                      for (int n = 0; n < comps; ++n) {
                        values(i, j, k, n) =
                            (is_x && n == AMREX_SPACEDIM) ? 1.0 : 0.0;
                      }
                    });
              }
              amrex::Gpu::streamSynchronize();
              return 0;
            }));
    return c;
  }();
  return component;
}

// A whole step with an operator that ignores the boundary. The gas is at rest,
// so both sides of x are closed and only the end cells may change.
void test_step_blocks_inflow_from_any_operator() {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  constexpr int components = AMREX_SPACEDIM + 1;
  constexpr int cells = 8;
  for (int const upper : {static_cast<int>(amrex::BCType::reflect_even),
                          static_cast<int>(amrex::BCType::foextrap)}) {
    pyquokka::runtime::AmrHierarchyCallbacks hierarchy_callbacks;
    hierarchy_callbacks.initialize = [](int, amrex::Real,
                                        amrex::Geometry const &,
                                        amrex::MultiFab &state) {
      state.setVal(0.0);
      state.setVal(1.0, AMREX_SPACEDIM, 1, 0);
    };
    BoundaryKinds kinds{};
    kinds.fill({amrex::BCType::foextrap, upper});
    pyquokka::runtime::AmrHierarchyConfig config{
        uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
        uniform_array<int>(cells), 0, 2, components, 0, uniform_array<int>(0)};
    config.boundary_rules = {
        vector_conditions(kinds), {0}, 0, {AMREX_SPACEDIM}};
    pyquokka::runtime::AmrHierarchy hierarchy(config,
                                              std::move(hierarchy_callbacks));
    hierarchy.initialize_from_scratch(0.0);
    pyquokka::compiler::InvocationBinding const invocation{
        "push", "push", &pushing_operator_component(),
        {},     {},     {{"state", "face_flux", 0, components, 0}},
        {}};
    pyquokka::compiler::ExecutionPlan plan;
    plan.bound_nodes = {
        BoundNode{NodeOp::BeginCoarseStep, -1},
        BoundNode{NodeOp::FillGhosts, 0},
        BoundNode{NodeOp::Advance, 0, std::nullopt, 1.0, false, std::nullopt,
                  {invocation}, 0, 1},
        BoundNode{NodeOp::CommitCoarseStep, 0},
    };
    pyquokka::runtime::RunCallbacks callbacks;
    callbacks.steering_commands = [](int, double, std::string_view) {
      return std::vector<pyquokka::runtime::SteeringCommand>{};
    };
    pyquokka::runtime::RunSession session(
        plan, hierarchy, std::filesystem::temp_directory_path(),
        pyquokka::compiler::Value::Object{{"identity", 1}},
        pyquokka::compiler::Value::Object{{"plan", 1}}, "inflow-test",
        std::move(callbacks));
    session.initialize();
    auto const outcome = session.run(0.0625, 0, 0.0);
    assert(outcome.coarse_steps == 1);
    // dt / dx = 1 / 2, exactly.
    auto const &state = hierarchy.old_state(0);
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const values = state.const_array(iterator);
      for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
        int const i = cell()[0];
        assert(values(cell(), AMREX_SPACEDIM) ==
               (i == 0 ? 0.5 : i == cells - 1 ? 1.5 : 1.0));
      }
    }
    hierarchy.clear();
  }
}

pyquokka::runtime::AmrHierarchy make_hierarchy() {
  pyquokka::runtime::AmrHierarchyCallbacks callbacks;
  callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                            amrex::MultiFab &state) { state.setVal(1.0); };
  callbacks.tag_cells = [](int level, amrex::Geometry const &,
                           amrex::MultiFab const &, amrex::TagBoxArray &tags) {
    if (level == 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(16), amrex::IntVect(47)), 0);
    }
  };
  return pyquokka::runtime::AmrHierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(64), 1, 2, 5, 1, uniform_array<int>(1)},
      std::move(callbacks));
}

amrex::Real linear_profile(amrex::Geometry const &geometry,
                           amrex::IntVect const &cell) {
  amrex::Real value = 1.0;
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    value += static_cast<amrex::Real>(axis + 1) *
             (geometry.ProbLo(axis) +
              (static_cast<amrex::Real>(cell[axis]) + 0.5) *
                  geometry.CellSize(axis));
  }
  return value;
}

pyquokka::runtime::AmrHierarchy make_linear_hierarchy(int ghost_cells) {
  pyquokka::runtime::AmrHierarchyCallbacks callbacks;
  callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &geometry,
                            amrex::MultiFab &state) {
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const values = state.array(iterator);
      for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
        values(cell()) = linear_profile(geometry, cell());
      }
    }
  };
  // Tagging the same region on every level gives the tightest nesting.
  callbacks.tag_cells = [](int, amrex::Geometry const &geometry,
                           amrex::MultiFab const &, amrex::TagBoxArray &tags) {
    auto const quarter = geometry.Domain().length(0) / 4;
    tags.setVal(amrex::TagBox::SET,
                amrex::Box(amrex::IntVect(quarter),
                           amrex::IntVect(3 * quarter - 1)),
                0);
  };
  return pyquokka::runtime::AmrHierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(64), 3, 2, 1, ghost_cells, uniform_array<int>(1)},
      std::move(callbacks));
}

// Conservative-linear interpolation is exact for linear data, so every fine
// ghost has a known value. With only one coarse cell of nesting, as in AMReX's
// default, the slope stencil at level 2 reads unset memory and both checks
// fail. The minimized counterexample is max_level=3 with the region [1/4, 3/4)
// tagged on every level.
void test_fine_ghost_fill_is_properly_nested() {
  for (int ghost_cells = 1; ghost_cells <= 4; ++ghost_cells) {
    auto hierarchy = make_linear_hierarchy(ghost_cells);
    hierarchy.initialize_from_scratch(0.0);
    assert(hierarchy.level_count() == 4);
    for (int pass = 0; pass < 2; ++pass) {
      // Level 1 sits on a fully covered base grid; deeper levels do not.
      for (int level = 1; level < hierarchy.level_count(); ++level) {
        auto const &fine_boxes = hierarchy.box_array(level);
        for (int index = 0; index < static_cast<int>(fine_boxes.size());
             ++index) {
          auto const stencil = amrex::grow(
              amrex::coarsen(amrex::grow(fine_boxes[index], ghost_cells), 2),
              1);
          assert(hierarchy.box_array(level - 1).contains(stencil));
        }

        auto &fine = hierarchy.old_state(level);
        for (amrex::MFIter iterator(fine); iterator.isValid(); ++iterator) {
          auto const values = fine.array(iterator);
          for (amrex::BoxIterator cell(iterator.fabbox()); cell.ok(); ++cell) {
            if (!iterator.validbox().contains(cell())) {
              values(cell()) = std::numeric_limits<amrex::Real>::quiet_NaN();
            }
          }
        }
        pyquokka::runtime::fill_patch_two_levels(
            fine, 0.0, hierarchy.old_state(level - 1), 0.0,
            hierarchy.new_state(level - 1), 1.0, 0.0,
            hierarchy.geometry(level - 1), hierarchy.geometry(level), 2,
            hierarchy.interpolater(), hierarchy.boundary_rules());
        for (amrex::MFIter iterator(fine); iterator.isValid(); ++iterator) {
          auto const values = fine.const_array(iterator);
          for (amrex::BoxIterator cell(iterator.fabbox()); cell.ok(); ++cell) {
            amrex::Real const expected =
                linear_profile(hierarchy.geometry(level), cell());
            assert(std::abs(values(cell()) - expected) < 1.0e-13);
          }
        }
      }
      // Regridding must preserve the same margin.
      hierarchy.regrid_level(0, 0.0);
      assert(hierarchy.level_count() == 4);
    }
    hierarchy.clear();
  }
}

// Deterministic values in [0, 1) that jump from cell to cell.
amrex::Real scattered(amrex::IntVect const &cell, int salt) {
  amrex::Real phase = 12.9898 * salt;
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    phase += (78.233 + 41.17 * axis) * (cell[axis] + 1);
  }
  amrex::Real const value = std::sin(phase) * 43758.5453;
  return value - std::floor(value);
}

// State (rho_1, rho_2, E) with E = thermal + q_1 rho_1 + q_2 rho_2. The first
// regrid creates level 1 from level 0; the second moves it, so its new cells
// come from level 0 and the rest from the old level 1. Returns true if every
// new cell's E - q rho lies within the coarse range of `thermal`. Both regrids
// must conserve in either case.
bool regrids_keep_thermal_energy_bounded(bool use_reference) {
  constexpr amrex::Real q1 = -40.0;
  constexpr amrex::Real q2 = 7.0;
  constexpr amrex::Real thermal_low = 0.5;
  constexpr amrex::Real thermal_high = 1.5;
  int tagged_low = -1;
  pyquokka::runtime::AmrHierarchyCallbacks callbacks;
  callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                            amrex::MultiFab &state) {
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const values = state.array(iterator);
      for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
        amrex::Real const rho1 = 0.1 + 5.0 * scattered(cell(), 1);
        amrex::Real const rho2 = 0.1 + 5.0 * scattered(cell(), 2);
        values(cell(), 0) = rho1;
        values(cell(), 1) = rho2;
        values(cell(), 2) =
            thermal_low +
            (thermal_high - thermal_low) * scattered(cell(), 3) + q1 * rho1 +
            q2 * rho2;
      }
    }
  };
  callbacks.tag_cells = [&](int, amrex::Geometry const &,
                            amrex::MultiFab const &, amrex::TagBoxArray &tags) {
    if (tagged_low >= 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(tagged_low),
                             amrex::IntVect(tagged_low + 15)),
                  0);
    }
  };
  pyquokka::runtime::AmrHierarchyConfig config{
      uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
      uniform_array<int>(64), 1, 2, 3, 2, uniform_array<int>(1)};
  if (use_reference) {
    config.interpolation_references = {{2, 0, {q1, q2}}};
  }
  pyquokka::runtime::AmrHierarchy hierarchy(config, callbacks);
  hierarchy.initialize_from_scratch(0.0);
  assert(hierarchy.level_count() == 1);
  bool bounded = true;
  int checked = 0;
  for (int const low : {16, 24}) {
    tagged_low = low;
    hierarchy.regrid_level(0, 0.0);
    assert(hierarchy.level_count() == 2);
    auto const &fine = hierarchy.old_state(1);
    auto const &coarse = hierarchy.old_state(0);
    for (amrex::MFIter iterator(fine); iterator.isValid(); ++iterator) {
      auto const values = fine.const_array(iterator);
      for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
        ++checked;
        amrex::Real const thermal = values(cell(), 2) -
                                    q1 * values(cell(), 0) -
                                    q2 * values(cell(), 1);
        bounded = bounded && thermal > thermal_low - 1.0e-12 &&
                  thermal < thermal_high + 1.0e-12;
      }
    }
    amrex::MultiFab averaged(coarse.boxArray(), coarse.DistributionMap(), 3, 0);
    amrex::MultiFab::Copy(averaged, coarse, 0, 0, 3, 0);
    pyquokka::runtime::average_down(fine, averaged, hierarchy.geometry(1),
                                    hierarchy.geometry(0), 2);
    amrex::MultiFab::Subtract(averaged, coarse, 0, 0, 3, 0);
    for (int component = 0; component < 3; ++component) {
      assert(averaged.norm0(component) < 1.0e-12);
    }
  }
  amrex::ParallelDescriptor::ReduceIntSum(checked);
  assert(checked > 0);
  int all_bounded = bounded ? 1 : 0;
  amrex::ParallelDescriptor::ReduceIntMin(all_bounded);
  hierarchy.clear();
  return all_bounded != 0;
}

// Level fluxes on two levels against a direct sum, with a fine level that
// covers part of the lower x side.
void test_boundary_ledger_counts_uncovered_faces() {
  constexpr int components = 2;
  amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(15));
  amrex::Array<int, AMREX_SPACEDIM> periodic{};
  amrex::RealBox const bounds(AMREX_D_DECL(0.0, 0.0, 0.0),
                              AMREX_D_DECL(1.0, 1.0, 1.0));
  amrex::Geometry const coarse(domain, bounds, 0, periodic);
  amrex::Geometry const fine(amrex::refine(domain, 2), bounds, 0, periodic);
  amrex::BoxArray coarse_boxes(domain);
  coarse_boxes.maxSize(8);
  // Coarse cells 0..3 in x, and 0..7 across.
  amrex::IntVect corner(15);
  corner[0] = 7;
  amrex::Box const fine_box(amrex::IntVect(0), corner);
  amrex::BoxArray fine_boxes(fine_box);
  fine_boxes.maxSize(8);
  auto const value = [](amrex::IntVect const &face, int axis, int n,
                        int level) {
    return scattered(face, 3 * axis + n + 5 * level + 1) - 0.4;
  };
  pyquokka::runtime::BoundaryLedger ledger(components);
  std::vector<amrex::Real> expected(ledger.totals().size(), 0.0);
  for (int const level : {0, 1}) {
    auto const &geometry = level == 0 ? coarse : fine;
    auto const &boxes = level == 0 ? coarse_boxes : fine_boxes;
    amrex::DistributionMapping const mapping(boxes);
    amrex::MultiFab const state(boxes, mapping, components, 0);
    std::array<amrex::MultiFab, AMREX_SPACEDIM> storage;
    amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> fluxes{};
    amrex::Real const dt = level == 0 ? 0.5 : 0.25;
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      storage[axis].define(
          amrex::convert(boxes, amrex::IntVect::TheDimensionVector(axis)),
          mapping, components, 0);
      fluxes[axis] = &storage[axis];
      for (amrex::MFIter iterator(storage[axis]); iterator.isValid();
           ++iterator) {
        auto const values = storage[axis].array(iterator);
        for (amrex::BoxIterator face(iterator.validbox()); face.ok(); ++face) {
          for (int n = 0; n < components; ++n) {
            values(face(), n) = value(face(), axis, n, level);
          }
        }
      }
      // Every rank visits every cell of the level, so no reduction is needed.
      amrex::Real const area =
          std::pow(geometry.CellSize(0), AMREX_SPACEDIM - 1);
      amrex::Box const region = level == 0 ? domain : fine_box;
      for (amrex::BoxIterator cell(region); cell.ok(); ++cell) {
        if (level == 0 && amrex::coarsen(fine_box, 2).contains(cell())) {
          continue;
        }
        for (int side = 0; side < 2; ++side) {
          int const edge = side == 0 ? geometry.Domain().smallEnd(axis)
                                     : geometry.Domain().bigEnd(axis);
          if (cell()[axis] != edge) {
            continue;
          }
          amrex::IntVect face = cell();
          face[axis] += side;
          for (int n = 0; n < components; ++n) {
            expected[static_cast<std::size_t>(n * 2 * AMREX_SPACEDIM +
                                              2 * axis + side)] +=
                (side == 0 ? -1.0 : 1.0) * dt * area *
                value(face, axis, n, level);
          }
        }
      }
    }
    // Two fine steps to one coarse step would each add their own flux; one is
    // enough here.
    ledger.accumulate(fluxes, state, geometry,
                      level == 0 ? &fine_boxes : nullptr, 2, dt);
  }
  ledger.commit();
  ledger.commit(); // Nothing is pending, so this must not add anything.
  for (int n = 0; n < components; ++n) {
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      for (int side = 0; side < 2; ++side) {
        auto const slot = static_cast<std::size_t>(n * 2 * AMREX_SPACEDIM +
                                                   2 * axis + side);
        assert(std::abs(ledger.outflow(n, axis, side) - expected[slot]) <
               1.0e-13);
        assert(expected[slot] != 0.0);
      }
    }
  }
  ledger.reset();
  assert(ledger.outflow(0, 0, 0) == 0.0);

  // Direct C++ caller guards: invalid inputs must abort without poisoning
  // pending_any_, and non-finite restore totals must be rejected.
  if (amrex::ParallelDescriptor::NProcs() == 1) {
    using pyquokka::runtime::FatalError;
    using pyquokka::runtime::FatalErrorPolicy;
    pyquokka::runtime::RuntimeEnvironment raising(
        32, false, FatalErrorPolicy::RaiseWhenSerial);
    auto expect_abort = [](auto &&fn, std::string_view expected) {
      bool caught = false;
      try {
        fn();
      } catch (FatalError const &error) {
        caught = std::string(error.what()).find(expected) != std::string::npos;
      }
      assert(caught);
    };
    amrex::DistributionMapping const mapping(coarse_boxes);
    amrex::MultiFab const state(coarse_boxes, mapping, components, 0);
    amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM> null_fluxes{};
    expect_abort(
        [&] { ledger.accumulate(null_fluxes, state, coarse, nullptr, 2, 0.5); },
        "valid face fluxes for all components");
    // totals() must still be readable after a rejected accumulate().
    assert(ledger.totals().size() == expected.size());
    expect_abort(
        [&] { ledger.accumulate(null_fluxes, state, coarse, nullptr, 2, -0.1); },
        "finite and non-negative");
    expect_abort(
        [&] {
          ledger.accumulate(null_fluxes, state, coarse, &fine_boxes, 0, 0.5);
        },
        "refinement ratio must be positive");
    std::vector<amrex::Real> bad_totals(expected.size(), 0.0);
    bad_totals[0] = std::numeric_limits<amrex::Real>::quiet_NaN();
    expect_abort([&] { ledger.restore(bad_totals); }, "must be finite");
  }
}

// The boundary rule written as a recursion on the unbounded index space, from
// the interior values alone.
amrex::Real expected_beyond(amrex::Box const &domain, BoundaryKinds const &kinds,
                            std::function<amrex::Real(amrex::IntVect, int)> const
                                &interior,
                            amrex::IntVect cell, int component) {
  for (int axis = AMREX_SPACEDIM - 1; axis >= 0; --axis) {
    int const low = domain.smallEnd(axis);
    int const high = domain.bigEnd(axis);
    if (cell[axis] >= low && cell[axis] <= high) {
      continue;
    }
    bool const below = cell[axis] < low;
    int const kind = kinds[axis][below ? 0 : 1];
    amrex::IntVect source = cell;
    if (kind == amrex::BCType::int_dir) {
      continue;
    }
    source[axis] = below ? low : high;
    if (kind == amrex::BCType::foextrap) {
      amrex::Real const normal =
          expected_beyond(domain, kinds, interior, source, axis);
      if (below ? normal < 0.0 : normal > 0.0) {
        return expected_beyond(domain, kinds, interior, source, component);
      }
    }
    source[axis] = below ? 2 * low - 1 - cell[axis] : 2 * high + 1 - cell[axis];
    amrex::Real const value =
        expected_beyond(domain, kinds, interior, source, component);
    return component == axis ? -value : value;
  }
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    int const cells = domain.length(axis);
    cell[axis] = (cell[axis] % cells + cells) % cells;
  }
  return interior(cell, component);
}

// Every ghost cell of every box, for each mix of periodic, outflow and wall
// axes. Walls must match AMReX's filler, as must outflow when all gas leaves; if
// all gas moves inward, outflow must match AMReX's walls. With scattered
// directions the reference is the recursion above.
void test_physical_boundary_fill() {
  constexpr int foextrap = amrex::BCType::foextrap;
  constexpr int int_dir = amrex::BCType::int_dir;
  constexpr int reflect_even = amrex::BCType::reflect_even;
  enum class Flow { outward, inward, scattered };
  std::array<std::array<int, 2>, 4> const pairs{{{int_dir, int_dir},
                                                 {foextrap, reflect_even},
                                                 {reflect_even, foextrap},
                                                 {foextrap, foextrap}}};
  constexpr int components = AMREX_SPACEDIM + 1;
  constexpr int ghosts = 3;
  constexpr int cells = 12;
  amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(cells - 1));
  // Both outflow branches must occur in the scattered case.
  int blocked = 0;
  int leaving = 0;
  for (int draw = 0; draw < 10; ++draw) {
    Flow const flow = draw == 0   ? Flow::outward
                      : draw == 1 ? Flow::inward
                                  : Flow::scattered;
    int const cases = AMREX_D_TERM(4, *4, *4);
    for (int code = 0; code < cases; ++code) {
      BoundaryKinds kinds{};
      amrex::Array<int, AMREX_SPACEDIM> periodic{};
      int digits = code;
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        kinds[axis] = pairs[static_cast<std::size_t>(digits % 4)];
        digits /= 4;
        periodic[axis] = kinds[axis][0] == int_dir ? 1 : 0;
      }
      auto const interior = [&](amrex::IntVect cell, int n) -> amrex::Real {
        amrex::Real const size = 0.5 + scattered(cell, n + 1);
        if (n == AMREX_SPACEDIM) {
          return size;
        }
        bool positive = scattered(cell, n + 7 * draw) > 0.5;
        if (flow != Flow::scattered) {
          positive = (cell[n] >= cells / 2) == (flow == Flow::outward);
        }
        return positive ? size : -size;
      };
      amrex::Geometry const geometry(
          domain, amrex::RealBox(AMREX_D_DECL(0.0, 0.0, 0.0),
                                 AMREX_D_DECL(1.0, 1.0, 1.0)),
          0, periodic);
      amrex::BoxArray boxes(domain);
      boxes.maxSize(5);
      amrex::MultiFab state(boxes, amrex::DistributionMapping(boxes),
                            components, ghosts);
      state.setVal(std::numeric_limits<amrex::Real>::quiet_NaN());
      for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
        auto const values = state.array(iterator);
        for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
          for (int n = 0; n < components; ++n) {
            values(cell(), n) = interior(cell(), n);
          }
        }
      }
      state.FillBoundary(geometry.periodicity());
      amrex::MultiFab reference(boxes, state.DistributionMap(), components,
                                ghosts);
      amrex::MultiFab::Copy(reference, state, 0, 0, components, ghosts);
      auto reference_kinds = kinds;
      if (flow == Flow::inward) {
        for (auto &pair : reference_kinds) {
          for (auto &kind : pair) {
            kind = kind == foextrap ? reflect_even : kind;
          }
        }
      }
      amrex::PhysBCFunct<amrex::GpuBndryFuncFab<amrex::FabFillNoOp>> amrex_fill(
          geometry, vector_conditions(reference_kinds),
          amrex::GpuBndryFuncFab<amrex::FabFillNoOp>(amrex::FabFillNoOp{}));
      amrex_fill(reference, 0, components, amrex::IntVect(ghosts), 0.0, 0);
      pyquokka::runtime::PhysicalBoundary const boundary(
          geometry, {vector_conditions(kinds), {0}, 0, {AMREX_SPACEDIM}});
      boundary(state, 0, components, amrex::IntVect(ghosts), 0.0, 0);
      for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
        auto const values = state.const_array(iterator);
        auto const filled = reference.const_array(iterator);
        for (amrex::BoxIterator cell(iterator.fabbox()); cell.ok(); ++cell) {
          for (int n = 0; n < components; ++n) {
            assert(values(cell(), n) ==
                   expected_beyond(domain, kinds, interior, cell(), n));
            assert(flow == Flow::scattered ||
                   values(cell(), n) == filled(cell(), n));
          }
          amrex::IntVect inside = cell();
          inside[0] = 0;
          if (flow == Flow::scattered && cell()[0] == -1 &&
              kinds[0][0] == foextrap && domain.contains(inside)) {
            (interior(inside, 0) < 0.0 ? leaving : blocked) += 1;
          }
        }
      }
    }
  }
  amrex::ParallelDescriptor::ReduceIntSum(leaving);
  amrex::ParallelDescriptor::ReduceIntSum(blocked);
  assert(leaving > 0 && blocked > 0);
}

// The runtime, not the operator, decides what crosses a boundary: arbitrary
// fluxes must come out exactly zero where the rules say so, and otherwise be
// untouched.
void test_boundary_fluxes_are_exact() {
  constexpr int foextrap = amrex::BCType::foextrap;
  constexpr int reflect_even = amrex::BCType::reflect_even;
  constexpr int components = AMREX_SPACEDIM + 1;
  constexpr int mass = AMREX_SPACEDIM;
  amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(11));
  amrex::Array<int, AMREX_SPACEDIM> periodic{};
  amrex::Geometry const geometry(
      domain, amrex::RealBox(AMREX_D_DECL(0.0, 0.0, 0.0),
                             AMREX_D_DECL(1.0, 1.0, 1.0)),
      0, periodic);
  for (auto const &pair : {std::array{foextrap, reflect_even},
                           std::array{reflect_even, foextrap},
                           std::array{foextrap, foextrap}}) {
    BoundaryKinds kinds{};
    kinds.fill(pair);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(5);
    amrex::DistributionMapping const mapping(boxes);
    // No ghost cells: only interior data may decide.
    amrex::MultiFab state(boxes, mapping, components, 0);
    std::array<amrex::MultiFab, AMREX_SPACEDIM> storage;
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> fluxes{};
    auto const momentum = [](amrex::IntVect const &cell, int axis) {
      // Exactly at rest in some cells; those faces are closed too.
      amrex::Real const value = scattered(cell, axis + 1);
      return value < 0.2 ? 0.0 : value - 0.6;
    };
    auto const raw = [](amrex::IntVect const &face, int axis, int n) {
      return scattered(face, 10 * axis + n + 20) - 0.5;
    };
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      storage[axis].define(
          amrex::convert(boxes, amrex::IntVect::TheDimensionVector(axis)),
          mapping, components, 0);
      fluxes[axis] = &storage[axis];
      for (amrex::MFIter iterator(storage[axis]); iterator.isValid();
           ++iterator) {
        auto const values = storage[axis].array(iterator);
        for (amrex::BoxIterator face(iterator.validbox()); face.ok(); ++face) {
          for (int n = 0; n < components; ++n) {
            values(face(), n) = raw(face(), axis, n);
          }
        }
      }
    }
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const values = state.array(iterator);
      for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
        for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
          values(cell(), axis) = momentum(cell(), axis);
        }
        values(cell(), mass) = 1.0;
      }
    }
    pyquokka::runtime::PhysicalBoundary(
        geometry, {vector_conditions(kinds), {0}, 0, {mass}})
        .limit_fluxes(state, fluxes);
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      for (amrex::MFIter iterator(storage[axis]); iterator.isValid();
           ++iterator) {
        auto const values = storage[axis].const_array(iterator);
        for (amrex::BoxIterator face(iterator.validbox()); face.ok(); ++face) {
          int const side = face()[axis] == 0 ? -1 : face()[axis] == 12 ? 1 : 0;
          amrex::IntVect inside = face();
          inside[axis] -= side > 0 ? 1 : 0;
          bool const open = side != 0 && pair[side > 0 ? 1 : 0] == foextrap &&
                            side * momentum(inside, axis) > 0.0;
          for (int n = 0; n < components; ++n) {
            amrex::Real const before = raw(face(), axis, n);
            amrex::Real const after = values(face(), n);
            if (side != 0 && n == mass) {
              assert(side * after >= 0.0);
            }
            bool const zero = side != 0 && (open ? n == mass && side * before < 0.0
                                                 : n != axis);
            assert(after == (zero ? 0.0 : before));
          }
        }
      }
    }

    // Non-finite fluxes (NaN, +Inf, -Inf) emitted by an operator must never be
    // masked into 0.0 by limit_fluxes on either open outflow or wall / closed
    // outflow faces.
    for (amrex::Real const bad :
         {std::numeric_limits<amrex::Real>::quiet_NaN(),
          std::numeric_limits<amrex::Real>::infinity(),
          -std::numeric_limits<amrex::Real>::infinity()}) {
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        storage[axis].setVal(bad);
      }
      pyquokka::runtime::PhysicalBoundary(
          geometry, {vector_conditions(kinds), {0}, 0, {mass}})
          .limit_fluxes(state, fluxes);
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        for (amrex::MFIter iterator(storage[axis]); iterator.isValid();
             ++iterator) {
          auto const values = storage[axis].const_array(iterator);
          for (amrex::BoxIterator face(iterator.validbox()); face.ok();
               ++face) {
            for (int n = 0; n < components; ++n) {
              if (std::isnan(bad)) {
                assert(std::isnan(values(face(), n)));
              } else {
                assert(values(face(), n) == bad);
              }
            }
          }
        }
      }
    }
  }

  // Direct C++ caller guards: protruding validbox with ghosts==0 (as in AMReX's
  // mf_crse_patch) must still check protrusion against domain length, and
  // out-of-range vector/mass indices or flux component counts must abort.
  if (amrex::ParallelDescriptor::NProcs() == 1) {
    using pyquokka::runtime::FatalError;
    using pyquokka::runtime::FatalErrorPolicy;
    pyquokka::runtime::RuntimeEnvironment raising(
        32, false, FatalErrorPolicy::RaiseWhenSerial);
    auto expect_abort = [](auto &&fn, std::string_view expected) {
      bool caught = false;
      try {
        fn();
      } catch (FatalError const &error) {
        caught = std::string(error.what()).find(expected) != std::string::npos;
      }
      assert(caught);
    };
    BoundaryKinds wall_kinds{};
    wall_kinds.fill({amrex::BCType::reflect_even, amrex::BCType::reflect_even});
    auto const conditions = vector_conditions(wall_kinds);

    // 1-cell domain with a box protruding 2 cells beyond it and ghosts == 0.
    amrex::Box const narrow_domain(amrex::IntVect(0), amrex::IntVect(0));
    amrex::RealBox const bounds(AMREX_D_DECL(0.0, 0.0, 0.0),
                                AMREX_D_DECL(1.0, 1.0, 1.0));
    amrex::Geometry const narrow_geometry(narrow_domain, bounds, 0,
                                          uniform_array<int>(0));
    amrex::BoxArray const protruding(amrex::Box(amrex::IntVect(-2), amrex::IntVect(2)));
    amrex::DistributionMapping const narrow_dmap(protruding);
    amrex::MultiFab protruding_state(protruding, narrow_dmap, components, 0);
    protruding_state.setVal(1.0);
    expect_abort(
        [&] {
          pyquokka::runtime::PhysicalBoundary(
              narrow_geometry, {conditions, {0}, 0, {mass}})
              (protruding_state, 0, components, amrex::IntVect(0), 0.0, 0);
        },
        "at least as many cells as ghosts");

    // Out-of-range vector slice in operator().
    amrex::Box const guard_domain(amrex::IntVect(0), amrex::IntVect(5));
    amrex::Geometry const guard_geometry(guard_domain, bounds, 0,
                                         uniform_array<int>(0));
    amrex::BoxArray const boxes(guard_domain);
    amrex::DistributionMapping const dmap(boxes);
    amrex::MultiFab state(boxes, dmap, components, 1);
    state.setVal(1.0);
    expect_abort(
        [&] {
          pyquokka::runtime::PhysicalBoundary(
              guard_geometry, {conditions, {-1}, 0, {mass}})
              (state, 0, components, amrex::IntVect(1), 0.0, 0);
        },
        "vector slice is out of range");

    // Out-of-range vector/mass indices and wrong flux component count in limit_fluxes.
    std::array<amrex::MultiFab, AMREX_SPACEDIM> flux_ok;
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> fluxes{};
    for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
      flux_ok[axis].define(
          amrex::convert(boxes, amrex::IntVect::TheDimensionVector(axis)), dmap,
          components, 0);
      flux_ok[axis].setVal(1.0);
      fluxes[axis] = &flux_ok[axis];
    }
    expect_abort(
        [&] {
          pyquokka::runtime::PhysicalBoundary(
              guard_geometry, {conditions, {components}, 0, {mass}})
              .limit_fluxes(state, fluxes);
        },
        "vector slice is out of range");
    expect_abort(
        [&] {
          pyquokka::runtime::PhysicalBoundary(
              guard_geometry, {conditions, {0}, 0, {-1}})
              .limit_fluxes(state, fluxes);
        },
        "mass component is out of range");
    amrex::MultiFab short_flux(
        amrex::convert(boxes, amrex::IntVect::TheDimensionVector(0)), dmap,
        components - 1, 0);
    fluxes[0] = &short_flux;
    expect_abort(
        [&] {
          pyquokka::runtime::PhysicalBoundary(
              guard_geometry, {conditions, {0}, 0, {mass}})
              .limit_fluxes(state, fluxes);
        },
        "valid face fluxes for all components");
  }
}

// New and moved fine levels beside walls and outflow boundaries: constant data
// must survive every coarse-to-fine path, and no fine ghost cell may stay unset.
void test_fine_levels_touch_physical_boundaries() {
  int tagged_low = -1;
  pyquokka::runtime::AmrHierarchyCallbacks callbacks;
  callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                            amrex::MultiFab &state) {
    state.setVal(std::numeric_limits<amrex::Real>::quiet_NaN());
    state.setVal(0.0, 0, AMREX_SPACEDIM, 0);
    state.setVal(2.0, AMREX_SPACEDIM, 1, 0);
  };
  callbacks.tag_cells = [&](int, amrex::Geometry const &,
                            amrex::MultiFab const &, amrex::TagBoxArray &tags) {
    if (tagged_low >= 0) {
      tags.setVal(amrex::TagBox::SET,
                  amrex::Box(amrex::IntVect(tagged_low),
                             amrex::IntVect(tagged_low + 15)),
                  0);
    }
  };
  pyquokka::runtime::AmrHierarchyConfig config{
      uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
      uniform_array<int>(32), 1, 2, AMREX_SPACEDIM + 1, 2, uniform_array<int>(0)};
  BoundaryKinds kinds{};
  kinds.fill({amrex::BCType::reflect_even, amrex::BCType::foextrap});
  config.boundary_rules = {vector_conditions(kinds), {0}, 0, {AMREX_SPACEDIM}};
  pyquokka::runtime::AmrHierarchy hierarchy(config, callbacks);
  hierarchy.initialize_from_scratch(0.0);
  assert(hierarchy.level_count() == 1);
  hierarchy.copy_old_to_new(0);
  for (int const low : {0, 8, 16}) {
    tagged_low = low;
    hierarchy.regrid_level(0, 0.0);
    assert(hierarchy.level_count() == 2);
    auto &fine = hierarchy.old_state(1);
    assert(!fine.contains_nan(0, AMREX_SPACEDIM + 1, 0));
    fine.setBndry(std::numeric_limits<amrex::Real>::quiet_NaN());
    pyquokka::runtime::fill_patch_two_levels(
        fine, 0.0, hierarchy.old_state(0), 0.0, hierarchy.new_state(0), 1.0,
        0.0, hierarchy.geometry(0), hierarchy.geometry(1), 2,
        hierarchy.interpolater(), hierarchy.boundary_rules());
    assert(!fine.contains_nan(0, AMREX_SPACEDIM + 1, 2));
    assert(fine.min(AMREX_SPACEDIM, 2) == 2.0 && fine.max(AMREX_SPACEDIM, 2) == 2.0);
  }
  hierarchy.clear();
}

void test_regrid_interpolates_relative_to_carriers() {
  assert(regrids_keep_thermal_energy_bounded(true));
  // The same data must break the stock interpolater, or it tests nothing.
  assert(!regrids_keep_thermal_energy_bounded(false));

  // Verify FillPatch ghost-cell interpolation across coarse-fine boundaries
  // keeps thermal energy admissible (and that stock interpolation breaks it).
  auto fill_patch_bounded = [](bool use_reference) {
    constexpr amrex::Real q1 = -40.0;
    constexpr amrex::Real q2 = 7.0;
    constexpr amrex::Real thermal_low = 0.5;
    constexpr amrex::Real thermal_high = 1.5;
    pyquokka::runtime::AmrHierarchyCallbacks callbacks;
    callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &,
                              amrex::MultiFab &state) {
      for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
        auto const values = state.array(iterator);
        for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
          amrex::Real const rho1 = 0.1 + 5.0 * scattered(cell(), 1);
          amrex::Real const rho2 = 0.1 + 5.0 * scattered(cell(), 2);
          values(cell(), 0) = rho1;
          values(cell(), 1) = rho2;
          values(cell(), 2) =
              thermal_low +
              (thermal_high - thermal_low) * scattered(cell(), 3) + q1 * rho1 +
              q2 * rho2;
        }
      }
    };
    callbacks.tag_cells = [](int level, amrex::Geometry const &,
                             amrex::MultiFab const &,
                             amrex::TagBoxArray &tags) {
      if (level == 0) {
        tags.setVal(amrex::TagBox::SET,
                    amrex::Box(amrex::IntVect(16), amrex::IntVect(31)), 0);
      }
    };
    pyquokka::runtime::AmrHierarchyConfig config{
        uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
        uniform_array<int>(64), 1, 2, 3, 2, uniform_array<int>(1)};
    if (use_reference) {
      config.interpolation_references = {{2, 0, {q1, q2}}};
    }
    pyquokka::runtime::AmrHierarchy hierarchy(config, callbacks);
    hierarchy.initialize_from_scratch(0.0);
    assert(hierarchy.level_count() == 2);
    auto &fine = hierarchy.old_state(1);
    auto &coarse = hierarchy.old_state(0);
    for (amrex::MFIter iterator(fine); iterator.isValid(); ++iterator) {
      auto const values = fine.array(iterator);
      for (amrex::BoxIterator cell(iterator.fabbox()); cell.ok(); ++cell) {
        if (!iterator.validbox().contains(cell())) {
          for (int c = 0; c < 3; ++c) {
            values(cell(), c) = std::numeric_limits<amrex::Real>::quiet_NaN();
          }
        }
      }
    }
    pyquokka::runtime::fill_patch_two_levels(
        fine, 0.0, coarse, 0.0, coarse, 1.0, 0.0, hierarchy.geometry(0),
        hierarchy.geometry(1), 2, hierarchy.interpolater(),
        hierarchy.boundary_rules());
    bool bounded = true;
    int checked_ghosts = 0;
    for (amrex::MFIter iterator(fine); iterator.isValid(); ++iterator) {
      auto const values = fine.const_array(iterator);
      for (amrex::BoxIterator cell(iterator.fabbox()); cell.ok(); ++cell) {
        if (!iterator.validbox().contains(cell())) {
          ++checked_ghosts;
          amrex::Real const thermal = values(cell(), 2) -
                                      q1 * values(cell(), 0) -
                                      q2 * values(cell(), 1);
          bounded = bounded && std::isfinite(thermal) &&
                    thermal > thermal_low - 1.0e-12 &&
                    thermal < thermal_high + 1.0e-12;
        }
      }
    }
    amrex::ParallelDescriptor::ReduceIntSum(checked_ghosts);
    assert(checked_ghosts > 0);
    int all_bounded = bounded ? 1 : 0;
    amrex::ParallelDescriptor::ReduceIntMin(all_bounded);
    hierarchy.clear();
    return all_bounded != 0;
  };
  assert(fill_patch_bounded(true));
  assert(!fill_patch_bounded(false));

  // Shift invariance: adding q1 * rho1 + q2 * rho2 to component 2 leaves the
  // reconstructed thermal energy invariant on both regridded and ghost cells.
  {
    auto run_shifted = [](amrex::Real q1, amrex::Real q2, bool use_ref) {
      pyquokka::runtime::AmrHierarchyCallbacks callbacks;
      callbacks.initialize = [=](int, amrex::Real, amrex::Geometry const &,
                                 amrex::MultiFab &state) {
        for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
          auto const values = state.array(iterator);
          for (amrex::BoxIterator cell(iterator.validbox()); cell.ok();
               ++cell) {
            amrex::Real const rho1 = 0.1 + 5.0 * scattered(cell(), 1);
            amrex::Real const rho2 = 0.1 + 5.0 * scattered(cell(), 2);
            amrex::Real const thermal = 0.5 + scattered(cell(), 3);
            values(cell(), 0) = rho1;
            values(cell(), 1) = rho2;
            values(cell(), 2) = thermal + q1 * rho1 + q2 * rho2;
          }
        }
      };
      int tagged_low = -1;
      callbacks.tag_cells = [&](int level, amrex::Geometry const &,
                                amrex::MultiFab const &,
                                amrex::TagBoxArray &tags) {
        if (level == 0 && tagged_low >= 0) {
          tags.setVal(amrex::TagBox::SET,
                      amrex::Box(amrex::IntVect(tagged_low),
                                 amrex::IntVect(tagged_low + 15)),
                      0);
        }
      };
      pyquokka::runtime::AmrHierarchyConfig config{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(64), 1, 2, 3, 2, uniform_array<int>(1)};
      if (use_ref) {
        config.interpolation_references = {{2, 0, {q1, q2}}};
      }
      pyquokka::runtime::AmrHierarchy hierarchy(config, callbacks);
      hierarchy.initialize_from_scratch(0.0);
      assert(hierarchy.level_count() == 1);
      tagged_low = 16;
      hierarchy.regrid_level(0, 0.0);
      assert(hierarchy.level_count() == 2);
      auto &fine = hierarchy.old_state(1);
      auto &coarse = hierarchy.old_state(0);
      pyquokka::runtime::fill_patch_two_levels(
          fine, 0.0, coarse, 0.0, coarse, 1.0, 0.0, hierarchy.geometry(0),
          hierarchy.geometry(1), 2, hierarchy.interpolater(),
          hierarchy.boundary_rules());
      std::vector<amrex::Real> thermals;
      for (amrex::MFIter iterator(fine); iterator.isValid(); ++iterator) {
        auto const values = fine.const_array(iterator);
        for (amrex::BoxIterator cell(iterator.fabbox()); cell.ok(); ++cell) {
          thermals.push_back(values(cell(), 2) - q1 * values(cell(), 0) -
                             q2 * values(cell(), 1));
        }
      }
      hierarchy.clear();
      return thermals;
    };
    constexpr amrex::Real big_q1 = -1.0e5;
    constexpr amrex::Real big_q2 = 3.0e5;
    auto const base = run_shifted(0.0, 0.0, false);
    auto const shifted = run_shifted(big_q1, big_q2, true);
    assert(base.size() == shifted.size());
    int total_cells = static_cast<int>(base.size());
    amrex::ParallelDescriptor::ReduceIntSum(total_cells);
    assert(total_cells > 0);
    for (std::size_t i = 0; i < base.size(); ++i) {
      assert(std::abs(shifted[i] - base[i]) < 1.0e-8);
    }
  }

  // Linear-data exactness: smooth linear (rho1, rho2, thermal) with large
  // carrier offsets is reconstructed exactly on both regridded and ghost cells.
  {
    constexpr amrex::Real q1 = -5.0e4;
    constexpr amrex::Real q2 = 2.0e4;
    auto expected_rho1 = [](amrex::Geometry const &g, amrex::IntVect const &c) {
      return 1.0 + 0.7 * linear_profile(g, c);
    };
    auto expected_rho2 = [](amrex::Geometry const &g, amrex::IntVect const &c) {
      return 2.5 - 0.4 * linear_profile(g, c);
    };
    auto expected_thermal = [](amrex::Geometry const &g,
                               amrex::IntVect const &c) {
      return 0.8 + 0.3 * linear_profile(g, c);
    };
    int tagged_low = -1;
    pyquokka::runtime::AmrHierarchyCallbacks callbacks;
    callbacks.initialize = [=](int, amrex::Real,
                               amrex::Geometry const &geometry,
                               amrex::MultiFab &state) {
      for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
        auto const values = state.array(iterator);
        for (amrex::BoxIterator cell(iterator.validbox()); cell.ok(); ++cell) {
          amrex::Real const r1 = expected_rho1(geometry, cell());
          amrex::Real const r2 = expected_rho2(geometry, cell());
          amrex::Real const th = expected_thermal(geometry, cell());
          values(cell(), 0) = r1;
          values(cell(), 1) = r2;
          values(cell(), 2) = th + q1 * r1 + q2 * r2;
        }
      }
    };
    callbacks.tag_cells = [&](int level, amrex::Geometry const &,
                              amrex::MultiFab const &,
                              amrex::TagBoxArray &tags) {
      if (level == 0 && tagged_low >= 0) {
        tags.setVal(amrex::TagBox::SET,
                    amrex::Box(amrex::IntVect(tagged_low),
                               amrex::IntVect(tagged_low + 15)),
                    0);
      }
    };
    pyquokka::runtime::AmrHierarchyConfig config{
        uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
        uniform_array<int>(64), 1, 2, 3, 2, uniform_array<int>(1)};
    config.interpolation_references = {{2, 0, {q1, q2}}};
    pyquokka::runtime::AmrHierarchy hierarchy(config, callbacks);
    hierarchy.initialize_from_scratch(0.0);
    tagged_low = 16;
    hierarchy.regrid_level(0, 0.0);
    assert(hierarchy.level_count() == 2);
    auto &fine = hierarchy.old_state(1);
    auto &coarse = hierarchy.old_state(0);
    pyquokka::runtime::fill_patch_two_levels(
        fine, 0.0, coarse, 0.0, coarse, 1.0, 0.0, hierarchy.geometry(0),
        hierarchy.geometry(1), 2, hierarchy.interpolater(),
        hierarchy.boundary_rules());
    for (amrex::MFIter iterator(fine); iterator.isValid(); ++iterator) {
      auto const values = fine.const_array(iterator);
      for (amrex::BoxIterator cell(iterator.fabbox()); cell.ok(); ++cell) {
        amrex::Real const r1 = expected_rho1(hierarchy.geometry(1), cell());
        amrex::Real const r2 = expected_rho2(hierarchy.geometry(1), cell());
        amrex::Real const th = expected_thermal(hierarchy.geometry(1), cell());
        amrex::Real const got_th = values(cell(), 2) - q1 * values(cell(), 0) -
                                   q2 * values(cell(), 1);
        assert(std::abs(values(cell(), 0) - r1) < 1.0e-12);
        assert(std::abs(values(cell(), 1) - r2) < 1.0e-12);
        assert(std::abs(got_th - th) < 1.0e-8);
      }
    }
    hierarchy.clear();
  }

  // End-to-end compiler -> ExecutionPlan -> InterpolationReference wiring.
  {
    using namespace pyquokka::compiler;
    CompileInput input;
    input.dimension = PYQUOKKA_SPACEDIM;
    input.mesh.dimension = PYQUOKKA_SPACEDIM;
    input.mesh.lower.assign(PYQUOKKA_SPACEDIM, 0.0);
    input.mesh.upper.assign(PYQUOKKA_SPACEDIM, 1.0);
    input.mesh.base_cells.assign(PYQUOKKA_SPACEDIM, 64);
    input.mesh.max_level = 1;
    input.mesh.refinement_ratio = 2;
    input.mesh.subcycling = true;
    input.mesh.max_grid_size = 16;
    input.mesh.regrid_interval = -1;
    input.mesh.periodic.assign(PYQUOKKA_SPACEDIM, 1);

    ComponentContract op;
    op.component_id = "test:carrier_op";
    op.kind = "operator";
    auto make_sem = [](std::string id, pyquokka::DimensionSpec dim) {
      SemanticType s;
      s.id = std::move(id);
      s.dimensions = dim;
      s.layout = pyquokka::Layout::cell;
      s.sampling = pyquokka::Sampling::cell_average;
      s.persistence = pyquokka::Persistence::checkpointed;
      s.evolution = pyquokka::Evolution::conserved;
      s.measure = pyquokka::Measure::proper;
      s.frame = pyquokka::Frame::none;
      return s;
    };
    op.semantic_types = {
        make_sem("test.carrier@1", pyquokka::DimensionSpec::mass_density()),
        make_sem("test.energy@1", pyquokka::DimensionSpec::energy_density()),
    };
    FieldSchema carrier_field;
    carrier_field.semantic_type_id = "test.carrier@1";
    carrier_field.components = 2;
    FieldSchema energy_field = carrier_field;
    energy_field.semantic_type_id = "test.energy@1";
    energy_field.components = 1;
    energy_field.interpolation_carrier = "test.carrier@1";
    energy_field.interpolation_coefficient = "offsets";
    op.fields = {carrier_field, energy_field};
    op.owns = {"test.carrier@1", "test.energy@1"};
    op.provides = {"field:test.carrier@1", "field:test.energy@1",
                   "effect:physical_source:test.energy@1"};
    op.parameters["offsets"] = {
        "real_vector", Value(Value::Array{Value(-40.0), Value(7.0)}),
        std::nullopt};
    TaskContract task;
    task.id = "step";
    task.reads = {"test.carrier@1", "test.energy@1"};
    task.source_contributions = {"source:test.energy@1"};
    task.scope = "level";
    task.integration_form = "method_of_lines";
    op.tasks = {task};
    op.source_contribute_authority = {"source:test.energy@1"};

    ComponentContract integ;
    integ.component_id = "test:integrator";
    integ.kind = "integrator";
    input.components = {
        {"op", "operator", op, {}, nullptr},
        {"integ", "integrator", integ, {}, nullptr},
    };
    input.integrator_nodes = {
        ResolvedNode(0, NodeOp::BeginCoarseStep),
        ResolvedNode(1, NodeOp::FillGhosts),
        ResolvedNode(2, NodeOp::Advance),
        ResolvedNode(3, NodeOp::FillPatch),
        ResolvedNode(4, NodeOp::Advance),
        ResolvedNode(5, NodeOp::CommitFineSubstep),
        ResolvedNode(6, NodeOp::AverageDown),
        ResolvedNode(7, NodeOp::Diagnostics),
        ResolvedNode(8, NodeOp::SteeringSafePoint),
        ResolvedNode(9, NodeOp::OptionalCheckpoint),
        ResolvedNode(10, NodeOp::CommitCoarseStep),
    };
    input.integrator_nodes[0].level = 0;
    input.integrator_nodes[1].level = 0;
    input.integrator_nodes[2].level = 0;
    input.integrator_nodes[2].dt_divisor = 1;
    input.integrator_nodes[2].stage_index = 0;
    input.integrator_nodes[2].stage_count = 1;
    input.integrator_nodes[3].level = 1;
    input.integrator_nodes[4].level = 1;
    input.integrator_nodes[4].dt_divisor = 2;
    input.integrator_nodes[4].stage_index = 0;
    input.integrator_nodes[4].stage_count = 1;
    input.integrator_nodes[5].level = 1;
    input.integrator_nodes[6].level = 0;
    input.integrator_nodes[8].safe_point = SafePoint::AfterCoarseStep;
    input.integrator_nodes[10].level = 0;
    input.initial_conditions = {{"test.carrier@1", "init"},
                                {"test.energy@1", "init"}};
    auto const compiled = compile(input);
    auto const refs =
        pyquokka::runtime::interpolation_references(compiled.execution_plan);
    assert(refs.size() == 1);
    assert(refs[0].target == 2);
    assert(refs[0].carrier_offset == 0);
    assert((refs[0].coefficients == std::vector<amrex::Real>{-40.0, 7.0}));
  }

  // Whole-state guard: reject out-of-range references at construction and
  // partial-component FillPatch slices (even when crse_comp == fine_comp == 0).
  if (amrex::ParallelDescriptor::NProcs() == 1) {
    using pyquokka::runtime::FatalError;
    using pyquokka::runtime::FatalErrorPolicy;
    pyquokka::runtime::RuntimeEnvironment raising(
        32, false, FatalErrorPolicy::RaiseWhenSerial);
    bool rejected_ctor = false;
    try {
      pyquokka::runtime::StateInterpolater invalid(3, {{3, 0, {1.0}}});
      (void)invalid;
    } catch (FatalError const &error) {
      rejected_ctor = std::string(error.what()).find(
                          "invalid state interpolation reference") !=
                      std::string::npos;
    }
    assert(rejected_ctor);

    pyquokka::runtime::StateInterpolater partial_guard(5, {{1, 0, {2.0}}});
    amrex::Box const coarse_domain(amrex::IntVect(0), amrex::IntVect(7));
    amrex::Box const fine_domain = amrex::refine(coarse_domain, 2);
    amrex::RealBox const bounds(AMREX_D_DECL(0.0, 0.0, 0.0),
                                AMREX_D_DECL(1.0, 1.0, 1.0));
    amrex::Array<int, AMREX_SPACEDIM> periodic = uniform_array<int>(1);
    amrex::Geometry const coarse_geom(coarse_domain, bounds, 0, periodic);
    amrex::Geometry const fine_geom(fine_domain, bounds, 0, periodic);
    amrex::Box const fine_region(amrex::IntVect(4), amrex::IntVect(7));
    amrex::FArrayBox crse(partial_guard.CoarseBox(fine_region, 2), 3);
    amrex::FArrayBox fine(fine_region, 3);
    crse.setVal<amrex::RunOn::Host>(1.0);
    fine.setVal<amrex::RunOn::Host>(0.0);
    amrex::Vector<amrex::BCRec> bcr(
        3, amrex::BCRec(amrex::Array<int, AMREX_SPACEDIM>{AMREX_D_DECL(
                            amrex::BCType::int_dir, amrex::BCType::int_dir,
                            amrex::BCType::int_dir)}
                            .data(),
                        amrex::Array<int, AMREX_SPACEDIM>{AMREX_D_DECL(
                            amrex::BCType::int_dir, amrex::BCType::int_dir,
                            amrex::BCType::int_dir)}
                            .data()));
    bool rejected_partial = false;
    try {
      partial_guard.interp(crse, 0, fine, 0, 3, fine_region, amrex::IntVect(2),
                           coarse_geom, fine_geom, bcr, 0, 0,
                           amrex::RunOn::Cpu);
    } catch (FatalError const &error) {
      rejected_partial = std::string(error.what()).find(
                             "requires the whole state bundle") !=
                         std::string::npos;
    }
    assert(rejected_partial);
  }
}

pyquokka::runtime::AmrHierarchy make_periodic_sine_hierarchy(int cells) {
  pyquokka::runtime::AmrHierarchyCallbacks callbacks;
  callbacks.initialize = [](int, amrex::Real, amrex::Geometry const &geometry,
                            amrex::MultiFab &state) {
    amrex::Real const lower = geometry.ProbLo(0);
    amrex::Real const dx = geometry.CellSize(0);
    amrex::Real const two_pi = 2.0 * std::acos(-1.0);
    for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
      auto const valid = iterator.validbox();
      auto const values = state.array(iterator);
      amrex::ParallelFor(valid, [=] AMREX_GPU_DEVICE(int i, int j,
                                                     int k) noexcept {
        amrex::Real const x = lower + (static_cast<amrex::Real>(i) + 0.5) * dx;
        values(i, j, k) = 1.0 + 0.1 * std::sin(two_pi * x);
      });
    }
    amrex::Gpu::streamSynchronize();
  };
  return pyquokka::runtime::AmrHierarchy(
      pyquokka::runtime::AmrHierarchyConfig{
          uniform_array<amrex::Real>(0.0), uniform_array<amrex::Real>(1.0),
          uniform_array<int>(cells), 0, 1, 1, 1, uniform_array<int>(1)},
      std::move(callbacks));
}

pyquokka::runtime::RunSession make_session(
    pyquokka::runtime::AmrHierarchy &hierarchy,
    std::filesystem::path const &checkpoint_root,
    pyquokka::plugin::Component const *operator_component =
        &test_operator_component(),
    bool source_and_output = false) {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{NodeOp::BeginCoarseStep, -1},
      BoundNode{NodeOp::ZeroFluxRegister, 0},
      BoundNode{NodeOp::FillGhosts, 0},
      BoundNode{NodeOp::Advance,
                0,
                std::nullopt,
                1.0,
                false,
                std::nullopt,
                {operator_invocation(operator_component)}},
      BoundNode{NodeOp::FillPatch, 1, 0.0},
      BoundNode{NodeOp::Advance,
                1,
                std::nullopt,
                0.5,
                false,
                std::nullopt,
                {operator_invocation(operator_component)}},
      BoundNode{NodeOp::CommitFineSubstep, 1},
      BoundNode{NodeOp::FillPatch, 1, 0.5},
      BoundNode{NodeOp::Advance,
                1,
                std::nullopt,
                0.5,
                false,
                std::nullopt,
                {operator_invocation(operator_component)}},
      BoundNode{NodeOp::CommitFineSubstep, 1},
      BoundNode{NodeOp::Reflux, 0},
      BoundNode{NodeOp::AverageDown, 0},
      BoundNode{NodeOp::Diagnostics,
                -1,
                std::nullopt,
                std::nullopt,
                false,
                std::nullopt,
                {diagnostic_invocation()}},
      BoundNode{NodeOp::SteeringSafePoint, -1, std::nullopt, std::nullopt,
                false, pyquokka::compiler::SafePoint::AfterCoarseStep},
      BoundNode{NodeOp::OptionalCheckpoint, -1},
      BoundNode{NodeOp::CommitCoarseStep, 0},
  };
  for (auto &node : plan.bound_nodes) {
    if (node.op == NodeOp::Advance) {
      node.stage_index = 0;
      node.stage_count = 1;
    }
  }

  pyquokka::compiler::Value::Array velocity{1.0};
  plan.parameters = {
      {"operator", "velocity", "real_vector", std::move(velocity),
       std::nullopt},
      {"operator", "cfl", "real", 0.8, std::string("AFTER_COARSE_STEP")},
      {"diagnostic", "every", "int", 1, std::string("AFTER_COARSE_STEP")},
  };
  if (source_and_output) {
    for (auto &node : plan.bound_nodes) {
      if (node.op == NodeOp::Advance) {
        node.invocations.push_back(
            {"source",
             "local_source",
             &source_operator_component(),
             {},
             {},
             {},
             {{"scalar", "cell_source", 0, 1, 0}}});
      } else if (node.op == NodeOp::Diagnostics) {
        auto second = diagnostic_invocation();
        second.instance_id = "diagnostic2";
        node.invocations.push_back(second);
      }
    }
    plan.parameters.push_back({"diagnostic2", "every", "int", 1, std::nullopt});
  }
  if (failure_case == "unsynchronized_read") {
    std::erase_if(plan.bound_nodes, [](auto const &node) {
      return node.op == NodeOp::AverageDown;
    });
  }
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
      plan, hierarchy, checkpoint_root, {{"identity", 1}}, {{"plan", 1}},
      "plan-hash", std::move(callbacks), source_and_output ? 1 : -1);
}

pyquokka::runtime::RunSession
make_single_level_session(pyquokka::runtime::AmrHierarchy &hierarchy,
                          std::filesystem::path const &output_directory) {
  using pyquokka::compiler::BoundNode;
  using pyquokka::compiler::NodeOp;
  pyquokka::compiler::ExecutionPlan plan;
  plan.bound_nodes = {
      BoundNode{NodeOp::BeginCoarseStep, -1},
      BoundNode{NodeOp::FillGhosts, 0},
      BoundNode{NodeOp::Advance,
                0,
                std::nullopt,
                1.0,
                false,
                std::nullopt,
                {operator_invocation()}},
      BoundNode{NodeOp::Diagnostics,
                -1,
                std::nullopt,
                std::nullopt,
                false,
                std::nullopt,
                {diagnostic_invocation()}},
      BoundNode{NodeOp::CommitCoarseStep, 0},
  };
  for (auto &node : plan.bound_nodes) {
    if (node.op == NodeOp::Advance) {
      node.stage_index = 0;
      node.stage_count = 1;
    }
  }
  pyquokka::compiler::Value::Array velocity{1.0};
  plan.parameters = {
      {"operator", "velocity", "real_vector", std::move(velocity),
       std::nullopt},
      {"operator", "cfl", "real", 0.8, std::nullopt},
      {"diagnostic", "every", "int", 1, std::nullopt},
  };
  pyquokka::runtime::RunCallbacks callbacks;
  callbacks.steering_commands = [](int, double, std::string_view) {
    return std::vector<pyquokka::runtime::SteeringCommand>{};
  };
  return pyquokka::runtime::RunSession(
      plan, hierarchy, output_directory,
      pyquokka::compiler::Value::Object{{"identity", 1}},
      pyquokka::compiler::Value::Object{{"plan", 1}}, "single-level-plan-hash",
      std::move(callbacks));
}

amrex::Real periodic_sine_l1_error(amrex::MultiFab const &state,
                                   amrex::Geometry const &geometry) {
  amrex::Real error = 0.0;
  amrex::Long cells = 0;
  amrex::Real const lower = geometry.ProbLo(0);
  amrex::Real const dx = geometry.CellSize(0);
  amrex::Real const two_pi = 2.0 * std::acos(-1.0);
  for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
    auto const valid = iterator.validbox();
    auto const values = state.const_array(iterator);
    amrex::Reducer<amrex::ReduceOpSum, amrex::Real> reducer;
    using Reduction = decltype(reducer)::Result_t;
    reducer.eval(
        valid, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Reduction {
          amrex::Real const x =
              lower + (static_cast<amrex::Real>(i) + 0.5) * dx;
          amrex::Real const exact = 1.0 + 0.1 * std::sin(two_pi * x);
          return {std::abs(values(i, j, k) - exact)};
        });
    error += amrex::get<0>(reducer.getResult());
    cells += valid.numPts();
  }
  amrex::ParallelDescriptor::ReduceRealSum(error);
  amrex::ParallelDescriptor::ReduceLongSum(cells);
  return error / static_cast<amrex::Real>(cells);
}

amrex::Real run_periodic_sine(std::filesystem::path const &output_directory,
                              int cells) {
  auto hierarchy = make_periodic_sine_hierarchy(cells);
  hierarchy.initialize_from_scratch(0.0);
  auto session = make_single_level_session(hierarchy, output_directory);
  session.initialize();
  auto const outcome = session.run(1.0, 0, 0.0);
  if (std::abs(outcome.final_time - 1.0) > 1.0e-14) {
    throw std::runtime_error("periodic sine test did not reach one period");
  }
  amrex::Real const error =
      periodic_sine_l1_error(hierarchy.old_state(0), hierarchy.geometry(0));
  hierarchy.clear();
  return error;
}

} // namespace

struct AuditFamily {
  static constexpr char const *name = "audited";
};
struct OtherAuditFamily {
  static constexpr char const *name = "other_audited";
};
struct AuditMemberTag {};
using AuditMember = pyquokka::Quantity<AuditMemberTag>;
struct AuditFamilyReads {
  pyquokka::FamilyReadView<AuditMember, AuditFamily> members;
};
struct AuditFamilyFluxes {
  pyquokka::FamilyDirectionalFluxView<AuditMember, AuditFamily> members;
};

void test_contract_sentinel_auditing() {
  using namespace pyquokka::plugin;
  using pyquokka::compiler::InvocationBinding;
  using pyquokka::compiler::ResourceBinding;
  using pyquokka::runtime::ScopedContractAudit;

  bool const baseline = pyquokka::runtime::contract_auditing_enabled();
  {
    ScopedContractAudit const enable(true);
    assert(pyquokka::runtime::contract_auditing_enabled());
  }
  assert(pyquokka::runtime::contract_auditing_enabled() == baseline);

  amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(15));
  amrex::BoxArray boxes(domain);
  boxes.maxSize(8);
  amrex::DistributionMapping dmap(boxes);
  amrex::RealBox const real_box(uniform_array(0.0), uniform_array(1.0));
  amrex::Array<int, AMREX_SPACEDIM> const periodic = uniform_array(1);
  amrex::Geometry const geometry(domain, real_box,
                                 amrex::CoordSys::cartesian, periodic);

  // Two-component bundle with ghost width 1 so both declared-slice checks and
  // undeclared-component checks are exercised simultaneously.
  amrex::MultiFab state(boxes, dmap, 2, 1);
  state.setVal(2.0, 0, 1, 1);
  state.setVal(5.0, 1, 1, 1);
  state.FillBoundary(geometry.periodicity());

  amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> flux_storage{};
  amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> flux_ptrs{};
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const face_boxes =
        amrex::convert(boxes, amrex::IntVect::TheDimensionVector(direction));
    flux_storage[direction] =
        std::make_unique<amrex::MultiFab>(face_boxes, dmap, 2, 0);
    flux_ptrs[direction] = flux_storage[direction].get();
  }
  amrex::MultiFab source(boxes, dmap, 2, 0);

  static Component const audit_component = [] {
    Component c = Component::operator_component("test:audit");
    c.task(
        Task("audit_flux")
            .method_of_lines()
            .timestep([](OperatorInvocation const &invocation) {
              auto const &view =
                  detail::InvocationAccess::raw_reads(invocation)[0].view;
              auto const arr = view.array();
              auto const box = amrex::grow(view.region(), -1);
              if (failure_case == "audit_timestep_overread") {
                amrex::Real probe = 0.0;
                for (amrex::BoxIterator bi(box); bi.ok(); ++bi) {
                  auto const iv = bi();
                  // Reads 2 cells left while declaring ghost_cells = 1.
                  probe += arr(iv[0] - 2,
                               AMREX_SPACEDIM > 1 ? iv[1] : 0, 0);
                }
                return std::abs(probe) + 0.1;
              }
              return amrex::Real{0.1};
            })
            .evaluate_rhs([](OperatorInvocation const &invocation) {
              auto const &read_view =
                  detail::InvocationAccess::raw_reads(invocation)[0].view;
              auto const old = read_view.array();
              for (auto const &entry :
                   detail::InvocationAccess::raw_fluxes(invocation)) {
                auto const flux = entry.view.array();
                auto const faces = entry.view.region();
                if (failure_case == "audit_unwritten_flux" &&
                    entry.view.direction() == 0) {
                  continue;
                }
                amrex::ParallelFor(faces, [=](int i, int j, int k) noexcept {
                  if (failure_case == "audit_footprint_overread" &&
                      entry.view.direction() == 0) {
                    // Reads 2 cells left while declaring ghost_cells = 1.
                    flux(i, j, k) = old(i - 2, j, k);
                  } else if (entry.view.direction() == 0) {
                    flux(i, j, k) = old(i - 1, j, k);
                  } else {
                    flux(i, j, k) = 0.0;
                  }
                  if (failure_case == "audit_undeclared_flux_write" &&
                      entry.view.direction() == 0) {
                    // Component 1 is undeclared in this 2-component bundle.
                    flux(i, j, k, 1) = 42.0;
                  }
                });
              }
              amrex::Gpu::streamSynchronize();
              return 0;
            }));
    c.task(
        Task("audit_source")
            .method_of_lines()
            .timestep([](OperatorInvocation const &) {
              return amrex::Real{0.1};
            })
            .evaluate_rhs([](OperatorInvocation const &invocation) {
              auto const &src_view =
                  detail::InvocationAccess::raw_sources(invocation)[0].view;
              if (failure_case == "audit_unwritten_source") {
                return 0;
              }
              auto const out = src_view.array();
              amrex::ParallelFor(
                  src_view.region(), [=](int i, int j, int k) noexcept {
                    out(i, j, k) = 3.0;
                    if (failure_case == "audit_undeclared_source_write") {
                      out(i, j, k, 1) = 99.0;
                    }
                  });
              amrex::Gpu::streamSynchronize();
              return 0;
            }));
    return c;
  }();

  InvocationBinding flux_binding;
  flux_binding.instance_id = "audit";
  flux_binding.task_id = "audit_flux";
  flux_binding.component = &audit_component;
  flux_binding.reads.push_back(
      ResourceBinding{"test.field0@1", "cell_state", 0, 1, 1});
  flux_binding.flux_contributions.push_back(
      ResourceBinding{"test.field0@1", "face_flux", 0, 1, 0});

  InvocationBinding source_binding;
  source_binding.instance_id = "audit";
  source_binding.task_id = "audit_source";
  source_binding.component = &audit_component;
  source_binding.source_contributions.push_back(
      ResourceBinding{"test.field0@1", "cell_source", 0, 1, 0});

  amrex::GpuArray<int, AMREX_SPACEDIM> periodic_gpu{};
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    periodic_gpu[axis] = 1;
  }
  TaskContext const context{"audit_flux",
                            0,
                            0.0,
                            0.01,
                            geometry.CellSizeArray(),
                            geometry.ProbLoArray(),
                            geometry.ProbHiArray(),
                            periodic_gpu,
                            pyquokka::HierarchyEpoch{1},
                            pyquokka::StageTimeId{0, 0, 0}};
  TaskContext const source_context{"audit_source",
                                   0,
                                   0.0,
                                   0.01,
                                   geometry.CellSizeArray(),
                                   geometry.ProbLoArray(),
                                   geometry.ProbHiArray(),
                                   periodic_gpu,
                                   pyquokka::HierarchyEpoch{1},
                                   pyquokka::StageTimeId{0, 0, 0}};
  RuntimeParameterSpan const empty_params{};

  // A family Field of two members whose Task fills both, or never calls
  // fill_family_flux at all, which compiles and only auditing can catch.
  static Component const family_component = [] {
    Field members("test.field0@1");
    members.members<AuditFamily>();
    Component c = Component::operator_component("test:family");
    c.task(typed_task("audit_flux")
               .method_of_lines()
               .scope(Scope::level)
               .reads<AuditFamilyReads>(
                   read_family<AuditMember, AuditFamily>(members))
               .contributes_flux<AuditFamilyFluxes>(
                   flux_family<AuditMember, AuditFamily>(members))
               .timestep([](TaskContext const &, ParameterLookup const &,
                            AuditFamilyReads const &) { return 0.1; })
               .evaluate_rhs([](TaskContext const &, ParameterLookup const &,
                                AuditFamilyReads const &,
                                AuditFamilyFluxes const &fluxes) {
                 if (failure_case == "audit_unfilled_family") {
                   return 0;
                 }
                 pyquokka::for_each_axis([&](auto axis_tag) {
                   constexpr pyquokka::Axis A = axis_tag.value;
                   auto const flux = fluxes.members.template axis<A>();
                   pyquokka::for_each_face(
                       flux, [=](pyquokka::LoopFace<A> face) noexcept {
                         pyquokka::fill_family_flux(
                             flux, face,
                             [](pyquokka::FamilyIndex<AuditFamily>) {
                               return pyquokka::FluxOf<AuditMember>::from_raw(
                                   7.0);
                             });
                       });
                 });
                 return 0;
               })
               .build());
    return c;
  }();
  InvocationBinding family_binding = flux_binding;
  family_binding.component = &family_component;
  family_binding.reads = {
      ResourceBinding{"test.field0@1", "cell_state", 0, 2, 0}};
  family_binding.flux_contributions = {
      ResourceBinding{"test.field0@1", "face_flux", 0, 2, 0}};

  if (failure_case == "family_parameter_tag_mismatch") {
    std::array<amrex::Real, 2> const raw_vals{1.0, 2.0};
    RuntimeParameterValue const param{
        "weight", ParameterKind::family_real, 0, 0.0, raw_vals, {}, "audited"};
    RuntimeParameterValue const params[1] = {param};
    ParameterLookup const lookup(params);
    FamilyRealParameter<OtherAuditFamily> const wrong_tag{"weight", 1.0};
    static_cast<void>(lookup.get(wrong_tag));
  }
  if (failure_case == "audit_stage_time_mismatch") {
    TaskContext bad_context = context;
    bad_context.stage_time = pyquokka::StageTimeId{1, 0, 0};
    pyquokka::runtime::invoke_operator(flux_binding, state, flux_ptrs, source,
                                       bad_context, empty_params);
  }

  ScopedContractAudit const enable(true);
  if (failure_case == "audit_timestep_overread") {
    (void)pyquokka::runtime::operator_timestep(flux_binding, state, context,
                                               empty_params);
  }
  if (failure_case == "audit_footprint_overread" ||
      failure_case == "audit_unwritten_flux" ||
      failure_case == "audit_undeclared_flux_write") {
    pyquokka::runtime::invoke_operator(flux_binding, state, flux_ptrs, source,
                                       context, empty_params);
  }
  if (failure_case == "audit_unwritten_source" ||
      failure_case == "audit_undeclared_source_write") {
    pyquokka::runtime::invoke_operator(source_binding, state, flux_ptrs, source,
                                       source_context, empty_params);
  }

  pyquokka::runtime::invoke_operator(family_binding, state, flux_ptrs, source,
                                     context, empty_params);
  for (int member = 0; member < 2; ++member) {
    assert(flux_storage[0]->min(member) == 7.0);
    assert(flux_storage[0]->max(member) == 7.0);
  }

  // Positive path: valid flux and source invocations pass auditing and leave
  // undeclared output components cleanly zeroed.
  assert(pyquokka::runtime::operator_timestep(flux_binding, state, context,
                                              empty_params) == 0.1);
  pyquokka::runtime::invoke_operator(flux_binding, state, flux_ptrs, source,
                                     context, empty_params);
  assert(flux_storage[0]->min(0) == 2.0 && flux_storage[0]->max(0) == 2.0);
  assert(flux_storage[0]->min(1) == 0.0 && flux_storage[0]->max(1) == 0.0);
  assert(source.min(0) == 0.0 && source.max(0) == 0.0);
  assert(source.min(1) == 0.0 && source.max(1) == 0.0);

  pyquokka::runtime::invoke_operator(source_binding, state, flux_ptrs, source,
                                     source_context, empty_params);
  assert(source.min(0) == 3.0 && source.max(0) == 3.0);
  assert(source.min(1) == 0.0 && source.max(1) == 0.0);
  assert(flux_storage[0]->min(0) == 0.0 && flux_storage[0]->max(0) == 0.0);
  assert(flux_storage[0]->min(1) == 0.0 && flux_storage[0]->max(1) == 0.0);
}

int main(int argc, char **argv) {
  failure_case = argc > 1 ? argv[1] : "";
  test_json_parser();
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
  amrex::system::signal_handling = false;
  amrex::system::throw_exception = true;
  amrex::SetErrorHandler(throwing_error_handler);
  pyquokka::runtime::RuntimeEnvironment environment(32);
  assert(!amrex::system::throw_exception);
  assert(amrex::system::error_handler == nullptr);
  if (failure_case == "borrowed_abort" && failing_rank()) {
    amrex::Abort("injected borrowed-environment abort");
  }
  if (failure_case == "borrowed_restore") {
    {
      pyquokka::runtime::RuntimeEnvironment nested(32);
      assert(!amrex::system::throw_exception);
      assert(amrex::system::error_handler == nullptr);
    }
    assert(!amrex::system::throw_exception);
    assert(amrex::system::error_handler == nullptr);
    environment.close();
    environment.close();
    assert(amrex::system::throw_exception);
    assert(amrex::system::error_handler == throwing_error_handler);
    amrex::SetErrorHandler(nullptr);
    amrex::Finalize();
    return 0;
  }
  if (failure_case == "raise_policy") {
    using pyquokka::runtime::FatalError;
    using pyquokka::runtime::FatalErrorPolicy;
    bool const serial = amrex::ParallelDescriptor::NProcs() == 1;
    {
      pyquokka::runtime::RuntimeEnvironment raising(
          32, false, FatalErrorPolicy::RaiseWhenSerial);
      assert(raising.raises_fatal_errors() == serial);
      assert(!environment.raises_fatal_errors());
      assert(!amrex::system::throw_exception);
      if (failing_rank()) {
        // One rank: FatalError carries the message. More: the job aborts here.
        bool caught = false;
        try {
          amrex::Abort("injected raise-policy failure");
        } catch (FatalError const &error) {
          caught = std::string(error.what()) == "injected raise-policy failure";
        }
        assert(caught);
      }
    }
    // The nested scope restored the enclosing abort policy.
    assert(amrex::system::error_handler == nullptr);
    if (serial) {
      bool rejected = false;
      try {
        pyquokka::runtime::RuntimeEnvironment invalid(
            0, false, FatalErrorPolicy::RaiseWhenSerial);
      } catch (FatalError const &) {
        rejected = true;
      }
      assert(rejected);
      assert(amrex::system::error_handler == nullptr);
    }
    environment.close();
    assert(amrex::system::error_handler == throwing_error_handler);
    amrex::SetErrorHandler(nullptr);
    amrex::Finalize();
    return 0;
  }
  {
    test_contract_sentinel_auditing();
    test_local_source_stage_update();
    test_ssprk2_stage_execution();
    test_split_sources_are_symmetric();
    test_split_source_only_plan_runs();
    test_split_sources_undo_in_exact_order_on_amr();
  test_lockstep_ghosts_match_the_stage_time();
  test_lockstep_averages_down_after_split_sources();
    test_split_source_fill_fine_state_does_not_extrapolate_at_endpoint();
    test_fine_ghost_fill_is_properly_nested();
    test_regrid_interpolates_relative_to_carriers();
    test_physical_boundary_fill();
    test_boundary_fluxes_are_exact();
    test_step_blocks_inflow_from_any_operator();
    test_boundary_ledger_counts_uncovered_faces();
    test_fine_levels_touch_physical_boundaries();
    auto hierarchy = make_hierarchy();
    auto const epoch_initial = hierarchy.epoch();
    hierarchy.initialize_from_scratch(0.0);
    auto const epoch_after_init = hierarchy.epoch();
    assert(epoch_after_init > epoch_initial);
    hierarchy.regrid_level(0, 0.0);
    auto const epoch_after_regrid = hierarchy.epoch();
    assert(epoch_after_regrid > epoch_after_init);
    if (failure_case == "stale_hierarchy_epoch") {
      using pyquokka::compiler::BoundNode;
      using pyquokka::compiler::NodeOp;
      pyquokka::compiler::ExecutionPlan stale_plan;
      stale_plan.bound_nodes = {
          BoundNode{NodeOp::BeginCoarseStep, -1},
          BoundNode{NodeOp::ZeroFluxRegister, 0},
          BoundNode{NodeOp::FillGhosts, 0},
          BoundNode{NodeOp::Advance,
                    0,
                    std::nullopt,
                    1.0,
                    false,
                    std::nullopt,
                    {operator_invocation(&test_operator_component())}},
          BoundNode{NodeOp::FillPatch, 1, 0.0},
          BoundNode{NodeOp::Advance,
                    1,
                    std::nullopt,
                    0.5,
                    false,
                    std::nullopt,
                    {operator_invocation(&test_operator_component())}},
          BoundNode{NodeOp::CommitFineSubstep, 1},
          BoundNode{NodeOp::FillPatch, 1, 0.5},
          BoundNode{NodeOp::Advance,
                    1,
                    std::nullopt,
                    0.5,
                    false,
                    std::nullopt,
                    {operator_invocation(&test_operator_component())}},
          BoundNode{NodeOp::CommitFineSubstep, 1},
          BoundNode{NodeOp::Reflux, 0},
          BoundNode{NodeOp::AverageDown, 0},
          BoundNode{NodeOp::Diagnostics, -1},
      };
      stale_plan.parameters = {
          {"operator", "cfl", "real", 0.8, std::nullopt},
          {"operator",
           "velocity",
           "real_vector",
           pyquokka::compiler::Value::Array{1.0},
           std::nullopt},
      };
      pyquokka::runtime::ParameterStore store(stale_plan);
      std::vector<std::int64_t> steps(2, 0);
      std::vector<std::int64_t> regrids(2, -1);
      pyquokka::runtime::StepExecutor executor;
      pyquokka::runtime::StepCallbacks cb;
      cb.on_diagnostics =
          [&](std::vector<pyquokka::compiler::InvocationBinding> const &,
              pyquokka::runtime::SynchronizedHierarchyView const &view) {
            assert(view.hierarchy_epoch() == hierarchy.epoch());
            hierarchy.regrid_level(0, view.time());
            (void)view.state(0);
          };
      (void)executor.execute_coarse_step(stale_plan, hierarchy, store, steps,
                                         regrids, 0.01, 1, 0.01, cb);
    }
    assert(hierarchy.level_count() == 2);
    assert(hierarchy.flux_register() != nullptr);
    assert((hierarchy.fine_coarse_bounds() == std::pair{16, 48}));
    assert(hierarchy.old_state(0).min(0) == 1.0);
    assert(hierarchy.old_state(1).max(0) == 1.0);
    assert(hierarchy.old_state(0).nComp() == 5);

    auto *initial_old = &hierarchy.old_state(0);
    auto *initial_new = &hierarchy.new_state(0);
    assert(initial_old != initial_new);
    hierarchy.swap_time_slots(0);
    assert(&hierarchy.old_state(0) == initial_new);
    assert(&hierarchy.new_state(0) == initial_old);
    hierarchy.swap_time_slots(0);

    auto const nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    auto const checkpoint_root = failure_case.empty()
        ? std::filesystem::temp_directory_path() /
              ("pyquokka-native-checkpoint-" + std::to_string(nonce))
        : std::filesystem::current_path() / "native-checkpoint";
    if (failure_case.empty()) {
      auto read_hierarchy = make_hierarchy();
      read_hierarchy.initialize_from_scratch(0.0);
      std::vector<pyquokka::runtime::LocalLevelSummary> initial_expected;
      for (int level = 0; level < read_hierarchy.level_count(); ++level) {
        initial_expected.push_back(pyquokka::runtime::local_summary(
            read_hierarchy.old_state(level), level));
      }
      // Working slots must not leak into initialization diagnostics or plotfiles.
      for (int level = 0; level < read_hierarchy.level_count(); ++level)
        read_hierarchy.new_state(level).setVal(99.0);
      auto read_session = make_session(
          read_hierarchy, checkpoint_root / "views",
          &test_operator_component(), true);
      check_mask_reuse = true;
      read_session.initialize();
      auto const read_result = read_session.run(0.012, 0, 0.0);
      assert(read_result.diagnostics.size() == 4);
      for (int diagnostic = 0; diagnostic < 2; ++diagnostic) {
        assert(std::abs(read_result.diagnostics[diagnostic].values.at("mass") -
                        1.0) < 1.e-14);
        assert(
            std::abs(read_result.diagnostics[diagnostic + 2].values.at("mass") -
                     1.024) < 1.e-12);
      }
      assert(read_result.plotfiles.size() == 2);
      assert(read_result.plotfiles[0].filename() == "plt00000");
      assert(read_result.plotfiles[1].filename() == "plt00001");
      for (int level = 0; level < read_hierarchy.level_count(); ++level) {
        amrex::MultiFab initial_saved;
        amrex::VisMF::Read(
            initial_saved,
            (read_result.plotfiles[0] / ("Level_" + std::to_string(level)) /
             "Cell")
                .string());
        auto const initial_actual =
            pyquokka::runtime::local_summary(initial_saved, level);
        assert(initial_actual.checksum_sum ==
               initial_expected[static_cast<std::size_t>(level)].checksum_sum);
        assert(initial_actual.checksum_xor ==
               initial_expected[static_cast<std::size_t>(level)].checksum_xor);

        auto const expected = pyquokka::runtime::local_summary(
            read_hierarchy.old_state(level), level);
        for (auto const &path :
             {read_result.plotfiles[1] / ("Level_" + std::to_string(level)) /
                  "Cell",
              read_result.checkpoints[0] / ("Level_" + std::to_string(level)) /
                  "CellState_old"}) {
          amrex::MultiFab saved;
          amrex::VisMF::Read(saved, path.string());
          auto const actual = pyquokka::runtime::local_summary(saved, level);
          assert(actual.checksum_sum == expected.checksum_sum);
          assert(actual.checksum_xor == expected.checksum_xor);
        }
        read_hierarchy.new_state(level).setVal(77.0);
      }
      // A fresh diagnostic batch after commit must read the same valid cells.
      read_session.initialize();
      auto const unchanged = read_session.run(0.012, 0, 0.012);
      assert(unchanged.plotfiles.size() == 1);
      assert(unchanged.plotfiles[0].filename() == "plt00000");
      assert(unchanged.state.levels.size() == read_result.state.levels.size());
      for (std::size_t level = 0; level < unchanged.state.levels.size();
           ++level)
        assert(unchanged.state.levels[level].fingerprint ==
               read_result.state.levels[level].fingerprint);
      assert(std::abs(unchanged.diagnostics[0].values.at("mass") - 1.024) <
             1.e-12);
      check_mask_reuse = false;
      read_hierarchy.clear();
    }
    if (failure_case == "invalid_session") {
      (void)make_session(hierarchy, checkpoint_root, nullptr);
    }
    auto session = make_session(hierarchy, checkpoint_root);
    session.initialize();
    auto const outcome = session.run(0.012, 0, 0.0);
    assert(outcome.final_time == 0.012);
    if (outcome.coarse_steps != 1) {
      throw std::runtime_error("short run took " +
                               std::to_string(outcome.coarse_steps) +
                               " coarse steps; first dt was " +
                               std::to_string(outcome.dt_history.front()));
    }
    assert(outcome.checkpoints.size() == 1);
    assert(std::filesystem::is_regular_file(outcome.checkpoints[0] / "Level_0" /
                                            "CellState_old_H"));
    assert(std::filesystem::is_regular_file(outcome.checkpoints[0] / "Level_1" /
                                            "CellState_old_H"));
    assert(std::filesystem::is_regular_file(outcome.checkpoints[0] /
                                            "DiagnosticState.json"));
    assert(outcome.dt_history.size() == 1);
    assert(outcome.diagnostics.size() == 2);
    assert(outcome.diagnostics.back().values.at("evaluations") == 2.0);
    assert(outcome.steering_log.size() == 2);
    assert(std::get<double>(session.parameter("operator", "cfl").storage) ==
           0.4);
    assert(hierarchy.old_state(0).min(0) == 1.0);
    assert(hierarchy.old_state(1).max(0) == 1.0);
    assert(hierarchy.old_state(0).min(1) == 1.0);
    assert(hierarchy.old_state(1).max(1) == 1.0);

    hierarchy.old_state(0).setVal(9.0);
    hierarchy.old_state(1).setVal(9.0);
    session.set_stop_requested(true);
    session.set_checkpoint_requested(true);
    auto const restored = session.restore(outcome.checkpoints[0]);
    assert(restored.first == 1);
    assert(!session.stop_requested());
    assert(!session.checkpoint_requested());
    assert(std::get<double>(session.parameter("operator", "cfl").storage) ==
           0.4);
    // Replay always starts from the compiled parameters, including when this
    // same session has already applied all of the checkpoint's transitions.
    assert(session.restore(outcome.checkpoints[0]) == restored);
    assert(hierarchy.old_state(0).min(0) == 1.0);
    assert(hierarchy.old_state(1).max(0) == 1.0);
    assert(hierarchy.old_state(0).min(1) == 1.0);
    assert(hierarchy.old_state(1).max(1) == 1.0);

    auto const continued = session.run(0.018, restored.first, restored.second);
    assert(continued.coarse_steps == 2);
    assert(continued.dt_history.size() == 1);
    assert(continued.checkpoints.empty());
    assert(continued.plotfiles.empty());
    assert(continued.steering_log.size() == outcome.steering_log.size());
    assert(continued.diagnostics.size() == 3);
    assert(continued.diagnostics.back().values.at("evaluations") == 3.0);

    // Mismatched level metadata must be rejected before restore_layouts
    // mutates the existing AMR hierarchy.
    {
      auto tampered = pyquokka::runtime::CheckpointManager::inspect(
          outcome.checkpoints[0], {{"identity", 1}}, {{"plan", 1}});
      tampered.levels[1].metadata.ghost_cells += 1;
      hierarchy.old_state(0).setVal(3.0);
      hierarchy.old_state(1).setVal(5.0);
      bool metadata_rejected = false;
      try {
        pyquokka::runtime::CheckpointManager::restore_fields(
            outcome.checkpoints[0], hierarchy, tampered);
      } catch (pyquokka::runtime::CheckpointMismatch const &) {
        metadata_rejected = true;
      }
      assert(metadata_rejected);
      assert(hierarchy.level_count() == 2);
      assert(hierarchy.old_state(0).min(0) == 3.0);
      assert(hierarchy.old_state(1).min(0) == 5.0);
      assert(hierarchy.old_state(1).max(0) == 5.0);
    }

    {
      std::ofstream state(outcome.checkpoints[0] / "DiagnosticState.json",
                          std::ios::trunc);
      state << "{\"unknown\":\"00\"}\n";
    }
    hierarchy.old_state(0).setVal(7.0);
    if (failure_case == "restart_metadata") {
      (void)session.restore(outcome.checkpoints[0]);
    }
    if (failure_case == "checkpoint_collision") {
      session.initialize();
      (void)session.run(0.012, 0, 0.0);
    }

    {
      std::ofstream manifest(outcome.checkpoints[0] / "SoftwareManifest.json",
                             std::ios::trunc);
      manifest << "{\"identity\":0}\n";
    }
    hierarchy.old_state(0).setVal(7.0);
    bool identity_rejected = false;
    try {
      pyquokka::runtime::CheckpointManager::inspect(
          outcome.checkpoints[0], {{"identity", 1}}, {{"plan", 1}});
    } catch (pyquokka::runtime::CheckpointMismatch const &) {
      identity_rejected = true;
    }
    assert(identity_rejected);
    assert(hierarchy.old_state(0).min(0) == 7.0);

    auto const epoch_before_clear = hierarchy.epoch();
    hierarchy.clear();
    assert(hierarchy.epoch() > epoch_before_clear);
    assert(hierarchy.level_count() == 0);
    std::filesystem::remove_all(checkpoint_root);

#if AMREX_SPACEDIM == 1
    amrex::Real const coarse_error =
        run_periodic_sine(checkpoint_root / "convergence-64", 64);
    amrex::Real const fine_error =
        run_periodic_sine(checkpoint_root / "convergence-128", 128);
    amrex::Real const convergence_ratio = coarse_error / fine_error;
    if (!(coarse_error < 0.01 && convergence_ratio > 1.7 &&
          convergence_ratio < 2.3)) {
      throw std::runtime_error("single-level advection is not first-order");
    }
    std::filesystem::remove_all(checkpoint_root);
#endif
  }
  environment.close();
  amrex::SetErrorHandler(nullptr);
  amrex::Finalize();
  if (!failure_case.empty()) {
    std::cout << "FATAL_CASE_RETURNED" << std::endl;
  }
}
