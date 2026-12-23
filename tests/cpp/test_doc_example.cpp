// ABOUTME: Compiles and runs the Quokka translation example in plugin-authoring.md.
// ABOUTME: Its two kernels must produce identical fluxes on every face.
//
// The doc_example/*.inc files are extracted from the page at build time by
// tests/extract_doc_example.py. Do not copy the example here: fix the page.
#include <AMReX_FArrayBox.H>
#include <AMReX_GpuLaunch.H>

#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include "runtime_environment.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <tuple>
#include <vector>

// Minimal stand-ins for the Quokka index-permutation helpers that the page's
// Quokka kernel uses. Permuted index i always runs along DIR.
enum class FluxDir { X1 = 0, X2 = 1 };

namespace quokka {

template <FluxDir DIR>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::tuple<int, int, int>
reorderMultiIndex(int i, int j, int k) noexcept {
  if constexpr (DIR == FluxDir::X1) {
    return {i, j, k};
  } else {
    return {j, i, k};
  }
}

template <class T, FluxDir DIR> struct Array4View {
  amrex::Array4<T> array;

  explicit Array4View(amrex::Array4<T> const &a) : array(a) {}

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE T &operator()(int i, int j,
                                                         int k) const noexcept {
    if constexpr (DIR == FluxDir::X1) {
      return array(i, j, k);
    } else {
      return array(j, i, k);
    }
  }
};

} // namespace quokka

namespace {

#include "doc_example/minmod.inc"

#include "doc_example/quokka_kernel.inc"

#include "doc_example/views.inc"

#include "doc_example/pyquokka_kernel.inc"

pyquokka::plugin::Plugin definition() {
  using namespace pyquokka::plugin;
  Field scalar("org.example.scalar.cell_average@1");
  scalar.dimensions(DimensionSpec::dimensionless())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);
  RealVectorParameter<AMREX_SPACEDIM> velocity("velocity", {});
  Plugin plugin("org.example.advection", "1.0.0");
  auto &component =
      plugin.add(Component::operator_component("org.example.advection:plm"));
#include "doc_example/registration.inc"
  return plugin;
}

} // namespace

int main() {
  pyquokka::runtime::RuntimeEnvironment environment(32);
  auto const plugin = definition();
  auto const &component = plugin.components().at(0);

  amrex::Box const valid(amrex::IntVect(0), amrex::IntVect(15));
  amrex::FArrayBox state(amrex::grow(valid, 2), 1);
  std::mt19937_64 generator(20261222);
  std::uniform_real_distribution<amrex::Real> uniform(-1.0, 1.0);

  long faces = 0;
  for (int trial = 0; trial < 20; ++trial) {
    auto const q = state.array();
    amrex::LoopOnCpu(state.box(), [&](int i, int j, int k) {
      q(i, j, k) = uniform(generator);
    });
    // Both upwind directions on every axis, opposite signs across axes.
    amrex::Real const sign = trial % 2 == 0 ? 1.0 : -1.0;
    std::array<amrex::Real, AMREX_SPACEDIM> const velocity{
        AMREX_D_DECL(1.3 * sign, -0.7 * sign, 0.4 * sign)};

    std::array<amrex::FArrayBox, AMREX_SPACEDIM> expected;
    std::array<amrex::FArrayBox, AMREX_SPACEDIM> actual;
    std::vector<pyquokka::plugin::NamedFaceFluxView> fluxes;
    pyquokka::for_each_axis([&](auto axis_tag) {
      constexpr int dir = static_cast<int>(decltype(axis_tag)::value);
      auto const face_box = amrex::surroundingNodes(valid, dir);
      auto const scratch_box = amrex::grow(face_box, dir, 1);
      expected[dir].resize(face_box, 1);
      actual[dir].resize(face_box, 1);
      amrex::FArrayBox left(scratch_box, 1);
      amrex::FArrayBox right(scratch_box, 1);
      AdvectionFlux<static_cast<FluxDir>(dir)>(
          state.const_array(), left.array(), right.array(),
          expected[dir].array(), valid, velocity[dir]);
      fluxes.push_back({"org.example.scalar.cell_average@1",
                        pyquokka::RealFaceFluxView(
                            face_box, actual[dir].array(), 1, dir)});
    });

    std::vector<pyquokka::plugin::NamedCellReadView> const reads{
        {"org.example.scalar.cell_average@1",
         pyquokka::RealCellReadView(state.box(), state.const_array(), 1)}};
    pyquokka::plugin::RuntimeParameterValue velocity_value;
    velocity_value.name = "velocity";
    velocity_value.kind = pyquokka::plugin::ParameterKind::real_vector;
    velocity_value.real_vector = velocity;
    std::array const parameters{velocity_value};
    pyquokka::plugin::TaskContext context;
    context.task_id = "PlmAdvection";
    assert(component.invoke_rhs(reads, fluxes, {}, context, parameters) == 0);

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
      auto const want = expected[dir].const_array();
      auto const got = actual[dir].const_array();
      amrex::LoopOnCpu(expected[dir].box(), [&](int i, int j, int k) {
        // Tolerance only for compilers that contract the two loops differently.
        assert(std::abs(got(i, j, k) - want(i, j, k)) <= 1.0e-14);
        ++faces;
      });
    }
  }
  assert(faces > 0);
  std::cout << "documented kernels agree on " << faces << " faces\n";
  return 0;
}
