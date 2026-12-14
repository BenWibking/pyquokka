# Authoring a source plugin

PyQuokka plugins are C++ source extensions. The build compiles a plugin once
per compatible backend, alongside that backend's graph compiler and runtime.
PyQuokka does not define or load a plugin binary ABI. Adding a plugin therefore
rebuilds PyQuokka.

## Source interface

Include the major-versioned authoring interface:

```cpp
#include <pyquokka/source/v1/plugin.hpp>

namespace {

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;
  Plugin plugin("org.example.physics", "1.0.0");
  plugin.add(Component::operator_component("org.example.physics:operator"));
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
```

Source interface version 1 defines the current typed authoring model: `Field`,
`SemanticType`, `Resource`, `Task`, `Capability`, typed parameters,
`OperatorInvocation`, `ScheduleBuilder`, diagnostic hierarchy views, and AMReX
resolved views. During the prototype, the in-tree plugins migrate with breaking
source-interface changes. A mismatched requested version is rejected at CMake
configure time.

`Field` is the authoritative declaration for stored state. It combines a
semantic type identity with its storage schema:

```cpp
Field density("org.example.density.cell_average@1");
density.dimensions("mass_per_volume")
    .centering(Centering::cell, "cell_average")
    .persistence(Persistence::checkpointed)
    .conservation_role("conserved");

component.field(density);
```

Registering the field also registers its semantic type, ownership, storage
schema, and `field:` capability. Tasks refer to the same typed handle with
`density.resource()`, `density.next()`, `density.flux()`, and
`density.local_source()`. Use a standalone
`SemanticType` for non-field concepts such as services and diagnostic results.

## Fluxes and local sources

Physics Tasks contribute terms; the native stage update is the sole creator of
next state. Transport and source contributions are intentionally different
APIs:

```cpp
component
    .provides({Capability::flux(density)})
    .task(Task("TransportDensity")
              .method_of_lines()
              .reads({density})
              .contributes_flux({density.flux()})
              .footprint(-2, 2)
              .evaluate_rhs([density](OperatorInvocation const &call) {
                auto const &x1_flux = call.flux(density, 0);
                // Assign this invocation's numerical face flux.
                return 0;
              }));
```

A face flux represents transfer between control volumes and therefore enters
flux-register accounting and reflux. Do not discretize a transport divergence
as a Local Source.

```cpp
component
    .provides({Capability::physical_source(energy)})
    .task(Task("DepositEnergy")
              .method_of_lines()
              .reads({energy})
              .contributes_source({energy.local_source()})
              .footprint(0, 0)
              .evaluate_rhs([energy](OperatorInvocation const &call) {
                auto const &source = call.source(energy);
                // Assign this invocation's cell-local rate.
                return 0;
              }));
```

A Local Source is creation, destruction, or exchange within a control volume.
It requires explicit physical-source authority, must have zero spatial
footprint, and never enters a flux register. The v1 Local Source callback
cannot perform stencil or global-solve work. Such work needs a separately
prepared Field; scheduling Tasks that create transient preparation Fields is
deferred to a future source-interface revision.

Each callback receives private zeroed contribution scratch. Assign its fluxes
or sources rather than attempting to update next state or combine contributions
from other components. The runtime sums all scratch contributions and applies
the finite-volume stage update.

Numerical traversal must use AMReX execution primitives. Pointwise work uses
`amrex::ParallelFor`; reductions use AMReX reduction types and the required MPI
collectives. Borrowed views and hierarchy aliases remain callback-scoped.

## Testing physics operators

Every physics operator requires property-based tests. Example-based tests
alone are insufficient. A property test generates many admissible inputs,
including adversarial ones, checks that a stated invariant holds for every
input, and shrinks any failing input to a minimal counterexample.

State the properties an operator guarantees in a comment next to its
declaration, and test each one. The properties below apply wherever they are
meaningful for the operator:

- **Positivity.** A reconstruction method that claims positivity must turn
  positive cell data into positive face-centered values for the quantities it
  reconstructs. For example, PLM on density and pressure must produce
  positive face density and pressure with every supported limiter.
  Reconstructing primitive pressure preserves its positivity. Reconstructing
  total energy does not preserve the positivity of the derived pressure. A
  method that cannot guarantee positivity must say so explicitly.
- **Local boundedness.** With a TVD-limited reconstruction, each face value
  lies between the values of the two adjacent cells.
- **Consistency.** A numerical flux evaluated with identical left and right
  states equals the physical flux, `F(U, U) = f(U)`. A reconstruction of a
  uniform stencil returns the uniform state.
- **Symmetry.** Reflect the stencil by reversing its order and negating the
  normal velocity. This reverses the sign of the mass, energy, and
  transverse-momentum fluxes and leaves the normal-momentum flux unchanged.
  Every direction must agree after the corresponding rotation of the state.
- **Admissibility.** Primitive-to-conserved round trips, intermediate
  Riemann states, and stage updates at or below the CFL limit stay
  admissible.
- **Conservation.** A Local Update that exchanges energy or momentum between
  Fields preserves the declared totals to roundoff.

Put pointwise physics in host-callable free functions, as
`include/pyquokka/hydro/ideal_gas_hllc.hpp` does. This lets you test it
without an AMReX hierarchy. Also add a smaller number of property tests that
run the operator through the runtime. These cover stencil indexing, ghost
cells, and per-direction offsets.

Use Hypothesis for these tests, following the pattern in
`tests/test_hydro_properties.py`. Expose pointwise functions in batched form
in the backend’s test-only module (`src/python/testing_module.cpp`),
so one Python call evaluates a whole NumPy batch in C++. In each example,
Hypothesis draws a base state and a seed. NumPy scatters these into a few
thousand nearby states, and `hypothesis.target` steers the search toward the
smallest margin by which the property holds. A counterexample the property
tests find is pinned as an ordinary test, marked `xfail(strict=True)` until
it is fixed, so that every checkout reproduces it. The tests run with the
`default` Hypothesis profile on every commit. Set
`HYPOTHESIS_PROFILE=thorough` to run a longer search.

Runtime-level property tests follow `tests/test_runtime_properties.py`. Each
example runs a pair of short 2D simulations that must agree, then compares
their final plotfiles. Transposing the initial data must transpose the
result, which catches per-direction stencil-offset errors. Changing
`max_grid_size` must leave every bit of the result unchanged, which catches
ghost-cell and footprint errors. These tests need the 2D backend and run as
part of `nix flake check` (`python-2d`). Test every supported dimension in a
separate process. After `make`, select the 2D test bindings with:

```bash
python -m pytest -q --dimension 2 tests/test_hydro_properties.py tests/test_runtime_properties.py
```

Inputs for these tests must be generated at physical scales. Sample
quantities such as density and pressure log-uniformly across many decades,
and include near-vacuum states, large contrasts between neighboring cells,
and Mach numbers ranging from nearly zero to strongly supersonic. Uniform
sampling over a narrow range rarely reaches the inputs that fail.

## Adding a plugin to a build

A plugin source directory supplies `pyquokka-plugin.cmake`:

```cmake
find_package(MyDependency CONFIG REQUIRED)

pyquokka_add_source_plugin(
  SOURCE_INTERFACE 1
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/plugin.cpp"
  INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/include"
  LINK_LIBRARIES MyDependency::MyDependency)
```

By default, the registration applies to every enabled backend. To restrict a
plugin, add `DIMENSIONS` to the registration, for example:

```cmake
pyquokka_add_source_plugin(
  SOURCE_INTERFACE 1
  DIMENSIONS 2
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/planar.cpp")
```

`DIMENSIONS 1 2` explicitly supports both current dimensions. Each selected
target gets the corresponding `AMREX_SPACEDIM` definition, so C++ source and
`PYQUOKKA_COMPILED_PLUGIN` registration need no runtime dispatch. Keep the
same component IDs across dimensions; parameter shapes can specialize at
compile time. Only matching targets receive the registered sources, include
directories, link libraries, and provenance files. Any CMake commands outside
registration (such as `find_package`) still execute at configuration time.

Rebuild the PyQuokka wheel with that directory included:

```bash
CMAKE_ARGS="-DPYQUOKKA_EXTRA_PLUGIN_DIRS=/absolute/path/to/my-plugin" \
  python -m pip install . --no-build-isolation --no-deps --force-reinstall
```

Multiple directories are passed as a semicolon-separated CMake list. The
result is one customized `pyquokka` wheel that replaces the stock build; it is
not a separately installable plugin wheel. Use `pyquokka components list
--dimension 2` to inspect the 2D catalog, or `ComponentCatalog(2)` in Python.
Resolving a component absent from the selected catalog fails at simulation
compilation.

The stock `pip install pyquokka` wheel compiles the base Method-of-Lines
operators, integrators, and diagnostic sources from this repository.

Operator Tasks must call `.method_of_lines()`. Their callback evaluates a
spatial right-hand side from the supplied stage state; it must not embed a
predictor-corrector or CTU time update. Integrator plugins compose these Tasks
without knowing their physics identities.

## Stock ideal-gas hydro operator

`org.pyquokka.hydro:euler_hllc` provides a Quokka-derived, PLM-HLLC
Transport Flux for an ideal gamma-law Euler gas. It owns and exposes separate
`density`, three-component `momentum`, and `total_energy` Fields. Parameters
are `gamma` (default `5/3`) and steerable `cfl` (default `0.4`).

This first hydro component supports periodic one- and two-dimensional CPU
cases. Its primitive-variable PLM reconstruction uses Quokka's default Sweby
limiter. It intentionally does not yet provide Quokka's PPM reconstruction,
dual-energy update, first-order flux correction, retry policy, passive
scalars, physical boundary conditions, MHD, dust, or radiation coupling. The
stock hydro examples compose it with SSP-RK2.

Numerical code derived from Quokka is tracked in the plugin build identity and
retains the upstream MIT license in `LICENSES/Quokka-MIT.txt`.

## Provenance and restart

The build identity covers the source-interface headers, compiled plugin source
files, compiler, dimension, precision, backend, and AMReX version. Checkpoints
also record the installed native-extension hash, compiled component IDs,
execution-plan hash, and simulation-script hash. A mismatch is rejected before
field data are read.

## Integrator scheduling

Use `schedule.subcycled_amr(ExplicitMethod::forward_euler())` or
`schedule.subcycled_amr(ExplicitMethod::ssprk2())` in an integrator expansion
callback to select stage algebra while sharing the supported AMR schedule.
Custom `ExplicitMethod` stages use the same entry point. The builder takes its
hierarchy configuration from the callback's `IntegratorContext` and supports
zero to twenty fine levels with ratio-two subcycling. Each nested child step
is stored once between `BeginSubcycle` and `EndSubcycle` with a fixed repeat
count of two. The builder emits the complete coarse step, including
synchronization, diagnostics, steering, and checkpoint ordering;
do not append another coarse-step wrapper around this call.
