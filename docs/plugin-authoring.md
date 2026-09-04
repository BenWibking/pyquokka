# Authoring a source plugin

PyQuokka plugins are C++ source extensions. They are compiled into the same
native extension as the graph compiler and runtime; PyQuokka does not define or
load a plugin binary ABI. Adding a plugin therefore rebuilds PyQuokka.

## Source interface

Include the major-versioned authoring interface:

```cpp
#include <pyquokka/source/v1/plugin.hpp>

namespace {

struct MyComponent;

pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;
  Plugin plugin("org.example.physics", "1.0.0");
  plugin.add(Component::operator_component<MyComponent>(
      "org.example.physics:operator"));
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

Rebuild the PyQuokka wheel with that directory included:

```bash
CMAKE_ARGS="-DPYQUOKKA_EXTRA_PLUGIN_DIRS=/absolute/path/to/my-plugin" \
  python -m pip install . --no-build-isolation --force-reinstall
```

Multiple directories are passed as a semicolon-separated CMake list. The
result is one customized `pyquokka` wheel that replaces the stock build; it is
not a separately installable plugin wheel.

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
zero to two fine levels with ratio-two subcycling. It emits the complete coarse
step, including synchronization, diagnostics, steering, and checkpoint ordering;
do not append another coarse-step wrapper around this call.
