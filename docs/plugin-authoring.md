# Plugin authoring and operator testing

PyQuokka plugins are C++ **source extensions**. The build compiles each plugin
once per compatible native backend (`1D` and `2D`) alongside that backend's
graph compiler and runtime. PyQuokka does not define or load a plugin binary
ABI; adding or editing a plugin rebuilds PyQuokka.

> **Important warning before reading in-tree plugins:** The prototype plugins
> under [`plugins/`](https://github.com/BenWibking/pyquokka/tree/main/plugins)
> are **not approved style references**. Read
> [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md) and
> [`plugins/README.md`](https://github.com/BenWibking/pyquokka/blob/main/plugins/README.md)
> before adapting any existing plugin. Do not copy patterns from nearby plugins
> until a domain expert approves and labels a canonical example here and in
> [`AGENTS.md`](https://github.com/BenWibking/pyquokka/blob/main/AGENTS.md).

For user-facing documentation of the built-in operators, integrators, and
diagnostics, see [Built-in components](user/built-in-components.md).

## Source interface (`pyquokka/source/v1`)

Include the major-versioned authoring header and register a factory function
with `PYQUOKKA_COMPILED_PLUGIN`:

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

Source interface v1 defines the current typed authoring model: `Field`,
`SemanticType`, `Resource`, `Task`, `Capability`, typed parameters,
`OperatorInvocation`, `ScheduleBuilder`, `DiagnosticDefinition`,
`DiagnosticInvocation`, and resolved AMReX views. During the prototype, in-tree
plugins migrate with breaking source-interface changes. A mismatched requested
version is rejected at CMake configure time.

### Declaring Fields and Semantic Types

`Field` is the authoritative declaration for stored mesh state. It combines a
Semantic Type identity with its storage schema:

```cpp
Field density("org.example.density.cell_average@1");
density.dimensions("mass_per_volume")
    .centering(Centering::cell, "cell_average")
    .persistence(Persistence::checkpointed)
    .conservation_role("conserved");

component.field(density);
```

Registering a `Field` automatically registers its Semantic Type, ownership,
storage schema, and `field:` capability. Tasks reference the same typed handle
with `density.resource()`, `density.next()`, `density.flux()`, and
`density.local_source()`. Use a standalone `SemanticType` for non-Field
concepts such as services and diagnostic outputs.

## Writing physics operators

Every operator Task must be a **Method-of-Lines Operator**—call
`.method_of_lines()` on the `Task`. Its callback evaluates a spatial right-hand
side from one supplied Runge-Kutta Stage; it must not embed a predictor-corrector
or CTU time update. Integrator plugins compose operator Tasks without knowing
their physics identities.

### Transport Fluxes vs. Local Sources

Physics Tasks contribute terms; the native stage update is the sole creator of
a Field's next Resource. Transport and source contributions use intentionally
distinct APIs (see
[ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md)):

```cpp
// Conservative face-centered Transport Flux (enters AMR flux registers & reflux)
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

A **Transport Flux** represents transfer between control volumes and therefore
enters flux-register accounting and coarse-fine reflux. Never discretize a
transport divergence as a Local Source.

```cpp
// Cell-local source term (never enters flux registers)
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

A **Local Source** represents creation, destruction, or exchange within a
control volume. It requires explicit `Capability::physical_source(...)`
authority, must declare zero spatial footprint (`footprint(0, 0)`), and never
enters a flux register. The v1 Local Source callback cannot perform stencil or
global-solve work; scheduling Tasks that create transient preparation Fields is
deferred to a future source-interface revision.

### Kernel rules and execution primitives

- **Private zeroed scratch:** Each callback receives private, zeroed
  contribution scratch. Assign its fluxes or sources rather than attempting to
  update next state or combine contributions from other components. The runtime
  reduces all scratch contributions and applies the finite-volume stage update.
- **AMReX primitives:** Pointwise loops must use `amrex::ParallelFor`;
  reductions must use AMReX reduction types and the required MPI collectives.
- **Callback-scoped views:** Borrowed views and hierarchy aliases are valid only
  for the duration of the callback.
- **CPU targets today:** Target the supported 1D and 2D CPU backends. GPU
  execution and 3D are deferred—do not infer GPU or 3D support from device
  annotations or successful host compilation.
- **Document guarantees next to the declaration:** State the operator's
  guarantees, valid input range, and limitations in a comment right beside its
  declaration.

## Writing integrators and diagnostics

### Integrator scheduling

Integrator plugins declare only generic stage algebra and do not name physics
components, Fields, or Tasks. Use `ScheduleBuilder::subcycled_amr(...)` inside
an integrator expansion callback to share the validated AMR schedule while
selecting stage algebra:

```cpp
void expand(pyquokka::plugin::IntegratorContext const &,
            pyquokka::plugin::ScheduleBuilder &schedule) {
  schedule.subcycled_amr(pyquokka::plugin::ExplicitMethod::ssprk2());
}
```

- Built-in stage methods include `ExplicitMethod::forward_euler()` and
  `ExplicitMethod::ssprk2()`; custom `ExplicitMethod` tableaus use the same
  entry point.
- The builder reads hierarchy configuration from `IntegratorContext` and
  supports `max_level` `0` through `20` with ratio-2 subcycling, emitting each
  nested fine step once between `BeginSubcycle` and `EndSubcycle` with a fixed
  repeat count of `2` (see [ADR 0002](adr/0002-bounded-amr-subcycles.md)).
- `subcycled_amr` emits the complete coarse step—including regridding, reflux,
  average-down, diagnostics, steering, checkpoint, and coarse commit. Do not
  wrap it in another coarse-step schedule.

### Diagnostics

Diagnostic plugins declare `Component::diagnostic_component(...)` with a
`DiagnosticDefinition` listing result names and any optional opaque POD restart
state (`load_state<T>()` / `store_state(state)`). Their Task declares
`Scope::hierarchy` and `.requires_synchronized_hierarchy()`, reads levels and
coverage masks via `DiagnosticInvocation` (`invocation.level(i)`,
`level.included()`), and owns any required MPI reductions.

## Testing physics operators

Every physics operator requires **property-based tests**—example-based tests
alone are insufficient. A change that adds or modifies an operator is not done
until those tests exist and pass.

A property test generates many admissible inputs—including adversarial edge
cases—checks that each claimed invariant holds for every input, and shrinks any
failing input to a minimal counterexample.

### Required invariants and accuracy evidence

State every invariant an operator guarantees next to its declaration and test
each one wherever applicable:

- **Positivity:** A reconstruction method claiming positivity must turn positive
  cell data into positive face-centered values for the quantities it
  reconstructs (for example, PLM on primitive density and pressure with every
  supported limiter; note that reconstructing total energy does not guarantee
  positive derived pressure). A method that cannot guarantee positivity must say
  so explicitly.
- **Local boundedness:** With a TVD-limited reconstruction, each face value lies
  between the values of the two adjacent cells.
- **Consistency:** A numerical flux evaluated with identical left and right
  states equals the physical flux, `F(U, U) = f(U)`. A reconstruction of a
  uniform stencil returns the uniform state unchanged.
- **Symmetry:** Reflecting a stencil (reversing cell order and negating normal
  velocity) reverses the sign of mass, energy, and transverse-momentum fluxes
  while leaving the normal-momentum flux unchanged. Rotating the state across
  coordinate directions produces the corresponding rotated flux.
- **Admissibility:** Primitive-to-conserved round trips, intermediate Riemann
  states, and stage updates at or below the CFL limit remain admissible.
- **Conservation:** A local exchange between Fields preserves declared totals to
  roundoff.

For new or changed numerical methods, also include an **accuracy test** against
an independent reference or expected convergence rate, and explicitly name an
incorrect implementation that the test would catch.

### Structuring kernel and runtime property tests

1. **Isolate pointwise physics in host-callable free functions** (as
   [`include/pyquokka/hydro/ideal_gas_hllc.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/hydro/ideal_gas_hllc.hpp)
   does) so they can be tested without building an AMReX hierarchy.
2. **Expose batched bindings in the test-only module**
   (`src/python/testing_module.cpp`) so one Python call evaluates a full NumPy
   batch in C++.
3. **Write Hypothesis tests following `tests/test_hydro_properties.py`:**
   - Generate inputs at **physical scales**: sample quantities such as density
     and pressure log-uniformly across many decades, include near-vacuum states,
     large contrasts across neighboring cells, and Mach numbers ranging from
     near zero to strongly supersonic. Uniform sampling over a narrow range
     rarely reaches failing inputs.
   - Draw a base state and seed, scatter into a batch with NumPy, and use
     `hypothesis.target` to steer search toward the smallest safety margin.
   - Pin every discovered counterexample as a deterministic regression test
     (marked `xfail(strict=True)` until fixed). Never weaken tolerances, exclude
     admissible inputs, or add floors/clipping just to make a test pass.
   - Tests run with the `default` Hypothesis profile on every commit; set
     `HYPOTHESIS_PROFILE=thorough` for a deeper search.
4. **Add runtime-level property tests following `tests/test_runtime_properties.py`:**
   - Run paired short 2D simulations and compare final plotfiles.
   - **Transpose equivariance:** transposing initial data must transpose the
     result, catching per-direction stencil-offset bugs.
   - **Box-decomposition invariance:** changing `max_grid_size` must leave the
     result bit-for-bit identical, catching ghost-cell and footprint bugs.
   - Test every supported dimension in its own process:

     ```bash
     python -m pytest -q --dimension 2 \
       tests/test_hydro_properties.py tests/test_runtime_properties.py
     ```

### Porting operators from Quokka

When porting numerical code from Quokka:

- Record the upstream commit hash, source file paths, intentional omissions, and
  numerical differences alongside the code.
- Compare against Quokka on a shared test problem.
- Retain the upstream MIT license notice in
  [`LICENSES/Quokka-MIT.txt`](https://github.com/BenWibking/pyquokka/blob/main/LICENSES/Quokka-MIT.txt).

## Adding an external plugin to a custom build

An external plugin source directory supplies a `pyquokka-plugin.cmake` file:

```cmake
find_package(MyDependency CONFIG REQUIRED)

pyquokka_add_source_plugin(
  SOURCE_INTERFACE 1
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/plugin.cpp"
  INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/include"
  LINK_LIBRARIES MyDependency::MyDependency)
```

By default, registration applies to every enabled dimension backend. Restrict
dimensions explicitly with `DIMENSIONS`:

```cmake
pyquokka_add_source_plugin(
  SOURCE_INTERFACE 1
  DIMENSIONS 2
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/planar.cpp")
```

- `DIMENSIONS 1 2` explicitly selects both current dimensions.
- Each matching target compiles with its `AMREX_SPACEDIM` macro, so C++ source
  and `PYQUOKKA_COMPILED_PLUGIN` registration need no runtime dimension
  dispatch. Keep identical component IDs across dimensions; specialize parameter
  shapes at compile time.
- Only matching targets receive the registered sources, include directories,
  link libraries, and provenance records. Top-level CMake commands outside
  `pyquokka_add_source_plugin` (such as `find_package`) still run at configure
  time.

Rebuild a customized `pyquokka` wheel containing one or more extra directories
(passed as a semicolon-separated CMake list):

```bash
CMAKE_ARGS="-DPYQUOKKA_EXTRA_PLUGIN_DIRS=/absolute/path/to/my-plugin" \
  python -m pip install . --no-build-isolation --no-deps --force-reinstall
```

The output replaces the stock `pyquokka` wheel; there is no separately
installable plugin wheel. Inspect the resulting catalog with
`pyquokka components list --dimension 2` or `ComponentCatalog(2)` in Python.
Resolving a component absent from the selected dimension's catalog fails at
simulation compilation.

## Provenance and restart impact

The backend build identity hashes the source-interface headers, **all** compiled
plugin source files (including comments), compiler, AMReX version, dimension,
precision, and backend. Checkpoints also record the installed native-extension
SHA-256, compiled component IDs, Execution Plan hash, and simulation-script
hash. Any mismatch is rejected before field data are read—so even a comment edit
in a compiled plugin changes the build identity and invalidates existing
checkpoints.
