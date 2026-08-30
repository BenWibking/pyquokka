# Authoring an independent plugin

An independent plugin is a normal scikit-build-core Python distribution. Its
Python entry point locates the installed DSO and contains no physics contract or
numerical fallback:

```toml
[project.entry-points."pyquokka.plugins"]
"org.example.physics" = "example_plugin.plugin:descriptor"
```

At CMake configure time, ask the active Python runtime for the SDK prefix and
use the exact installed package:

```cmake
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
          "import pyquokka; print(pyquokka.sdk_prefix())"
  OUTPUT_VARIABLE PYQUOKKA_SDK_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(PyQuokkaSDK 0.1.0 EXACT CONFIG REQUIRED
  PATHS "${PYQUOKKA_SDK_PREFIX}/lib/cmake/PyQuokkaSDK"
  NO_DEFAULT_PATH)
target_link_libraries(my_plugin PRIVATE PyQuokka::PluginSDK)
```

Include `pyquokka/plugin.hpp`, embed exactly one manifest with
`PYQUOKKA_EMBED_MANIFEST`, keep implementation functions hidden, and export
only `pyquokka_register_plugin_v1` through `PYQUOKKA_PLUGIN`. Build components
with the high-level authoring types; the SDK lowers them to the versioned C ABI.
The contract is authoritative metadata for that same native implementation; do
not embed a JSON contract or a second kernel representation.

Integrator components receive a typed hierarchy request and append operations
through `ScheduleBuilder`. `Timestep` owns timestep subdivision and rejects
invalid ratios or overflow:

```cpp
void expand(pyquokka::plugin::IntegratorContext const &hierarchy,
            pyquokka::plugin::ScheduleBuilder &schedule) {
  auto const coarse = pyquokka::plugin::Timestep::coarse();
  schedule.begin_coarse_step()
      .fill_ghosts(0)
      .advance(0, coarse)
      .diagnostics()
      .steering_safe_point()
      .optional_checkpoint()
      .commit_coarse_step();
}

struct MyIntegrator;
auto component =
    pyquokka::plugin::Component::integrator_component<MyIntegrator>(
        "org.example:integrator", expand);
```

The SDK Adapter lowers each operation immediately to the v3 graph-builder ABI.
The compiler remains responsible for cross-node ordering, synchronization,
checkpoint, and flux-accounting invariants.

Numerical function-table entries receive SDK resolved-view types such as
`RealCellReadView`, `RealCellWriteView`, and `RealFaceFluxView`. Face-flux views
also identify their coordinate direction. Use their
AMReX `Box` and `Array4` accessors directly. Pointwise data traversal must use
`amrex::ParallelFor`; reductions should use AMReX reduction types rather than
host loops. Raw NumPy pointers belong only in the runtime adapter that constructs
the resolved views, never in a plugin kernel interface.

Diagnostic tasks are invoked once for the synchronized hierarchy. Each level
provides a read-only AMReX `MultiFab` alias for every declared read, an
`iMultiFab` whose value is one for cells included in the composite hierarchy,
and its `Geometry`. Perform the device and MPI reductions directly with AMReX:

```cpp
auto diagnostic = Component::diagnostic_component<MyDiagnostic>(
    "org.example:mass", DiagnosticDefinition({"mass"}));

diagnostic.task(
    Task("Mass")
        .reads({field.resource()})
        .scope(Scope::hierarchy)
        .requires_synchronized_hierarchy()
        .evaluate([field](DiagnosticInvocation const &call) {
          amrex::Real mass = 0.0;
          for (std::size_t n = 0; n < call.level_count(); ++n) {
            auto level = call.level(n);
            auto values = level.read(field);
            auto data = values.multifab().const_arrays();
            auto mask = level.included().const_arrays();
            mass += level.cell_volume() * amrex::ParReduce(
                amrex::TypeList<amrex::ReduceOpSum>{},
                amrex::TypeList<amrex::Real>{}, values.multifab(),
                amrex::IntVect(0),
                [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
                    -> amrex::GpuTuple<amrex::Real> {
                  return {mask[box](i, j, k) ? data[box](i, j, k) : 0.0};
                });
          }
          amrex::ParallelDescriptor::ReduceRealSum(mass);
          return DiagnosticResults{{"mass", mass}};
        }));
```

`ParReduce` is rank-local. Every rank enters a diagnostic callback once and
must execute the same AMReX/MPI collective sequence. Borrowed hierarchy data
must not be retained after the callback returns. Diagnostic state is copied
transactionally and remains an exact-size, trivially-copyable checkpoint byte
record; use `load_state<T>()` and `store_state(T)` when state is declared.

Editable/HPC source builds intentionally use the active SDK rather than a PEP
517 build-isolation environment:

```bash
python -m pip install -e . --no-build-isolation
pyquokka plugins doctor
```

Any public SDK-header change changes the SDK build ID. There is no compatibility
override: rebuild the SDK and every plugin together.
