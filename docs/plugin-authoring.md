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

Include `pyquokka/plugin_abi.hpp`, embed exactly one manifest with
`PYQUOKKA_EMBED_MANIFEST`, keep implementation functions hidden, and export
only `pyquokka_register_plugin_v3`. Populate a
`pyquokka_component_contract_v3` and register it through the supplied typed
registry. The contract is authoritative metadata for that same native
implementation; do not embed a JSON contract or a second kernel
representation.

Integrator components implement `pyquokka_integrator_api_v3::expand` and append
`pyquokka_graph_node_v3` values through `pyquokka_graph_builder_v3`. Node kinds,
time points, levels, and timestep divisors are enums and integers checked by the
C++ compiler, not strings interpreted by Python.

Numerical function-table entries receive SDK resolved-view types such as
`RealCellReadView`, `RealCellWriteView`, and `RealFaceFluxView`. Face-flux views
also identify their coordinate direction. Use their
AMReX `Box` and `Array4` accessors directly. Pointwise data traversal must use
`amrex::ParallelFor`; reductions should use AMReX reduction types rather than
host loops. Raw NumPy pointers belong only in the runtime adapter that constructs
the resolved views, never in a plugin kernel interface.

Editable/HPC source builds intentionally use the active SDK rather than a PEP
517 build-isolation environment:

```bash
python -m pip install -e . --no-build-isolation
pyquokka plugins doctor
```

Any public SDK-header change changes the SDK build ID. There is no compatibility
override: rebuild the SDK and every plugin together.
