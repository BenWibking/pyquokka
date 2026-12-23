# Building and testing

This page covers local C++ and Python builds, CMake presets, the unit,
property-based, and MPI test suites, hermetic Nix checks, and documentation
builds.

If you have not installed Nix/Lix and configured the `pyquokka` Cachix cache
yet, start with [Nix and Lix setup (macOS and Linux)](../nix-setup.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `include/pyquokka/` | Public C++ headers: structured contract types (`contracts.hpp`), typed views (`resolved_view.hpp`), `source/v1/` (source-plugin interface, nominal quantities, typed coordinates), domain constitutive seam (`physics/hydro.hpp`), and host-callable physics functions (`hydro/ideal_gas_hllc.hpp`). |
| `src/common/` | Shared C++ value types and serialization utilities. |
| `src/compiler/` | Native Semantic Graph, Resolved Graph, Execution Plan compiler, contract/schedule validators, and canonical hashing. |
| `src/runtime/` | `AmrHierarchy`, `RunSession`, flux registers, checkpoint/restart, parameter store, diagnostics, and logging. |
| `src/python/` | `nanobind` C++ extensions (`_native_1d`, `_native_2d`) and batched test bindings (`_testing_1d`, `_testing_2d`). |
| `plugins/` | In-tree C++ source plugins (operators, integrators, diagnostics). **Prototype code—not style references** (see [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md)). |
| `python/pyquokka/` | Python case-description API, CLI, compiler inspection, flowchart renderer, and callback adapters. |
| `examples/` | End-to-end 1D and 2D Python simulation cases. |
| `tests/` | C++ unit tests (`tests/cpp/`), Python tests, Hypothesis property tests, and MPI smoke tests. |
| `docs/` | mdBook documentation source and ADRs (`docs/adr/`). |

## Editable local builds

Enter the Nix development shell and run `make`:

```bash
nix develop
make
```

`make` performs an editable `pip install` using `scikit-build-core` and the
`all-release` CMake preset (building both 1D and 2D backends with the
`_testing` modules enabled into `build/all-release`).

- **Python-only edits** take effect immediately with no rebuild.
- **C++ edits** require rerunning `make`.
- For faster iteration on one dimension, run `make 1d` (`1d-release`) or
  `make 2d` (`2d-release`).

### CMake presets

[`CMakePresets.json`](https://github.com/BenWibking/pyquokka/blob/main/CMakePresets.json)
provides release, debug, and test presets backed by Ninja:

- Configure presets: `all-release`, `1d-release`, `1d-debug`, `2d-release`,
  `2d-debug`
- Build presets: `all-release`, `all-tests`, `1d-release`, `1d-debug`,
  `1d-tests`, `2d-release`, `2d-debug`, `2d-tests`
- Test presets: `all-release`, `1d-release`, `1d-debug`, `2d-release`,
  `2d-debug`

## Running tests

### Native C++ unit tests (1D and 2D)

```bash
cmake --build --preset all-tests
ctest --preset all-release
```

This runs the native compiler-contract, plugin-authoring, execution-runtime,
hydro, documentation-example, abort/MPI-abort, fatal-error raise-policy,
contract-audit, `stencil-offset-compile-fail`, and `zero-overhead-codegen`
checks for both 1D and 2D. (Native C++ tests compile with `-UNDEBUG`, so debug
contract sentinel auditing is enabled automatically.)

For a single dimension (for example, 2D debug):

```bash
cmake --preset 2d-debug
cmake --build --preset 2d-debug --target pyquokka_cpp_tests
ctest --preset 2d-debug
```

To enable NaN contract sentinel auditing during release-build Python tests or
CLI runs, set `PYQUOKKA_AUDIT_CONTRACTS=1` in the environment (also exercised
directly in `tests/test_hydro.py::test_stock_operators_pass_contract_audit`).

### Python unit and Hypothesis property tests

Because each Python process binds a single AMReX dimension, run 1D and 2D test
suites in separate `pytest` processes:

```bash
# Full 1D Python suite (default dimension is 1)
python -m pytest -q

# 2D component, hydro, and runtime property tests
python -m pytest -q --dimension 2 \
  tests/test_components.py \
  tests/test_hydro.py \
  tests/test_hydro_properties.py \
  tests/test_runtime_properties.py
```

Hypothesis property tests run with the `default` profile on every commit. Use
`HYPOTHESIS_PROFILE=thorough` for a deeper search before merging numerical
changes:

```bash
HYPOTHESIS_PROFILE=thorough python -m pytest -q --dimension 2 \
  tests/test_hydro_properties.py tests/test_runtime_properties.py
```

### Multi-rank MPI tests

```bash
mpiexec -n 2 python tests/mpi_smoke.py
python tests/mpi_cli_smoke.py
```

On Linux environments without RDMA hardware (such as cloud VMs or GitHub
runners), export `FI_PROVIDER=tcp` so MPICH/libfabric uses TCP.

### Full hermetic CI check suite

Run the exact checks executed by GitHub Actions (building `pyquokka`, `docs`,
`cpp-1d`, `cpp-2d`, `python-1d`, `python-2d`, and on Linux `hpc-mpi-abi`):

```bash
nix flake check
```

## Building and previewing the documentation

The mdBook configuration lives in
[`book.toml`](https://github.com/BenWibking/pyquokka/blob/main/book.toml) with
sources in `docs/` and output in `book/`. Inside `nix develop`:

```bash
# Build static HTML into book/
mdbook build

# Live-reload local preview in your browser
mdbook serve --open

# Or build hermetically through Nix (same derivation as CI)
nix build .#docs
```

Pushes to `main` that change the documentation publish it to
<https://benwibking.github.io/pyquokka/> through
[`.github/workflows/docs.yml`](https://github.com/BenWibking/pyquokka/blob/main/.github/workflows/docs.yml).

## Contribution and review checklist

Before opening a pull request, read
[`AGENTS.md`](https://github.com/BenWibking/pyquokka/blob/main/AGENTS.md),
[`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md), and
the [PR checklist](https://github.com/BenWibking/pyquokka/blob/main/.github/pull_request_template.md):

- **Keep changes focused:** One numerical change per PR; separate mechanical
  refactors from changes in numerical behavior.
- **Require a concrete consumer:** Every new framework abstraction should land
  with a concrete physics consumer and its tests unless a maintainer approves a
  staged plan.
- **Report exact verification coverage:** State the dimensions, MPI rank counts,
  and AMR/regridding configurations you actually ran, along with any gaps.
- **Flag Execution Plan or restart-identity changes:** Any change to canonical
  serialization, public headers under `include/pyquokka/`, or compiled plugin
  sources—including **comments** in `plugins/*.cpp`—changes the build identity
  and invalidates existing checkpoints.
- **Obtain domain-expert review for numerical changes:** Property tests and
  independent accuracy/convergence checks are mandatory for every added or
  modified physics operator (see
  [Testing physics operators](../plugin-authoring.md#testing-physics-operators)).
