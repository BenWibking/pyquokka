# PyQuokka

PyQuokka is an experimental new version of Quokka built on
[AMReX](https://amrex-codes.github.io/amrex/). It combines a Python simulation
interface with a native C++ physics-graph compiler and adaptive-mesh-refinement
(AMR) runtime: Python describes the problem, while C++ validates and compiles
that description into a deterministic Execution Plan and owns all distributed
mesh state, time integration, AMR synchronization, diagnostics, and checkpoints.

PyQuokka is an active experimental prototype, not yet a production replacement
for Quokka.

## Core design features

1. **Strongly-typed operator composition** — Physics operators, integrators,
   and diagnostics declare semantic `Field`s, `Resource`s, capabilities,
   stencil footprints, and whether they contribute face-centered `Transport
   Flux`es (which enter AMR flux registers and reflux) or cell-centered `Local
   Source`s (which do not). The native C++ compiler checks these contracts and
   lowers them into a single inspectable Execution Plan before a step runs, so
   multiphysics components cannot silently overwrite state or violate
   conservation accounting.

2. **Property-based testing** — Physics operators and the runtime are tested
   with [Hypothesis](https://hypothesis.readthedocs.io/) against physical and
   numerical invariants—positivity, local boundedness, flux consistency,
   directional symmetry, admissibility, conservation, and grid-decomposition
   invariance (`max_grid_size` independence)—sampling across orders of
   magnitude in state space and shrinking failures to minimal counterexamples.

3. **Unified development, CI, and production environments** — One Nix flake
   ([`flake.nix`](flake.nix)) defines the local development shell (`nix
   develop`), the hermetic CI suite (`nix flake check`), and an HPC-ready
   OCI/Apptainer container image (`nix build .#oci-image`) with support for all
   dimensions, backed by prebuilt AMReX and MPICH binaries on Cachix. The same
   toolchain and dependencies run on laptops, in GitHub Actions, and on clusters.

4. **Runtime selection of dimensionality and all physics options with a unified
   Python input file and problem generator** — Instead of compiling a separate
   C++ executable per problem, dimensionality, or physics combination, a single
   Python script configures the spatial dimension, mesh, AMR hierarchy, physics
   operators, time integrator, diagnostics, initial conditions, refinement
   criteria, and live steering at runtime. The only compile-time options are
   floating-point precision and target hardware (with `make 1d` / `make 2d`
   available locally to reduce development build times). All
   performance-critical kernels and distributed `MultiFab` state remain in
   compiled C++.

## Quick start

> **One-time setup:** Follow the [Nix setup guide](docs/nix-setup.md) to
> install Lix or configure an existing Nix installation. The installer enables
> flakes and the `pyquokka` Cachix binary cache so AMReX and MPICH can
> download prebuilt instead of compiling from source.

Enter the development shell and build an editable installation containing both
1D and 2D native backends:

```bash
nix develop
make
```

Python edits take effect immediately; rerun `make` after changing C++ code.
(`make 1d` or `make 2d` builds a single dimension for faster iteration.)

Run the test suite, inspect a compiled Execution Plan, and run an example:

```bash
python -m pytest -q
pyquokka inspect examples/advection_amr.py --stage execution
pyquokka run examples/advection_amr.py
```

Try the 1D Euler acoustic-wave case or the 2D Richtmyer–Meshkov case from the
same installation without rebuilding:

```bash
pyquokka run examples/hydro_acoustic.py
pyquokka run examples/hydro_richtmeyer_meshkov.py
```

## A unified Python simulation case

One Python file serves as both the input file and the problem generator—selecting
compiled C++ components by ID and providing small, local callbacks for initial
conditions, refinement, and steering:

```python
import math
import pyquokka as qk

sim = qk.Simulation(
    dimension=1,
    domain=qk.Domain(cells=64, lower=(0.0,), upper=(1.0,), periodic=(True,)),
    amr=qk.AMR(max_level=1, refinement_ratio=2, subcycling=True, max_grid_size=32),
    output_directory="output",
)

advection = sim.add("org.pyquokka.advection:upwind", velocity=(1.0,), cfl=0.8)
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")
sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=advection.scalar,
    every=1,
)

@sim.initial_condition(advection.scalar)
def initialize(ctx):
    for block in ctx.blocks(include_ghosts=False):
        x = block.cell_centers("x")
        block.array[...] = 1.0 + 0.1 * ctx.xp.sin(2.0 * math.pi * x)

@sim.refinement_policy
def refine_middle(ctx):
    for block in ctx.blocks():
        x = block.cell_centers("x")
        block.tag_where((x >= 0.25) & (x < 0.75))

sim.run(stop_time=1.0)
```

See [`examples/advection_amr.py`](examples/advection_amr.py),
[`examples/hydro_acoustic.py`](examples/hydro_acoustic.py), and
[`examples/hydro_richtmeyer_meshkov.py`](examples/hydro_richtmeyer_meshkov.py)
for complete examples.

## Common commands

```bash
# Run, override stop time, or restart from a checkpoint
pyquokka run examples/advection_amr.py --stop-time 0.5
pyquokka run examples/advection_amr.py --restart pyquokka-output/chk00005

# Inspect compiler stages (semantic, resolved, execution, memory)
pyquokka inspect examples/hydro_acoustic.py --stage execution

# Compile without running and open the interactive Execution Plan in a browser.
# The CLI prints the temporary HTML path. Use -o to choose a permanent location.
pyquokka flowchart examples/advection_amr.py

# Save the self-contained page without launching a browser (e.g. on a cluster)
pyquokka flowchart examples/advection_amr.py --no-open -o plan.html

# List or inspect compiled C++ components for a backend
pyquokka components list --dimension 2
pyquokka components inspect org.pyquokka.hydro:euler_hllc --dimension 2

# Verify checkpoint structure and provenance
pyquokka checkpoint verify pyquokka-output/chk00005 --case examples/advection_amr.py
```

## Testing and HPC deployment

```bash
# Native C++ unit tests (1D and 2D)
cmake --build --preset all-tests && ctest --preset all-release

# Python + Hypothesis property-based tests (1D and 2D run in separate processes)
python -m pytest -q
python -m pytest -q --dimension 2 tests/test_components.py tests/test_hydro.py \
  tests/test_hydro_properties.py tests/test_runtime_properties.py

# Multi-rank MPI smoke tests
mpiexec -n 2 python tests/mpi_smoke.py
python tests/mpi_cli_smoke.py

# Full hermetic CI check suite (1D/2D C++, Python, and docs)
nix flake check
```

For HPC clusters, CI publishes a single Linux OCI image built from `flake.nix`
to GHCR containing all supported dimensions, ready to run directly with
Apptainer (with MPICH-ABI-compatible host MPI override via `LD_LIBRARY_PATH` /
bind mounts). The Python case file selects the dimension at runtime:

```bash
apptainer pull docker://ghcr.io/<owner>/pyquokka:latest
apptainer exec pyquokka_latest.sif pyquokka run examples/advection_amr.py
apptainer exec pyquokka_latest.sif pyquokka run examples/hydro_richtmeyer_meshkov.py
```

## Current scope

Implemented today:
- 1D and 2D double-precision CPU builds with MPI-distributed AMReX state
- Periodic, outflow and reflecting boundaries, and bounded ratio-2 AMR subcycles (`max_level` 0–20) with
  dynamic regridding. See [depth and resource limits](docs/architecture.md#amr-subcycles).
- Built-in operators (`org.pyquokka.advection:upwind`,
  `org.pyquokka.hydro:euler_hllc` with PLM-HLLC), integrators
  (`subcycled_forward_euler`, `ssprk2`), and diagnostics (`conserved_mass`)
- Synchronized diagnostics, plotfiles, live steering, and exact-identity
  checkpoint/restart

Not yet implemented: 3D builds, non-periodic physical boundary conditions,
production GPU execution, implicit solvers, PPM reconstruction, dual energy,
passive scalars, MHD, dust, and radiation.

## Documentation

### User guide

- [`docs/introduction.md`](docs/introduction.md) — Overview, audience map, and
  prototype scope
- [`docs/user/quickstart.md`](docs/user/quickstart.md) — First steps and
  running the included 1D/2D examples
- [`docs/nix-setup.md`](docs/nix-setup.md) — One-time Nix/Lix and Cachix setup
  for macOS and Linux
- [`docs/user/hpc-and-containers.md`](docs/user/hpc-and-containers.md) —
  Running on HPC clusters with Apptainer and host MPICH ABI override
- [`docs/user/writing-simulations.md`](docs/user/writing-simulations.md) —
  Python simulation API, callbacks, refinement policies, and live steering
- [`docs/user/built-in-components.md`](docs/user/built-in-components.md) —
  Stock physics operators, time integrators, and diagnostics
- [`docs/user/cli-and-outputs.md`](docs/user/cli-and-outputs.md) — CLI
  reference, plotfiles, and exact-provenance checkpoint/restart

### Developer guide

- [`docs/architecture.md`](docs/architecture.md) — Compiler stages, ownership
  boundaries, and runtime execution model
- [`docs/developer/glossary.md`](docs/developer/glossary.md) /
  [`CONTEXT.md`](CONTEXT.md) — Authoritative domain vocabulary and invariants
- [`docs/architecture-comparison.md`](docs/architecture-comparison.md) — How
  PyQuokka compares with Quokka, Uintah, and Parthenon
- [`docs/quokka-bug-classification.md`](docs/quokka-bug-classification.md) —
  Historical Quokka bugs (2025–2026) and design lessons for PyQuokka contracts
- [`docs/developer/building-and-testing.md`](docs/developer/building-and-testing.md) —
  CMake presets, C++/Python/Hypothesis/MPI test suites, and PR expectations
- [`docs/plugin-authoring.md`](docs/plugin-authoring.md) — Writing compiled
  C++ source plugins and property-based operator tests
- [`docs/developer/nix-patches-for-forks.md`](docs/developer/nix-patches-for-forks.md) —
  Providing and composing Nix patch overlays for forks without upstream PRs
- [`docs/adr/overview.md`](docs/adr/overview.md) — Architecture Decision Records
- [`RISKS.md`](RISKS.md) — Known risks and caveats in the prototype

The documentation is published at <https://benwibking.github.io/pyquokka/>.
Build or preview the full documentation book locally with `mdbook build` or
`mdbook serve --open`.
