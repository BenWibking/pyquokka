# PyQuokka

PyQuokka is an executable prototype of a typed physics-graph compiler and a
native adaptive-mesh-refinement runtime built on
[AMReX](https://amrex-codes.github.io/amrex/). Python describes a simulation
and supplies small initialization, refinement, and steering callbacks. C++
validates and lowers that description into a deterministic Execution Plan,
then owns the distributed mesh state, time integration, AMR synchronization,
diagnostics, and checkpoints.

The project is exploring whether explicit semantic Fields and constrained
resource effects can make multiphysics composition safer without moving
performance-critical execution into Python. It is a deliberately limited
prototype, not a production replacement for Quokka.

## Quick start

The reproducible development environment is managed by
[Pixi](https://pixi.sh/). From the repository root:

```bash
pixi install
pixi run test
pixi run inspect
pixi run run-example
```

These commands build the default one-dimensional native extension, run the
test suite, print the compiled Execution Plan for the AMR advection example,
and run that example. The run writes diagnostics and checkpoints under
`pyquokka-output/`; checkpoint directories are never silently overwritten.

The ideal-gas acoustic-wave example is another small one-dimensional case:

```bash
pixi run run-hydro
```

PyQuokka's native extension is compiled for one spatial dimension at a time.
To build and test the two-dimensional configuration:

```bash
pixi run install-2d
pixi run test-2d
pixi run pyquokka inspect examples/hydro_richtmeyer_meshkov.py --stage execution
pixi run pyquokka run examples/hydro_richtmeyer_meshkov.py
```

Re-run `pixi run install` before returning to one-dimensional cases or tests.

## A simulation case

A case is a Python file that defines exactly one `Simulation`. It selects
components by stable ID and refers to their Fields through the returned
component handles:

```python
import math
import pyquokka as qk

sim = qk.Simulation(
    dimension=1,
    domain=qk.Domain(
        cells=64,
        lower=(0.0,),
        upper=(1.0,),
        periodic=(True,),
    ),
    amr=qk.AMR(
        max_level=1,
        refinement_ratio=2,
        subcycling=True,
        max_grid_size=32,
    ),
    output_directory="output",
)

advection = sim.add(
    "org.pyquokka.advection:upwind",
    velocity=(1.0,),
    cfl=0.8,
)
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")
sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=advection.scalar,
    every=1,
)

@sim.initial_condition(advection.scalar)
def initialize(ctx):
    for block in ctx.blocks(include_ghosts=False):
        x = block.cell_centers(0)
        block.array[...] = 1.0 + 0.1 * ctx.xp.sin(2.0 * math.pi * x)

@sim.refinement_policy
def refine_middle(ctx):
    x = ctx.cell_centers(0)
    ctx.tag_where((x >= 0.25) & (x < 0.75))

sim.run(stop_time=1.0)
```

Callbacks receive local, callback-scoped views; complete AMR levels remain
distributed C++ `MultiFab`s. See
[`examples/advection_amr.py`](examples/advection_amr.py) for steering and
checkpoint requests, [`examples/hydro_acoustic.py`](examples/hydro_acoustic.py)
for Euler hydrodynamics, and
[`examples/hydro_richtmeyer_meshkov.py`](examples/hydro_richtmeyer_meshkov.py)
for a two-dimensional setup.

## Command-line interface

After `pixi run install`, use the CLI through `pixi run pyquokka`:

```bash
# Run a case, optionally overriding its stop time or restart path.
pixi run pyquokka run examples/advection_amr.py
pixi run pyquokka run examples/advection_amr.py --stop-time 0.5
pixi run pyquokka run examples/advection_amr.py --restart pyquokka-output/chk00005

# Inspect one native compiler stage.
pixi run pyquokka inspect examples/advection_amr.py --stage semantic
pixi run pyquokka inspect examples/advection_amr.py --stage resolved
pixi run pyquokka inspect examples/advection_amr.py --stage execution
pixi run pyquokka inspect examples/advection_amr.py --stage memory

# Discover components compiled into this extension.
pixi run pyquokka components list
pixi run pyquokka components inspect org.pyquokka.hydro:euler_hllc

# Verify checkpoint structure and provenance, optionally against a case.
pixi run pyquokka checkpoint verify pyquokka-output/chk00005
pixi run pyquokka checkpoint verify pyquokka-output/chk00005 --case examples/advection_amr.py
```

The stock extension contains:

| Kind | Component ID | Purpose |
| --- | --- | --- |
| Operator | `org.pyquokka.advection:upwind` | First-order scalar advection |
| Operator | `org.pyquokka.hydro:euler_hllc` | Ideal-gas Euler Transport Flux with PLM-HLLC reconstruction |
| Integrator | `org.pyquokka.integrator:subcycled_forward_euler` | Forward Euler with AMR subcycling |
| Integrator | `org.pyquokka.integrator:ssprk2` | Two-stage SSP-RK2 |
| Diagnostic | `org.pyquokka.diagnostic:conserved_mass` | Hierarchy-wide conserved-mass reduction |

## Architecture

Python is the case-description language, not the compiler or runtime. A case
selects compiled C++ components and registers leaf callbacks. The native
compiler lowers it through three inspectable forms:

1. The Semantic Graph records component instances, Fields, stable semantic
   types, capabilities, parameters, and callbacks.
2. The Resolved Graph introduces versioned Resources and AMR operations.
3. The Execution Plan binds storage, invocations, schedules, time values, and
   timestep constraints. It is the sole runtime input.

Physics Tasks are Method-of-Lines Operators: they evaluate an explicit
right-hand side from a Runge-Kutta Stage and do not own integration. They may
contribute either a face-centered Transport Flux, which participates in AMR
flux-register accounting and reflux, or a cell-centered Local Source, which
does not. The native stage update combines contributions and is the sole
creator of next state.

The C++ runtime owns ratio-two subcycling, temporal FillPatch, reflux,
average-down, dynamic regridding, diagnostic scheduling, safe-point steering,
MPI consensus, plotfiles, and restart. Checkpoints contain native AMReX data
plus the build identity, extension hash, component IDs, canonical Execution
Plan, case-script hash, hierarchy metadata, diagnostics, and steering history.
Incompatible restarts are rejected before field data are read.

See [`CONTEXT.md`](CONTEXT.md) for the domain vocabulary and
[`docs/architecture.md`](docs/architecture.md) for the detailed ownership and
execution model.

## Source plugins

Physics operators, integrators, and diagnostics use the versioned C++ source
interface under `pyquokka/source/v1`. They are compiled into the same native
extension as the compiler and runtime. There is no plugin binary ABI, dynamic
loader, entry-point discovery, or independently installable plugin wheel.

A custom build can add source directories with
`PYQUOKKA_EXTRA_PLUGIN_DIRS`:

```bash
CMAKE_ARGS="-DPYQUOKKA_EXTRA_PLUGIN_DIRS=/absolute/path/to/my-plugin" \
  python -m pip install . --no-build-isolation --force-reinstall
```

See [`docs/plugin-authoring.md`](docs/plugin-authoring.md) for the typed
authoring API, AMReX kernel requirements, and CMake integration.

## Implemented scope

The current runtime supports:

- one- and two-dimensional, double-precision CPU builds;
- periodic domains;
- at most two fine AMR levels with refinement ratio two;
- subcycled time integration and dynamic regridding;
- one packed, checkpointed, cell-centered state bundle with conservative
  cell-average transfer;
- synchronized diagnostics, plotfiles, steering, and exact-identity restart;
- MPI-distributed AMReX state.

Not yet implemented are three-dimensional builds, physical boundary
conditions, no-subcycling schedules, production GPU execution, implicit
solvers, checkpoint migration, or a Python-free executable frontend. The
stock hydro operator additionally omits PPM, dual energy, first-order flux
correction and retry, passive scalars, MHD, dust, and radiation.

Documents titled as proposals describe possible future designs rather than
current behavior.

## Development

```bash
# Default 1D build and Python test suite
pixi run test

# Two-rank runtime, restart, and CLI smoke tests
pixi run test-mpi

# 2D component and hydro tests
pixi run test-2d

# Build or serve the mdBook documentation
pixi run docs
pixi run docs-serve
```

The generated documentation is written to `book/`. Because build identity and
native contracts are dimension-specific, rebuild the active editable
extension after changing C++ headers, component sources, or the configured
dimension. Run one- and two-dimensional test subsets in separate processes.
