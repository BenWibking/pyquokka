# Writing a simulation case

In PyQuokka, a single Python file serves as both the input file and the problem
generator. You do not compile a separate executable per problem, physics
combination, or dimensionality: the script selects compiled C++ components by
ID, configures the domain and AMR hierarchy, registers small local Python
callbacks, and invokes `sim.run(...)`.

## Complete minimal example

```python
import math
from pathlib import Path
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
        regrid_interval=None,
    ),
    output_directory=Path("pyquokka-output"),
    plot_interval=10,
)

advection = sim.add("org.pyquokka.advection:upwind", velocity=(1.0,), cfl=0.8)
sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")
mass = sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=advection.scalar,
    every=1,
)

@sim.initial_condition(advection.scalar)
def initialize_scalar(ctx):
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

> **Case-file convention for the CLI:** A file passed to `pyquokka run`,
> `pyquokka inspect`, or `pyquokka flowchart` must define **exactly one**
> `qk.Simulation` object at module scope. When loaded through the CLI, the
> script's `sim.run(...)` call is intercepted to record default options (such as
> `stop_time`), which CLI flags like `--stop-time` and `--restart` can override.
> You can also run the script directly with `python my_case.py`.

## Configuring `Simulation`, `Domain`, and `AMR`

### `qk.Simulation`

```python
sim = qk.Simulation(
    dimension=2,
    domain=...,
    amr=...,
    output_directory="output",   # default: "."
    plot_interval=100,           # default: None (no plotfiles written)
)
```

- `dimension`: `1` or `2`. Selects the native AMReX backend at compile time.
- `domain`: a `qk.Domain` instance describing the base grid.
- `amr`: a `qk.AMR` instance describing refinement and grid decomposition.
- `output_directory`: directory for plotfiles (`pltNNNNN`) and checkpoints
  (`chkNNNNN`).
- `plot_interval`: optional positive integer. When set, PyQuokka writes an
  initial plotfile (`plt00000`) at step 0 and a plotfile every `plot_interval`
  coarse steps.

### `qk.Domain`

```python
# 1D: cells may be an int or a 1-tuple
domain_1d = qk.Domain(cells=128, lower=(0.0,), upper=(1.0,), periodic=(True,))

# 2D: all tuples have length 2
domain_2d = qk.Domain(
    cells=(256, 256),
    lower=(-0.3, -0.3),
    upper=(0.3, 0.3),
    periodic=(True, True),
)
```

- Every tuple (`cells`, `lower`, `upper`, `periodic`) must match `dimension`.
- All cell counts must be positive and `upper[d] > lower[d]` on every axis.
- An axis that is not periodic needs a (lower, upper) pair in `boundaries`:

  ```python
  # A tube: a wall on the left, open on the right, periodic in y.
  tube = qk.Domain(
      cells=(256, 64),
      lower=(0.0, 0.0),
      upper=(4.0, 1.0),
      periodic=(False, True),
      boundaries=((qk.Boundary.REFLECTING, qk.Boundary.OUTFLOW), None),
  )
  ```

  - `OUTFLOW` lets gas leave and never lets it in: the inward mass flux is exactly
    zero. Where gas next to the boundary moves inward, the side acts as a wall.
    Supersonic flow leaves cleanly. Subsonic waves partly reflect, so keep the
    boundary away from the region of interest. The operator needs a momentum
    Field, so scalar advection cannot use it.
  - `REFLECTING` is a frictionless wall. No mass or energy crosses it, exactly.
- A non-periodic axis needs at least as many cells as the operator's ghost width.
- The run result records what left through each side, for every Field:

  ```python
  result = simulation.run(stop_time=1.0)
  escaped = result.boundary_outflow[hydro.density]
  escaped.side("x", "upper")  # mass that left through the upper x side
  escaped.axis("x").lower     # named AxisBoundaryOutflow(.lower, .upper) along x
  escaped.total               # net mass that left across all sides
  # For a Field Family (e.g. partial densities), select a member by name:
  # result.boundary_outflow[hydro.partial_densities].member("water").side("x", "upper")
  ```

  Sides are `"lower"` and `"upper"`, and amounts are outward positive. For
  normal momentum, a wall records its impulse. In 2D, amounts are per unit
  depth.

### `qk.AMR`

```python
amr = qk.AMR(
    max_level=1,
    refinement_ratio=2,
    subcycling=True,
    max_grid_size=32,
    regrid_interval=None,
)
```

- `max_level`: highest allowed refinement level index (`0` through `20`). Level
  `0` is the base grid; `max_level=0` disables refinement, and `max_level=1`
  allows up to two levels (levels 0 and 1).
- `refinement_ratio`: must be `2` whenever `max_level > 0`.
- `subcycling`: with `True`, each level takes two steps per step of the level
  below it. With `False`, every level takes the same step, set by the most
  restrictive level. A step then covers up to `2**max_level` times less simulated
  time, so output, diagnostic and regrid intervals, which count steps, do too. A
  checkpoint cannot be restarted under the other setting.
- `subcycling`: currently `True` for the stock subcycled integrators.
- `max_grid_size`: maximum box extent per axis for AMReX domain decomposition.
- `regrid_interval`: optional positive integer specifying how often (in coarse
  steps) dynamic regridding runs. Leave as `None` for static initial refinement.

> **Scaling note for deep meshes:** At `max_level=20`, a fully active level 20
> takes `2^20 = 1,048,576` substeps per coarse step, and the refined logical
> index space must fit in AMReX signed integer indices on every axis even for
> inactive levels. Refinement policies always tag active local blocks sparsely
> on each MPI rank; see [Refinement policies](#refinement-policies) below.

## Selecting components and referencing Fields

Components are compiled into the native backend and selected by stable string
ID:

```python
hydro = sim.add("org.pyquokka.hydro:euler_hllc", gamma=1.4, cfl=0.4)
sim.set_integrator("org.pyquokka.integrator:ssprk2")
mass = sim.add_diagnostic(
    "org.pyquokka.diagnostic:conserved_mass",
    field=hydro.density,
    every=1,
)
```

- `sim.add(component_id, **parameters)` adds a physics operator and returns a
  `ComponentHandle`.
- `sim.set_integrator(component_id, **parameters)` sets the simulation's single
  time integrator.
- `sim.add_diagnostic(component_id, **parameters)` adds a synchronized
  diagnostic and returns its `ComponentHandle`.
- Accessing an attribute on a `ComponentHandle` (such as `hydro.density` or
  `advection.scalar`) produces a typed `FieldRef` used to bind initial
  conditions, diagnostics, and field-based refinement policies.

See [Built-in components](built-in-components.md) for every stock component's
ID, exposed Fields, and parameters.

## Initial conditions

Register one callback per evolved Field with `@sim.initial_condition(field)`:

```python
@sim.initial_condition(hydro.density)
def initialize_density(ctx):
    for block in ctx.blocks():
        x = block.cell_centers("x")
        y = block.cell_centers("y")
        block.array[...] = 1.0 + 0.01 * ctx.xp.sin(2.0 * math.pi * x) * ctx.xp.cos(2.0 * math.pi * y)
```

Inside the callback:

- `ctx.level`: integer AMR level being initialized.
- `ctx.time`: simulation time (usually `0.0`).
- `ctx.xp`: array module (`numpy`).
- `ctx.blocks(include_ghosts=False)`: yields local `AMReXBlock` views for the
  valid cells owned by the current MPI rank (`include_ghosts=True` is rejected;
  the runtime fills ghost cells).
- `block.array`: writable NumPy view of the block's valid cells. Scalar Fields
  have spatial shape only (`(nx,)` in 1D, `(nx, ny)` in 2D); multi-component
  Fields append the component axis (for example, `(nx, 3)` in 1D or
  `(nx, ny, 3)` in 2D for `hydro.momentum`).
- `block.cell_centers(axis)`: 1D cell-center coordinates along `"x"` or, in 2D,
  `"y"`, reshaped to broadcast across the block's spatial grid (`(nx,)` in 1D;
  `(nx, 1)` and `(1, ny)` in 2D, without a trailing component axis).
- `block.valid_box`: tuple of `(lo, hi)` cell index tuples for the block.

### Initializing multi-component Fields

For a vector Field such as 3-component `hydro.momentum`, `block.array` has shape
`(nx, 3)` in 1D or `(nx, ny, 3)` in 2D. Because `block.cell_centers("x")` has
spatial shape only, it broadcasts directly onto a component slice:

```python
@sim.initial_condition(hydro.momentum)
def initialize_momentum(ctx):
    for block in ctx.blocks():
        x = block.cell_centers("x")
        block.array[...] = 0.0
        block.array[..., 0] = 0.01 * ctx.xp.sin(2.0 * math.pi * x)
```

> **Callback-scoped leases:** Views returned by `ctx.blocks()` are leased only
> for the duration of the callback. Retaining `block`, `block.array`, or `ctx`
> and accessing it after the callback returns raises
> `pyquokka.errors.LeaseExpiredError`.

## Refinement policies

Register at most one refinement policy when `amr.max_level > 0`. Every
refinement policy tags cells block-by-block over the active local blocks owned
by the current MPI rank, so tagging never allocates a full logical domain mask.

### Field-based tagging

Pass `field=...` to inspect a Field on each active local block:

```python
@sim.refinement_policy(field=hydro.density)
def refine_high_density(ctx):
    for block in ctx.blocks():
        rho = block.array
        block.tag_where(rho > 1.5)
```

### Coordinate-only tagging

For geometric refinement regions that do not depend on Field values, omit
`field`:

```python
@sim.refinement_policy
def refine_middle(ctx):
    for block in ctx.blocks():
        x = block.cell_centers("x")
        block.tag_where((x >= 0.25) & (x < 0.75))
```

Inside any refinement policy:

- `ctx.level`, `ctx.xp`, and `ctx.blocks()` are available.
- `block.cell_centers(axis)` has shape matching the block's spatial grid
  (without a component axis).
- `block.valid_box` gives the `(lo, hi)` cell index bounds of the block.
- `block.array` is **read-only** when `field=...` is bound; accessing
  `block.array` when `field` is omitted raises `AttributeError`.
- `block.tag_where(mask)` marks cells to refine; `mask` must match the block's
  spatial shape. Multiple calls to `tag_where` are OR-ed together.

## Live steering

Register callbacks with `@sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)` to
inspect progress and issue validated steering commands between synchronized
coarse steps:

```python
@sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
def steer(status):
    commands = []
    if status.coarse_step == 3:
        commands.append(qk.SetParameter(advection, "cfl", 0.4))
    if status.coarse_step == 4:
        commands.append(qk.SetDiagnosticInterval(mass, every=2))
    if status.coarse_step == 5:
        commands.append(qk.RequestCheckpoint())
    if status.time >= 0.9:
        commands.append(qk.RequestStop())
    return commands
```

The callback receives `status` with:

- `status.coarse_step`: completed coarse step number (`int`).
- `status.time`: synchronized simulation time (`float`).
- `status.safe_point`: `qk.SafePoint.AFTER_COARSE_STEP` (the only safe point
  permitted in the current prototype).

Supported steering commands:

| Command | Effect |
| --- | --- |
| `qk.SetParameter(component, name, value)` | Updates a parameter declared mutable at `AFTER_COARSE_STEP` (for example, `cfl`). Updating an immutable parameter or passing an incompatible type is rejected. |
| `qk.SetDiagnosticInterval(diagnostic, every=N)` | Changes a diagnostic's evaluation cadence to every `N` coarse steps (`N >= 1`). |
| `qk.RequestCheckpoint()` | Writes a checkpoint directory (`chkNNNNN`) at the current synchronized coarse step. |
| `qk.RequestStop()` | Stops the run cleanly after completing the current coarse step (including any checkpoint requested at the same step). |

All steering events are recorded in the run's steering log and replayed
deterministically on checkpoint restart.

## Running programmatically and reading `RunResult`

Calling `sim.run(...)` directly from Python executes the compiled plan and
returns a `RunResult` dataclass:

```python
result = sim.run(
    stop_time=1.0,
    restart=None,          # optional path to a chkNNNNN directory
    log_level="normal",    # "quiet", "normal", or "verbose"
    log_interval=None,     # optional positive int (coarse steps between log lines)
    profile=False,         # print phase timings (and AMReX tiny_profiler summary)
)
```

Key attributes of `RunResult`:

- `final_time` (`float`), `coarse_steps` (`int`), `wall_time_seconds` (`float`),
  `cell_updates` (`int`), `stopped_by_steering` (`bool`), `is_io_processor` (`bool`).
- `diagnostics`: list of diagnostic record dictionaries emitted during the run.
- `dt_history`: list of coarse timesteps taken.
- `steering_log`: chronological log of validated steering events.
- `checkpoints`, `plotfiles`: lists of `pathlib.Path` objects written during the
  run.
- `state`: an `AMRState` summary (`levels`, `coarse`, `fine`,
  `fine_coarse_bounds`) containing cell counts and deterministic fingerprints
  per level.

You can also compile without running via `compiled = sim.compile()` to inspect
the Semantic Graph, Resolved Graph, Execution Plan, and `compiled.plan_hash`.

## Important runtime rules

- **One dimension per Python process:** Call `qk.available_dimensions()` to
  check which backends are installed without locking a dimension. Once a process
  compiles a simulation, queries a catalog, or verifies a checkpoint, that
  process is bound to one dimension (`1` or `2`). Start a new Python process to
  run a different dimension.
- **Fatal runtime errors end the run:** Compile-time validation errors and
  standalone `qk.verify_checkpoint(...)` mismatches raise their own exception
  types. Once native evolution starts inside `sim.run(...)`, a fatal error
  (such as an invalid physics state, a bad steering write, or a callback
  exception) depends on the number of MPI ranks:
  - **One rank:** `sim.run(...)` raises `pyquokka.errors.FatalRuntimeError`. If
    one of your callbacks raised, its exception is the `__cause__`. The run is
    torn down and cannot be resumed, but the process can start a new run or
    restart from a checkpoint.
  - **More than one rank:** the failing rank calls `amrex::Abort()`, which
    terminates the process and the MPI job. This cannot be caught with
    `try`/`except`.
