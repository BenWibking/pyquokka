# Architecture

PyQuokka compiles semantic physics declarations into a deterministic **Execution
Plan** while keeping all distributed mesh state and time-stepping policy in C++.
This page documents the **implemented prototype architecture**. Future roadmap
ideas live separately under [Design Proposals](developer/proposals.md) and are
not specifications.

For authoritative definitions of capitalized terms (`Field`, `Semantic Type`,
`Resource`, `Transport Flux`, `Local Source`, `Task`, `Method-of-Lines Operator`,
`Runge-Kutta Stage`, `Canonical Physical Quantity`, `Lifecycle Predicate`,
`Hierarchy Epoch`, `Execution Plan`), see [Domain vocabulary](developer/glossary.md)
and [`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md).

## Ownership boundary and compilation pipeline

Python is the **case-description language**, not the compiler or runtime. It
collects component choices, parameters, and leaf callbacks (initial conditions,
refinement tagging, and steering handlers), then submits one typed compile
request into the dimension-specialized native extension (`pyquokka._native_1d`
or `pyquokka._native_2d`).

C++ validates and lowers that request through three deterministic forms:

1. **Semantic Graph** — component instances, stable Semantic Type IDs with
   structured physical/storage metadata (`DimensionSpec`, `Layout`, `Sampling`,
   `Persistence`, `Evolution`, `Measure`, `Frame`, `CheckpointPolicy`,
   `AmrPolicy`), per-resource per-axis `Stencil`s, ownership, capabilities,
   typed parameters, and callback registrations.
2. **Resolved Graph** — versioned logical Resources, coarse-grained AMR
   operations such as `FillPatch`, `Advance`, `Reflux`, and `AverageDown`, and
   plan-visible **Lifecycle Predicates** (`GhostsValid`, `CandidateValidated`,
   `FluxDebtLive`, `AverageDownPending`).
3. **Execution Plan** — the authoritative runtime input containing the mesh,
   packed Field slices, inferred per-axis ghost widths (`ghost_axes`), typed
   parameters, bound invocations, subcycle loops, concrete time and timestep
   bindings, and each node's `requires_predicates`, `forbids_predicates`,
   `establishes_predicates` and `invalidates_predicates`.

All three forms, canonical JSON serialization, and plan SHA-256 hashing are C++
value types exposed to Python as read-only inspection objects (via
`sim.compile()`, `pyquokka inspect`, and `pyquokka flowchart`). There is no
parallel Python IR and no Python compiler.

## Compiled component catalog

Method-of-Lines physics operators, integrators, and diagnostics are C++ **source
plugins** compiled into each compatible native backend alongside the compiler
and runtime. The stock wheel includes the base source plugins in
[`plugins/`](https://github.com/BenWibking/pyquokka/tree/main/plugins). A
customized build may include additional source directories, but PyQuokka has no
plugin binary ABI, dynamic loader, entry-point discovery, binary manifests, or
independently installable plugin wheels.

The versioned source interface lives under `pyquokka/source/v1` (with domain
constitutive headers such as `pyquokka/physics/hydro.hpp`). It provides
structured contracts, nominal **Canonical Physical Quantities**
(`Quantity<Meaning, Measure>`, `Vec3Quantity`, `FluxOf`, `RateOf`, `Checked`),
a single typed task registration builder (`typed_task`) binding concrete typed
views (`CellReadView`, `FaceFluxView`, `DirectionalFluxView`, `CellRateView`),
typed index/geometry wrappers (`GlobalCellIndex`, `LocalCellIndex`,
`PhysicalPoint`, `BoxCoordinates`, `LevelGeometry`), schedule construction,
typed parameters, and runtime-owned diagnostic MPI reductions
(`HierarchyReduction`, `IoProcessorResult`, `GlobalDiagnosticValue`). Untyped
view lookups on `OperatorInvocation` are private and unavailable to plugins.
See [ADR 0003](adr/0003-stronger-physics-contracts.md). Each backend builds its
own immutable native component catalog. Python selects one backend before
resolving component IDs; it never loads plugin binaries or combines catalogs
across dimensions.

Responsibilities split cleanly across the interface:

- **Source plugins** own numerical kernels and domain calculations. Plugin
  kernels never receive raw NumPy pointers or unrestricted packed state.
- **The generic runtime** owns data motion, scheduling, synchronization,
  persistence, and generic result transport.

### Transport Fluxes, Local Sources, and Method-of-Lines Operators

Physics Tasks never create next state directly. The native stage update creates a
Field's next Resource, and `ApplySplitSources` nodes change it before and after the
stages when a plan has split sources. Operator Tasks contribute one of two
distinct Resource kinds (see
[ADR 0001](adr/0001-separate-transport-fluxes-and-local-sources.md)):

- **Transport Flux** — face-centered transfer of a conserved Field between
  control volumes. Transport Fluxes accumulate into AMR flux registers and
  participate in reflux at coarse-fine interfaces.
- **Local Source** — cell-centered creation, destruction, or exchange rate that
  does not represent transport between control volumes. Local Sources are
  applied by the stage update or by `ApplySplitSources`, and never enter a flux
  register.

The compiler enforces three additional rules on Local Sources:

- A Local Source Task must declare zero spatial footprint (`Stencil::zero()` /
  `footprint(0, 0)`).
- Its owning component must explicitly provide physical-source authority for the
  target Field.
- A single Task cannot contribute both a Transport Flux and a Local Source for
  the same Field.

The compiler also validates structured field metadata, per-resource per-axis
`Stencil`s (lowered into per-axis `ghost_axes`), and plan-visible **Lifecycle
Predicates** (`GhostsValid`, `CandidateValidated`, `FluxDebtLive`,
`AverageDownPending`) across every node in the schedule.

Lifecycle rules live in one table, `src/compiler/lifecycle_rules.cpp`
([ADR 0004](adr/0004-plan-records-enforced-lifecycle-facts.md)). Each row
names an operation and stage position and lists the facts it needs, forbids,
sets and clears. A generic loop enforces the rows and builds each failure
message from the row. A new lifecycle rule is a new row.

The plan records exactly what was enforced. Each node carries four lists,
`requires`, `forbids`, `establishes` and `invalidates`, generated from the rows
that applied to it and resolved to concrete levels, for example
`GhostsValid(level=1)` or `FluxDebtLive(level=0..2)`. Flux rows are recorded
only when an operator contributes a flux. A synchronized hierarchy is not a
separate predicate: it is the `forbids` list on `Diagnostics` and
`OptionalCheckpoint`. Editing the table therefore changes the canonical
Execution Plan and restart identity.

Subcycle nesting, stage coefficients, required nodes, control-node ordering
and level domains are structural checks. They are enforced but are not
Lifecycle Predicates and are not recorded on nodes.

The v1 interface does not yet schedule transient preparation Fields, so nonlocal
source preparation is outside the Local Source callback. The compiler also
rejects any operator Task that attempts to create next state.

An operator Task may be a **Split Source** instead of a Method-of-Lines Operator
([ADR 0014](adr/0014-split-sources-and-gravity.md)). Its Local Sources act for half of
each level's step before the stages and half after. Between the halves the level is ahead
of or behind a physical state by a known amount of source, and the runtime applies the
same amount to coarse data before interpolating ghosts from it. Compiling fails if the
integrator's schedule does not place both halves.

Every other operator Task is a **Method-of-Lines Operator**: it evaluates an explicit
right-hand side from one supplied **Runge-Kutta Stage** and does not own
timestep integration or embed a temporal predictor or corrector. Integrator
plugins declare only generic stage algebra without naming physics components,
Fields, or Tasks. The compiler binds operator Tasks to each stage, and the
runtime owns stage storage, affine state updates, evaluation times, and weighted
flux accounting.

Both stock integrators use `ScheduleBuilder::amr(method)` to describe one
synchronized coarse step. It selects the subcycled schedule or, with
`subcycling=False`, the lockstep schedule described below. The subcycled builder validates the hierarchy and
owns regridding, flux-register reset, ghost filling, recursive ratio-2 child
substeps, reflux before average-down, fine-state commits, and the final
diagnostics, steering, checkpoint, and coarse-state commit order. Forward Euler
and SSP-RK2 supply only their `ExplicitMethod` stage algebra. Lower-level
schedule operations remain available to source plugins.

## AMR subcycles

`max_level` is the highest allowed level index, not the number of levels. Level
0 is the base grid, and the stock integrators accept `max_level` from `0`
through `20`.

Each fine step appears once between `BeginSubcycle(level, repeat_count=2)` and
the matching `EndSubcycle(level)` in the Resolved Graph and Execution Plan. At
runtime, the executor repeats this body twice per active parent step or skips it
when the fine level does not exist. The compiler checks loop nesting and
level-local stage sequences; diagnostics, steering, and checkpointing remain
outside all subcycle loops. See
[ADR 0002](adr/0002-bounded-amr-subcycles.md).

With `subcycling=False` there are no loops. Every level takes the same timestep,
chosen by `SelectTimestep` after regridding, and split sources act on all levels
at once, before any stage and after reflux and average-down. See
[ADR 0015](adr/0015-lockstep-amr-schedule.md).

Plan size grows linearly with `max_level`, but evolution cost does not:

- At `max_level=20` with subcycling, a fully active level 20 executes `2^20 = 1,048,576`
  substeps per coarse step.
- The refined logical domain must fit in AMReX signed integer indices on every
  axis, even for inactive levels.
- Refinement tagging is always block-local on active local blocks (whether or
  not `field=...` is bound), so tagging never allocates a full logical domain
  mask on deep sparse meshes.
- Each level is nested inside its parent by at least
  `ceil(ghost_cells / refinement_ratio) + 1` parent cells. This covers the
  conservative-linear stencil used to fill fine ghosts; the parent may
  therefore be refined slightly beyond its own tags.
- Level step counters are 64-bit internally, while the AMReX plotfile interface
  still requires step counts to fit in a signed `int`.

## State and execution

### Hierarchy and session ownership

- **`AmrHierarchy`** (C++) owns packed old and new AMReX `MultiFab`s for every
  level, directional face fluxes, flux registers, geometries, level lifecycle,
  and a monotonic **`HierarchyEpoch`** advanced on regridding. Initial-condition
  and tagging callbacks receive only callback-scoped local views; distributed
  `MultiFab`s remain authoritative.
- **`RunSession`** (C++) owns timestep selection, Execution Plan traversal,
  `StageTimeId` binding, ratio-2 subcycling, temporal `FillPatch`, reflux,
  average-down, regridding, diagnostic scheduling, steering validation and
  replay, MPI consensus, checkpoint ordering, restart decoding, progression, and
  result construction.
- **Diagnostics** own their local reduction logic, result names, and opaque
  restart state; `DiagnosticInvocation` owns the MPI collective boundary
  (`reduce_sum`, `reduce_min`, `reduce_max`, `broadcast_from_io`) so
  `DiagnosticResults` accepts only `GlobalDiagnosticValue` and rank-local
  scalars cannot leak.
- **Python** adapts leaf callbacks and user-facing result dataclasses; it does
  not execute runtime policy or materialize complete distributed levels.

### Stage updates and contribution isolation

Parent old/new state remains available throughout child substeps. Flux registers
accumulate directional time-integrated interface fluxes. Reflux always precedes
average-down, and diagnostics and checkpoints run only at synchronized nodes.

Within each `Advance` node:

1. Each physics invocation writes into private, zeroed contribution scratch, so
   multiple physics components cannot overwrite one another's terms.
2. In debug builds (`!NDEBUG`) or when `PYQUOKKA_AUDIT_CONTRACTS=1` is set in
   release builds, **contract sentinel auditing** poisons out-of-footprint read
   ghosts (per-axis), undeclared read components, and output contribution
   buffers with a distinctive quiet-NaN sentinel before invoking each operator
   callback, then verifies that declared outputs are finite and undeclared
   component slices were not modified.
3. The runtime sums all Transport Flux contributions and all Local Source
   contributions separately.
4. The runtime performs the finite-volume stage update that creates the stage's
   next Resource.
5. Flux registers receive the final Runge-Kutta-weighted Transport Flux; Local
   Sources never enter a flux register.

### Synchronized read views

Diagnostics, plotfiles, checkpoint field writes, and state summaries all consume
an internal `SynchronizedHierarchyView`. `RunSession` constructs this borrowed,
read-only view only at synchronized read points:

- Before coarse commit, it selects coarse new state and already-committed fine
  old state.
- After initialization, restart, or coarse commit, it selects old state on every
  level.
- Time and step metadata describe those selected states, including the completed
  coarse step in plotfile metadata. Consumers cannot choose time slots or supply
  overrides.

The view is scoped strictly to read operations, captures the hierarchy's current
`HierarchyEpoch` (aborting if accessed after regridding advances the epoch), and
is destroyed before further advancement, regridding, or slot swaps. It
guarantees valid-cell state, does not fill ghosts, and never performs reflux or
average-down. Runtime traversal rejects reads before completed advancement and
AMR synchronization. Each diagnostic batch owns one set of coverage masks shared
across its invocations; Field aliases remain invocation-local, and no masks
survive across batches or regrids.

### Live steering and restart replay

Live steering and restart replay share the same parameter transition rules:
targets must exist, safe points must be scheduled, parameter writes must match
declared kinds and mutability, and diagnostic intervals must be positive
integers. The dedicated `SetDiagnosticInterval` command supplies scheduling
authority, while ordinary `SetParameter` writes require declared mutability.

Restart replays the complete steering history into temporary parameter state
seeded from the compiled Execution Plan, validates each recorded old value and
event step/time ordering against the checkpoint, and verifies diagnostic
metadata **before** restoring hierarchy layouts or reading field data. Restored
parameters and histories are published only after field restoration succeeds.
Historical stop and checkpoint requests stay in the log without re-firing, and
pending requests from any prior session use are cleared on restore.

## Fatal runtime errors

Native execution uses `amrex::Abort()` for fatal errors during initialization,
physics callbacks, timestep selection, steering, diagnostics, and checkpoint or
restart execution. What that call does is set by the `FatalErrorPolicy` of the
active `RuntimeEnvironment`
([ADR 0006](adr/0006-raise-fatal-errors-on-single-rank-runs.md)):

- `Abort`, the default, terminates the process and the MPI job. The detecting
  rank aborts immediately without waiting for an error broadcast, reduction, or
  barrier. Successful operations still perform all MPI synchronization required
  for data motion and output.
- `RaiseWhenSerial` throws `pyquokka::runtime::FatalError` when the job has
  exactly one rank, and behaves as `Abort` on any other job. The Python layer
  requests this policy for every run.

`RuntimeEnvironment` owns AMReX's exception mode and error handler for its
lifetime: exception mode is off, and the handler is either null or the one that
throws `FatalError`. When borrowing an already-initialized AMReX environment, it
restores the previous settings on close; borrowed environments must outlive
their PyQuokka runtime scopes, which close in reverse creation order. Native
clients must establish `RuntimeEnvironment` before constructing a hierarchy or
invoking runtime callbacks.

External C++ and Python callback exceptions are caught at the execution seam and
reported through `amrex::Abort()` with their diagnostic text. `FatalError`
passes through those seams unchanged, so a native message is the same under
either policy.

On a single-rank Python run, `FatalError` reaches the caller as
`pyquokka.errors.FatalRuntimeError`, with the exception of a failed Python
callback as its `__cause__`. `Simulation.run` tears down the session, hierarchy,
and environment before the exception leaves, so the run cannot be resumed; the
process can start another. On more than one rank a fatal error terminates the
embedding Python interpreter and the MPI job and cannot be caught. Failure tests
for one rank run in-process; failure tests for more ranks, including failures
triggered on non-I/O ranks, run in subprocesses with timeouts. Compile-only
validation and standalone checkpoint inspection raise their own exception types
because they do not execute distributed evolution.

## Build, backends, and provenance

The only compile-time configuration axes are floating-point precision and target
hardware (currently double precision on CPU; `make 1d` and `make 2d` exist
solely to shorten local build cycles). Every production wheel, Nix package, and
OCI image ships all supported dimension-specialized extensions (`_native_1d` and
`_native_2d`), each linked only against its matching AMReX library.

Importing `pyquokka` loads neither extension. The first compilation, catalog or
build-identity query, or standalone checkpoint verification binds the process to
one backend; dimensions are chosen by the Python case file or checkpoint
metadata, never by environment variables or per-dimension container images.
Switching dimensions requires a new process, not a new installation. Adding
external source plugins requires rebuilding the wheel.

Each **build identity** hashes:

- all public headers under `include/pyquokka/` (including `pyquokka/source/v1/`
  and `pyquokka/physics/`);
- compiled plugin source files and `PROVENANCE_FILES` (including comments);
- compiler, AMReX version, dimension, precision, and backend.

Checkpoints record the build identity, installed native-extension SHA-256,
compiled component provenance, canonical Execution Plan, simulation script
SHA-256, diagnostic history and state, steering history, hierarchy metadata,
the Boundary Ledger, and native AMReX `VisMF` field data. Verification rejects any incompatible software
or plan before reading field data.

## Deliberate prototype limits

The current prototype intentionally scopes itself to:

- 1D and 2D CPU double-precision builds;
- periodic, outflow and reflecting boundaries, up to 20 fine levels, ratio-2 subcycling, and dynamic
  regridding;
- one packed, checkpointed, cell-centered state bundle with old/new slots and
  conservative cell-average transfer.

3D builds, user-defined boundary conditions, non-subcycled AMR schedules,
production GPU execution, implicit solves, and checkpoint migration remain
deferred.
