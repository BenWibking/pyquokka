# Prototype architecture

Python is the case-description language, not the compiler or runtime. It
collects component choices and leaf callbacks, then passes one typed compile
request into `pyquokka._native_1d` or `pyquokka._native_2d`. C++ validates and
lowers that request through three deterministic forms:

1. The semantic graph contains component instances, stable semantic type IDs,
   ownership, capabilities, parameters, and callback registrations.
2. The resolved graph contains versioned logical resources and coarse-grained
   operations such as `FillPatch`, `Advance`, `Reflux`, and `AverageDown`.
3. The execution plan is the authoritative runtime input. It contains the
   mesh, packed field slices, inferred ghost widths, typed parameters, bound
   invocations, and concrete time and timestep bindings.

All three forms, canonical serialization, and plan hashing are C++ value types
exposed to Python as read-only inspection objects. There is no parallel Python
IR or Python compiler.

## Compiled component catalog

Method-of-Lines physics operators, integrators, and diagnostics are source
plugins compiled into each compatible native backend alongside the runtime.
The stock wheel includes the base source plugins in this repository. A customized build may include
additional source directories, but PyQuokka has no plugin binary ABI, dynamic
loader, plugin entry-point discovery, binary manifests, or independently
installable plugin wheels.

The versioned source interface lives under `pyquokka/source/v1`. It provides
typed contracts, resolved AMReX views, schedule construction, parameters, and
diagnostic hierarchy views. Each backend has its own immutable native
component catalog. Python selects the backend before resolving component IDs;
it never loads plugin binaries or combines catalogs across dimensions.

The source plugin owns its numerical kernels and domain calculations. The
generic runtime owns data motion, scheduling, synchronization, persistence,
and generic result transport. Plugin kernels never receive NumPy pointers or
unrestricted packed state.

Physics Tasks do not create next state directly. They contribute one of two
distinct Resource kinds:

- A Transport Flux is face-centered transfer between control volumes. It is
  accumulated into AMR flux registers and is refluxed at coarse-fine
  interfaces.
- A Local Source is a cell-centered creation, destruction, or exchange rate.
  It is accumulated into the stage update and never enters a flux register.

Local Source Tasks must have zero spatial footprint and the component must
explicitly provide physical-source authority for the target Field. A Task
cannot contribute both a Transport Flux and a Local Source for the same Field.
The v1 interface does not yet schedule transient preparation Fields, so
nonlocal source preparation is outside the Local Source callback. The compiler
rejects operator Tasks that attempt to create next state.

All operator Tasks are Method-of-Lines Operators: they evaluate an explicit
right-hand side from the supplied Runge-Kutta Stage and do not embed a temporal
predictor or corrector. Integrator plugins declare only generic stage algebra;
they do not name physics components, Fields, or Tasks. The compiler binds the
operator Tasks to each stage, and the runtime owns stage storage, affine state
updates, evaluation times, and weighted flux accounting.

Both stock integrators use `ScheduleBuilder::subcycled_amr(method)` to describe
one synchronized coarse step. The shared builder validates the supported
hierarchy and owns regridding, flux-register reset, ghost filling, recursive
ratio-two child substeps, reflux before average-down, fine-state commits, and
the final diagnostics, steering, checkpoint, and coarse-state commit order.
Forward Euler and SSP-RK2 supply only their `ExplicitMethod` stage algebra.
The lower-level schedule operations remain available to source plugins.

## AMR subcycles

`max_level` is the highest allowed index, not the number of levels. Level 0
is the base grid. The stock integrators accept 0 through 20. Each fine step
appears once between `BeginSubcycle(level, repeat_count=2)` and the matching
`EndSubcycle(level)` in the resolved graph and Execution Plan. The runtime
repeats this entire body twice per active parent step or skips it when the
fine level does not exist. The compiler checks the nesting and level-local
stage sequence. Diagnostics, steering and checkpointing remain outside all
loops. See [ADR 0002](adr/0002-bounded-amr-subcycles.md).

Plan size grows linearly; evolution cost does not. At `max_level=20`, a fully
active level 20 takes 1,048,576 substeps per coarse step. A refined domain
must fit AMReX integer indices on each axis, even for inactive levels. Choose
`@sim.refinement_policy(field=...)` and tag local blocks for deep sparse
meshes: coordinate-only policies currently allocate a full logical domain
mask per tagged level. Level step counters are 64-bit internally; the AMReX
plotfile interface still requires counts to fit a signed `int`.

## State and execution

The C++ `AmrHierarchy` owns packed old and new AMReX `MultiFab`s for every
level, directional face fluxes, flux registers, geometries, and level
lifecycle. Initial-condition and tagging callbacks receive only
callback-scoped local views. Distributed `MultiFab`s remain authoritative.

The C++ `RunSession` owns timestep selection, execution-plan traversal,
ratio-two subcycling, temporal `FillPatch`, reflux, average-down, regridding,
diagnostic scheduling, steering validation and replay, MPI consensus,
checkpoint ordering, restart decoding, progression, and result construction.
Diagnostics own their reduction algebra, result names, and opaque restart
state. Python adapts leaf callbacks and user-facing result objects; it does not
execute runtime policy or materialize complete distributed levels.

Parent old/new state remains available during child substeps. Flux registers
accumulate directional time-integrated interface fluxes. Reflux precedes
average-down, and diagnostics and checkpoints run only at synchronized nodes.
Within each Advance node, the runtime separately sums every Transport Flux and
Local Source contribution, then performs the finite-volume stage update that
creates the stage's next Resource. Contribution scratch is private to each
invocation, so multiple physics components cannot overwrite one another's
terms. Flux registers receive the final Runge-Kutta-weighted Transport Flux;
Local Sources never enter a flux register.

Diagnostics, plotfiles, checkpoint field writes, and state summaries consume an
internal `SynchronizedHierarchyView`. `RunSession` constructs this borrowed,
read-only view at synchronized read points. Before coarse commit it selects
coarse new state and already-committed fine old state; after initialization,
restart, or coarse commit it selects old state on every level. Time and step
metadata describe those selected states, including the completed coarse step
in plotfile metadata. Consumers do not choose time slots or supply overrides.

The view is scoped to read operations and is destroyed before further
advancement, regridding, or slot swaps. It guarantees valid-cell state, does
not fill ghosts, and never performs reflux or average-down. Runtime traversal
rejects reads before completed advancement and AMR synchronization. Each
diagnostic batch owns one set of coverage masks shared across its invocations;
Field aliases remain invocation-local, and no masks survive across batches or
regrids. The source-plugin interface and checkpoint format are unchanged.

Live steering and restart replay use the same parameter transition rules:
targets must exist, safe points must be scheduled, parameter writes must match
their declared kinds and mutability, and diagnostic intervals must be positive
integers. The dedicated diagnostic-interval command supplies scheduling
authority; ordinary `SetParameter` writes still require declared mutability.

Restart replays the complete steering history into temporary parameter state
seeded from the compiled plan, checks each recorded old value and the event's
step/time ordering against the checkpoint, and validates diagnostic metadata
before restoring hierarchy layouts or reading field data. Restored parameters
and histories are published only after field restoration succeeds. Historical
stop and checkpoint requests remain in the log but are not issued again, and
pending requests from a previously used session are cleared on restore.

## Fatal runtime errors

Native execution uses `amrex::Abort()` for fatal errors in initialization,
physics callbacks, timestep selection, steering, diagnostics, and checkpoint
or restart execution. The detecting rank aborts immediately; it does not wait
for an error broadcast, reduction, or barrier. Successful operations still
perform the synchronization required for data motion and output.

`RuntimeEnvironment` disables AMReX exception mode and custom error handlers
for its lifetime. When borrowing an already-initialized AMReX environment, it
restores the previous settings on normal close. Borrowed environments must
outlive their PyQuokka runtime scopes, which close in reverse creation order.
Native clients must establish this environment before constructing a hierarchy
or invoking runtime callbacks.

External C++ and Python callback exceptions are caught at the execution seam
and reported through `amrex::Abort()` with their diagnostic text. A fatal run
terminates the process, including the embedding Python interpreter, and MPI
execution; it cannot be caught as a Python exception or resumed. Failure tests
therefore run in subprocesses with timeouts, including failures on non-IO ranks.
Compile-only validation and standalone checkpoint inspection retain their
exception-based reporting because they do not execute distributed evolution.

## Build and provenance

The only compile-time options are floating-point precision and target hardware
(currently double precision on CPU; local `make 1d` / `make 2d` targets exist
solely to shorten development build times). Every production wheel, Nix
package, and OCI image contains all supported dimension-specialized extensions.
Each links only its matching AMReX library. Importing `pyquokka` does not load
either extension. The first compilation, catalog or build-identity query, or
standalone checkpoint verification selects one backend for the process;
dimensions are selected by the Python case file (or checkpoint metadata), not
by environment variables or separate per-dimension images. A different
dimension requires a new process, not a new installation. Compiled plans keep
their backend through execution and checkpointing. External source plugins
require a rebuild of the wheel.

Each build identity covers the source-interface headers, compiled plugin source
files, compiler, AMReX version, dimension, precision, and backend. Checkpoints
record that identity, the installed native-extension hash, compiled component
IDs, the canonical execution plan, the simulation script hash, diagnostic
history and state, steering history, hierarchy metadata, and native AMReX
`VisMF` data. Verification rejects incompatible software or plans before
reading field data.

## Deliberate prototype limits

The implementation supports one- and two-dimensional CPU, double-precision
builds, up to 20 fine levels, ratio-two subcycling, and dynamic regridding.
It intentionally supports one packed checkpointed cell-state bundle with
old/new slots and conservative cell-average transfer. Three-dimensional builds,
no-subcycling schedules, production GPU launch, implicit solves, checkpoint
migration, and a Python-free executable frontend remain deferred.
