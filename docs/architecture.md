# Prototype architecture

Python is the case-description language, not the compiler or runtime. It
discovers plugin distributions, collects component choices and callbacks, and
passes one typed compile request into `pyquokka._native`. C++ validates and
lowers that request through three deterministic forms:

1. The semantic graph contains component instances, stable semantic IDs,
   ownership, capabilities, parameters, and callback registrations.
2. The resolved graph contains versioned logical resources and coarse-grained
   operators such as `FillPatch`, `Advance`, `Reflux`, and `AverageDown`.
3. The execution plan is the authoritative runtime input. It contains the
   mesh, packed field slices and inferred ghost widths, typed parameter values,
   and a bound form of every integrator node: a typed opcode, concrete level,
   numeric time/timestep bindings, component and task identity, API table, and
   semantic read/create/contribute slices. Unbindable resources, unsupported
   field policies, and ill-typed parameters are rejected at compile time. The
   executor traverses only this representation; descriptive resolved-graph
   records do not affect execution or plan identity.

The upwind stencil is not represented inside the graph. It exists once, in the
advection DSO. The integrator DSO is the sole source of the recursive schedule,
and the diagnostic DSO is the sole source of the composite reduction kernel.

All three forms, canonical serialization, and the plan SHA-256 are C++ value
types exposed to Python as read-only inspection objects. There is no parallel
Python IR or Python compiler implementation.

## Native boundary

Every plugin exposes only `pyquokka_register_plugin_v1`. Registration passes a
typed, versioned C ABI contract and a kind-specific function table to the
runtime. Integrators emit typed graph-node records through a builder callback;
they do not return JSON or another compiler-source representation.
Operator entries in that table receive strongly typed resolved views carrying
an AMReX `Box` and `Array4`, grouped by semantic ID according to the compiled
invocation. Operator callbacks also receive task identity, level, time,
timestep, cell size, physical bounds, and periodicity. Timestep callbacks see
their declared state reads, and the runtime takes the minimum constraint over
all boxes, levels, tasks, components, and MPI ranks. Operators return through
declared create/contribute views. A diagnostic function receives the
synchronized composite hierarchy once as callback-scoped, read-only AMReX
`MultiFab` aliases, coverage masks, and geometries. The diagnostic plugin owns
its AMReX device reduction, global reduction, result calculation, and opaque
restart state; the runtime only schedules evaluations, constructs aliases and
masks, and persists state bytes and generic result history. Plugin kernels
never receive NumPy data pointers or unrestricted packed state. The DSO also
contains a read-only, delimited manifest in a
dedicated binary section.
The loader scans the bytes and verifies the exact SDK build ID before calling
the platform loader, then checks the DSO hash across MPI ranks.

The SDK build ID hashes a canonical build identity whose public-header hash is
computed from relative header names and content hashes. The installed CMake
package recomputes that tree hash whenever an independent plugin configures.

## State and execution

The C++ `AmrHierarchy` owns one packed old and one packed new AMReX `MultiFab`
per level. Their component count and ghost width come from compiled storage.
Each initial-condition callback receives only its semantic field slice as a
callback-scoped, rank-local zero-copy NumPy view. A field-aware tagging
callback receives read-only leases for that same resolved slice plus local tag
masks; it never materializes the distributed level. Those
distributed `MultiFab`s are the authoritative execution state.

The C++ `RunSession` owns timestep selection, execution-plan traversal,
subcycling, FillPatch, flux-register accounting, reflux, average-down,
diagnostic scheduling, composite-mask construction and output history,
steering command validation and
replay, MPI consensus, checkpoint ordering, state commits, native restart
decoding, progression, and result construction. Diagnostic reduction algebra
and state remain plugin-owned. Native RAII also owns AMReX process
lifetime when the caller has not already initialized it. Python steering and
initialization functions are leaf callbacks; Python package discovery and
provenance formatting are adapters called at explicit native seams. The native
`CheckpointManager` owns directory creation, safe-point headers, hierarchy
metadata, collective `VisMF` I/O, identity verification, and state-slot
restoration. A full level is never materialized as a NumPy array.

The native boundary is a typed session protocol. Python constructs one
`RunSession` adapter per run carrying a reference to the compiled execution
plan and native hierarchy, component parameters, identities, and registered
leaf callbacks. The plan owns the resolved plugin invocation identities and
API addresses, and pins the loaded plugin DSOs those addresses point into for
the plan's lifetime; a session holds its plan alive for its own lifetime. The
C++ hierarchy owns the level slots, geometries, face
fluxes, and flux register. Python adapts initialization and steering callbacks
and maps the generic native outcome to user-facing dataclasses, but it does not
execute runtime policy, assemble or restore hierarchy state, or expose
authoritative level slots. The session performs all AMReX data motion as direct
C++ calls over that native hierarchy.

The recursive executor retains each parent level's old/new data through its
two child substeps, uses temporal interpolation in `FillPatch`, accumulates
directional time-integrated interface fluxes, refluxes every active interface,
and averages fine cell averages over covered coarse cells. Regridding occurs
at synchronized nodes emitted by the integrator and may create, remake, or
remove levels through the hierarchy owner.

## Provenance

Checkpoints are legal only after reflux and average-down. Each checkpoint
contains native AMReX `VisMF` data and exact `BoxArray` layouts for every active
level, the canonical execution plan, generic
diagnostic history, opaque per-diagnostic state, the complete steering log,
and exact hashes for the SDK, runtime, script, plan, and every plugin DSO.
Verification compares software, plan, and script identities before any field
data are read. Checkpoint schema 4 is intentionally incompatible with earlier
prototype checkpoints.

## Deliberate prototype limits

The implementation supports one- and two-dimensional CPU, double-precision
builds, at most two fine levels, ratio-two subcycling, and dynamic regridding.
It intentionally supports one packed checkpointed cell-state
bundle with old/new slots and conservative cell-average transfer; the compiler
rejects other storage and transfer policies instead of advertising them as
executable. Each diagnostic component currently declares exactly one hierarchy
task, while operator components may distinguish multiple level tasks through
the task context. Three-dimensional builds, no-subcycling schedules,
production GPU launch, implicit solves, checkpoint migration, and a Python-free
executable frontend remain deferred.
