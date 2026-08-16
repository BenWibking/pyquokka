# Prototype architecture

Python is the case-description language, not the compiler or runtime. It
discovers plugin distributions, collects component choices and callbacks, and
passes one typed compile request into `pyquokka._native`. C++ validates and
lowers that request through three deterministic forms:

1. The semantic graph contains component instances, stable semantic IDs,
   ownership, capabilities, parameters, and callback registrations.
2. The resolved graph contains versioned logical resources and coarse-grained
   operators such as `FillPatch`, `Advance`, `Reflux`, and `AverageDown`.
3. The execution plan binds fields to packed bundles, old/new time slots,
   inferred ghost widths, scratch lifetimes, native API tables, and a mesh
   epoch. The compiler also emits a bound form of every integrator node: a
   typed opcode, a concrete level, and numeric time/timestep bindings in
   units of the coarse step. Advance and diagnostic nodes additionally carry
   compiler-resolved component invocations with semantic read, create, and
   contribute slices. Unbindable nodes and resources are rejected at compile
   time. The executor maps those slices to live state, builds generic named
   parameter tables, and then traverses only the bound representation.

The upwind stencil is not represented inside the graph. It exists once, in the
advection DSO. The integrator DSO is the sole source of the recursive schedule,
and the diagnostic DSO is the sole source of the composite reduction kernel.

All three forms, canonical serialization, and the plan SHA-256 are C++ value
types exposed to Python as read-only inspection objects. There is no parallel
Python IR or Python compiler implementation.

## Native boundary

Every plugin exposes only `pyquokka_register_plugin_v2`. Registration passes a
typed, versioned C ABI contract and a kind-specific function table to the
runtime. Integrators emit typed graph-node records through a builder callback;
they do not return JSON or another compiler-source representation.
Numerical entries in that table receive strongly typed resolved views carrying
an AMReX `Box` and `Array4`, grouped by semantic ID according to the compiled
invocation. Operators return through declared create/contribute views, and
diagnostics emit plugin-named scalar results; the runtime assigns no physical
meaning to either. Plugin kernels never receive NumPy data pointers or
unrestricted packed state. The DSO also contains a read-only, delimited
manifest in a dedicated binary section.
The loader scans the bytes and verifies the exact SDK build ID before calling
the platform loader, then checks the DSO hash across MPI ranks.

The SDK build ID hashes a canonical build identity whose public-header hash is
computed from relative header names and content hashes. The installed CMake
package recomputes that tree hash whenever an independent plugin configures.

## State and execution

The C++ `AmrHierarchy` owns one packed old and one packed new AMReX `MultiFab`
per level. Their component count and ghost width come from compiled storage.
Each initial-condition callback receives only its semantic field slice as a
callback-scoped, rank-local zero-copy NumPy view; tagging callbacks are
similarly leased and cannot participate in timestep scheduling. Those
distributed `MultiFab`s are the authoritative execution state.

The C++ `RunSession` owns timestep selection, execution-plan traversal,
subcycling, FillPatch, flux-register accounting, reflux, average-down,
diagnostics and their output history, steering command validation and replay,
MPI consensus and reductions, checkpoint ordering, state commits, restart
progression, and result construction. Native RAII also owns AMReX process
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
API addresses. The C++ hierarchy owns the level slots, geometries, face
fluxes, and flux register. Python adapts initialization and steering callbacks
and maps the generic native outcome to user-facing dataclasses, but it does not
execute runtime policy, assemble or restore hierarchy state, or expose
authoritative level slots. The session performs all AMReX data motion as direct
C++ calls over that native hierarchy.

The two-level executor retains coarse old/new data through both fine substeps,
uses temporal interpolation for the second `FillPatch`, accumulates time-
integrated interface fluxes, refluxes the two adjacent uncovered coarse cells,
and averages fine cell averages over covered coarse cells.

## Provenance

Checkpoints are legal only after reflux and average-down. Each checkpoint
contains native AMReX `VisMF` data, the canonical resolved plan, the complete
steering log, and exact hashes for the SDK, runtime, script, plan, and every
plugin DSO. Verification compares software, plan, and script identities before
any field data are read.

## Deliberate prototype limits

The implementation remains one-dimensional, CPU-only, double precision, and
fixed-hierarchy. Production GPU launch, dynamic regridding, implicit solves,
checkpoint migration, and a Python-free executable frontend remain deferred as
specified by the plan.
