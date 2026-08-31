# Prototype architecture

Python is the case-description language, not the compiler or runtime. It
collects component choices and leaf callbacks, then passes one typed compile
request into `pyquokka._native`. C++ validates and lowers that request through
three deterministic forms:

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

Physics operators, integrators, and diagnostics are source plugins compiled
into the same `_native` extension as the runtime. The stock wheel includes the
base source plugins in this repository. A customized build may include
additional source directories, but PyQuokka has no plugin binary ABI, dynamic
loader, plugin entry-point discovery, binary manifests, or independently
installable plugin wheels.

The versioned source interface lives under `pyquokka/source/v1`. It provides
typed contracts, resolved AMReX views, schedule construction, parameters, and
diagnostic hierarchy views. Source definitions register into one immutable
native component catalog during extension initialization. Python can inspect
that catalog and select component IDs, but does not load executable code.

The source plugin owns its numerical kernels and domain calculations. The
generic runtime owns data motion, scheduling, synchronization, persistence,
and generic result transport. Plugin kernels never receive NumPy pointers or
unrestricted packed state.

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

## Build and provenance

`pip install pyquokka` installs one native extension containing the runtime and
the dimension-compatible base plugins. External source plugins require a
rebuild of that wheel.

The build identity covers the source-interface headers, compiled plugin source
files, compiler, AMReX version, dimension, precision, and backend. Checkpoints
record that identity, the installed native-extension hash, compiled component
IDs, the canonical execution plan, the simulation script hash, diagnostic
history and state, steering history, hierarchy metadata, and native AMReX
`VisMF` data. Verification rejects incompatible software or plans before
reading field data.

## Deliberate prototype limits

The implementation supports one- and two-dimensional CPU, double-precision
builds, at most two fine levels, ratio-two subcycling, and dynamic regridding.
It intentionally supports one packed checkpointed cell-state bundle with
old/new slots and conservative cell-average transfer. Three-dimensional builds,
no-subcycling schedules, production GPU launch, implicit solves, checkpoint
migration, and a Python-free executable frontend remain deferred.
