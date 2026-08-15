# Prototype architecture

PyQuokka compiles a Python composition through three deterministic forms:

1. The semantic graph contains component instances, stable semantic IDs,
   ownership, capabilities, parameters, and callback registrations.
2. The resolved graph contains versioned logical resources and coarse-grained
   operators such as `FillPatch`, `Advance`, `Reflux`, and `AverageDown`.
3. The execution plan binds fields to packed bundles, old/new time slots,
   inferred ghost widths, scratch lifetimes, native API tables, and a mesh
   epoch.

The upwind stencil is not represented inside the graph. It exists once, in the
advection DSO. The integrator DSO is the sole source of the recursive schedule,
and the diagnostic DSO is the sole source of the composite reduction kernel.

## Native boundary

Every plugin exposes only `pyquokka_register_plugin_v1`. Registration passes a
versioned C ABI record and a kind-specific function table to the runtime.
Numerical entries in that table receive strongly typed resolved views carrying
an AMReX `Box` and `Array4`; the Python/native adapter constructs those views,
so plugin kernels never receive NumPy data pointers or unrestricted packed
state. The DSO also contains a read-only, delimited manifest in a dedicated
binary section.
The loader scans the bytes and verifies the exact SDK build ID before calling
the platform loader, then checks the DSO hash across MPI ranks.

The SDK build ID hashes a canonical build identity whose public-header hash is
computed from relative header names and content hashes. The installed CMake
package recomputes that tree hash whenever an independent plugin configures.

## State and execution

The Python `AmrCore` subclass owns one old and one new pyAMReX `MultiFab` per
level. Initial-condition callbacks receive callback-scoped zero-copy views;
tagging callbacks mutate the callback-scoped `TagBoxArray`. The reference
executor mirrors its explicitly versioned 1D arrays into those `MultiFab`s at
every commit while native plugin function tables perform the operator and
diagnostic arithmetic. This keeps operator boundaries inspectable while the
feasibility prototype exercises real pyAMReX allocation, distribution, and
field I/O.

The two-level executor retains coarse old/new data through both fine substeps,
uses temporal interpolation for the second `FillPatch`, accumulates time-
integrated interface fluxes, refluxes the two adjacent uncovered coarse cells,
and averages fine cell averages over covered coarse cells.

## Provenance

Checkpoints are legal only after reflux and average-down. Each checkpoint
contains native AMReX `VisMF` data, portable NumPy test data, the canonical
resolved plan, the complete steering log, and exact hashes for the SDK,
runtime, script, plan, and every plugin DSO. Verification compares software,
plan, and script identities before state arrays are read.

## Deliberate prototype limits

The implementation remains one-dimensional, CPU-only, double precision, and
fixed-hierarchy. The executor's scheduling/storage layer is Python, while the
authoritative numerical kernels and graph expansion are native plugin code.
Production GPU launch, dynamic regridding, implicit solves, and checkpoint
migration remain deferred as specified by the plan.
