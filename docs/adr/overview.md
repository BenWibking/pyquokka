# Architecture decision records

Architecture Decision Records (ADRs) capture consequential design decisions,
their context, and their tradeoffs. Unlike [Design Proposals](../developer/proposals.md),
accepted ADRs define binding architectural invariants.

If code, documentation, or a proposal contradicts an ADR, flag the conflict
explicitly rather than silently overriding it.

## Index

| ADR | Status | Summary |
| --- | --- | --- |
| [ADR 0001: Separate Transport Fluxes and Local Sources](0001-separate-transport-fluxes-and-local-sources.md) | Accepted | Distinguishes refluxed face-centered Transport Fluxes from zero-footprint, cell-centered Local Sources; only the runtime stage update creates next state. |
| [ADR 0002: Bounded AMR subcycles](0002-bounded-amr-subcycles.md) | Proposed for domain review (implemented for stock integrators) | Represents ratio-2 AMR subcycles up to `max_level=20` as structured, counted `BeginSubcycle`/`EndSubcycle` loops so plan size and hashing grow linearly. |
| [ADR 0003: Hybrid Physics Contracts and Guarded Callback Seams](0003-stronger-physics-contracts.md) | Accepted | Adopts minimal nominal quantities, typed task registration & views, per-resource per-axis stencils, plan-visible lifecycle predicates, runtime-owned diagnostic reductions, and debug NaN sentinel auditing. |
| [ADR 0004: The plan records the lifecycle facts that were enforced](0004-plan-records-enforced-lifecycle-facts.md) | Proposed for domain review (implemented) | Lifecycle rules are one table; each plan node records the `requires`, `forbids`, `establishes` and `invalidates` facts enforced at it, and unenforced predicate names are removed. Changes restart identity. |
| [ADR 0005: Static stencil offsets in typed read views](0005-static-stencil-offsets.md) | Proposed for domain review (implemented for stock operators) | Makes a read's Stencil part of the view type and read offsets template arguments, so a kernel read outside its declared Stencil fails to compile. |
| [ADR 0006: Raise fatal runtime errors on single-rank Python runs](0006-raise-fatal-errors-on-single-rank-runs.md) | Proposed for maintainer review (implemented) | Python runs on one rank raise `FatalRuntimeError`, chaining the callback exception that caused it; jobs with more ranks still abort at the detecting rank. |
| [ADR 0007: Bounded loop combinators for opaque cell and face tokens](0007-bounded-loop-combinators.md) | Accepted (implemented for stock operators) | Removes public `loop_cell`/`loop_face` and raw integer `store` overloads, constructing `LoopCell`/`LoopFace<A>` only inside `for_each_cell`, `for_each_face`, and `reduce_cells`. Adds `derive_cells`, `GrownCell<G>` and `CellScratch` so loops that fill plugin-private scratch are checked the same way, and `along<A, n>` for axis-relative cell reads. |
| [ADR 0008: No positional indexing in user-authored code](0008-no-positional-indexing-in-user-code.md) | Accepted as a project rule (in-tree plugins comply) | Plugins, simulation scripts and documentation examples name quantities, components and cells instead of indexing by position. The exceptions are stencil offsets passed as template arguments, the literals `[0]`, `[1]` and `[2]` on a 3-vector, and non-axis `RealVectorParameter<N>` vectors. Lists the public interfaces that still expose raw integer accessors. |
| [ADR 0009: Runtime-cardinality effect completeness with indexed family combinators](0009-runtime-cardinality-effect-completeness.md) | Accepted (implemented for multi-material hydro) | Sizes and names a Field family from per-member case-file mappings, keeps a trailing member axis with `block.member(name)` in Python callbacks, and gives C++ kernels opaque `FamilyIndex<Tag>` tokens with fill, fold, and scratch-derive combinators that visit every member. |
| [ADR 0010: Interpolate Fields relative to a carrier Field across AMR levels](0010-carrier-relative-amr-interpolation.md) | Proposed for maintainer review (implemented) | An operator can declare that part of a Field is carried by another in proportion to a constant; AMR limits the remainder, so results do not depend on the zero of energy. |
| [ADR 0011: Fill physical boundaries by kind, with one tagged loop per phase](0011-physical-boundary-fills.md) | Proposed for maintainer review (implemented) | The case file chooses outflow or reflecting per side; Fields declare vectors explicitly; the runtime fills all boxes together with a tagged `ParallelFor`, following Quokka. Outflow blocks inflow, and the runtime makes the inward mass flux exactly zero. |
| [ADR 0012: Record what leaves through each side of the domain](0012-boundary-ledger.md) | Proposed for maintainer review (implemented) | The runtime integrates the applied boundary fluxes over uncovered faces and checkpoints the totals, so conservation can be checked, and escaped material measured, with open boundaries. |
| [ADR 0013: Use HLLE as the default flux for material hydro](0013-hlle-default-flux.md) | Proposed for maintainer review (implemented) | The unsuffixed stiffened-gas operators use HLLE with an EOS-based Roe average. LLF stays available under the `_llf` names. |
