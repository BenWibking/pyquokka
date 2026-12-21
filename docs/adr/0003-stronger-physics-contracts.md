# ADR 0003: Hybrid Physics Contracts and Guarded Callback Seams

## Status

Accepted (core framework and Euler-hydro vertical slice implemented; MHD,
passive scalars, retry, particles, and cosmology extensions deferred to
vertical-slice co-landing with their concrete physics consumers).

## Context

Analysis of 18 months of Quokka commit history
([Quokka historical bug classification](../quokka-bug-classification.md))
identified five recurring correctness bug families that are easy to introduce
when kernels operate on raw scalar arrays and string-typed contracts:

1. **Inconsistent energy decomposition & scalar confusion** (e.g., omitting
   magnetic energy when recovering internal energy, passing total energy to an
   EOS, confusing absolute time with duration or grid velocity with particle
   velocity).
2. **Incomplete coupled updates** (omitting a conserved flux/source component
   or a passive-scalar / particle-birth slot).
3. **Stale or misordered lifecycle state** (reading unghosted state, mixing
   stage times, holding views across regrid epochs, or returning rank-local
   values from hierarchy diagnostics).
4. **Spatial centering, axis, and stencil errors** (axis-index confusion,
   `#if AMREX_SPACEDIM` face-offset divergence, reading outside declared ghost
   footprints).
5. **Unchecked metadata and schema drift** (free-form strings for dimensions,
   sampling, evolution, and transfer policies; callback signatures drifting
   from declared Task contracts).

Wrapping every internal Riemann-solver intermediate in a compile-time SI
dimensional-analysis library would inflate the authoring vocabulary and degrade
diagnostics. Conversely, relying solely on runtime string metadata does not
stop kernels from confusing components or axes at callback boundaries.

## Decision

PyQuokka adopts a **hybrid contract architecture** split across compile-time
guarded seams, plan validation, runtime lifecycle enforcement, and debug
sentinel auditing:

1. **Minimal guarded-seam nominal quantities**
   (`include/pyquokka/source/v1/quantity.hpp`,
   `include/pyquokka/physics/hydro.hpp`):
   - `Quantity<Meaning, Measure = Proper>` and `Vec3Quantity<Meaning, Measure>`
     are standard-layout, trivially copyable, `AMREX_GPU_HOST_DEVICE` wrappers
     whose raw constructor is private to `QuantityAccess`.
   - Domain headers expose short, namespace-scoped types
     (`pyquokka::hydro::{Density, Momentum, TotalEnergy, InternalEnergy,
     Pressure}`) and authoritative constitutive conversions
     (`recover_internal_energy`, `ideal_gas_pressure`).
   - Orthogonal `Measure` / `Frame` phantom tags (`Proper`, `GridFrame`,
     `ParticleFrame`, `Comoving<Formulation>`) compose without combinatorial
     type explosion, while internal numerical math (slopes, wave speeds, star
     states) remains plain `amrex::Real`.
   - Fixed-arity effect bundles (`EulerFaceFlux`, `FluxOf<T>`, `RateOf<T>`) are
     non-default-constructible so every required output must be explicitly
     constructed.
2. **Single typed task registration builder & concrete typed views**
   (`include/pyquokka/resolved_view.hpp`,
   `include/pyquokka/source/v1/invocations.hpp`,
   `include/pyquokka/source/v1/plugin.hpp`):
   - `typed_task(...)` declares serialized Task reads, per-read `Stencil`s, and
     flux/source contributions in lockstep with hand-authored typed view
     structs (`CellReadView<Q>`, `DirectionalFluxView<Q>`, `CellRateView<R>`),
     without code generation.
   - Untyped `OperatorInvocation::read()` / `flux()` / `source()` lookups are
     removed from the public callback surface; callbacks receive only their
     bound typed views, `TaskContext`, and `ParameterLookup`.
3. **Structured metadata, per-resource per-axis stencils, and lifecycle
   predicates** (`include/pyquokka/contracts.hpp`, `src/compiler/`):
   - Dimensions, layout, sampling, evolution, measure, frame, checkpoint
     policy, and AMR policy are structured C++ enums/structs validated for
     compatibility before allocation.
   - Reads carry per-resource, per-axis `Stencil` bounds that lower into
     per-axis `ghost_axes` on `StorageBinding` and `ResourceBinding`.
   - Schedule validation checks explicit plan-visible **Lifecycle Predicates**
     (`GhostsValid`, `CandidateValidated`, `HierarchySynchronized`,
     `CommittedStepStart`) and records `requires_predicates` /
     `establishes_predicates` in the canonical Execution Plan.
     ([ADR 0004](0004-plan-records-enforced-lifecycle-facts.md) later replaced
     the unenforced names in this list and added `forbids_predicates` and
     `invalidates_predicates`.)
   - Runtime execution enforces `HierarchyEpoch` and `StageTimeId` binding.
4. **Runtime-owned diagnostic reductions & typed index coordinates**
   (`include/pyquokka/source/v1/geometry.hpp`,
   `include/pyquokka/source/v1/invocations.hpp`):
   - `DiagnosticResults` accepts only `GlobalDiagnosticValue` produced by
     runtime-owned MPI collectives (`HierarchyReduction<T, Sum|Min|Max>`) or
     `IoProcessorResult<T>`, preventing rank-local values from leaking as
     hierarchy diagnostics.
   - `GlobalCellIndex`, `LocalCellIndex`, and `PhysicalPoint` require an owning
     `BoxCoordinates` or `LevelGeometry` for conversion.
5. **Debug / opt-in NaN contract sentinel auditing**
   (`src/runtime/amr_execution.{hpp,cpp}`):
   - Enabled by default in debug builds (`!NDEBUG`) and opt-in via
     `PYQUOKKA_AUDIT_CONTRACTS=1` in release builds, poisoning out-of-footprint
     read ghosts (per-axis), output contribution buffers, and undeclared
     component slices with a distinctive quiet-NaN sentinel.

## Consequences

- Common cross-physics errors (confusing total vs. internal energy, mixing
  axes, drifting callback signatures from Task contracts, returning rank-local
  diagnostics, scheduling unghosted `Advance` or out-of-order `FillPatch`, or
  overreading declared stencils) fail at compile time, plan compilation, or
  debug contract auditing rather than silently corrupting physics.
- Stock operators (`hydro_euler`, `advection_upwind`) and diagnostics
  (`conserved_mass`) have less boilerplate and zero measured instruction
  overhead from nominal quantity wrappers (verified in CI by
  `zero-overhead-codegen`).
- Future extensions (MHD `mhd::TotalEnergy` and `FaceReadView`, passive-scalar
  `CarryPolicy`, subdivided retry candidate buffers, particle `ExchangeEffect`
  conservation ledgers, and comoving adapters) co-land vertically with their
  first concrete physics consumers rather than speculatively ahead of physics.
