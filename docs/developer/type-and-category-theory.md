# Dependent types and category theory in PyQuokka

PyQuokka is implemented in C++20 and Python—not in a proof assistant like Lean
or Agda, and not with a general-purpose C++ category-theory library. However,
its two core architectural mechanisms borrow directly from **dependent type
theory** (for physics contracts) and **category theory** (for operator
composition).

Understanding those underlying concepts makes it easier to see *why* the source
interface (`pyquokka/source/v1`), the native graph compiler, and the runtime are
shaped the way they are—and where PyQuokka deliberately stops short of full
formal machinery to preserve zero inner-loop overhead and concise plugin code.

This page documents the **implemented prototype architecture**
([Architecture](../architecture.md),
[ADRs 0001–0008](../adr/overview.md)). Future extensions in
[Design Proposals](proposals.md) are noted only as deferred limits, not as
specifications. Capitalized domain terms follow
[`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md) and
[Domain vocabulary](glossary.md).

## At a glance

| Domain | Mathematical concept | PyQuokka realization | Primary enforcement phase | Reference |
| --- | --- | --- | --- | --- |
| **Physics contracts** (dependent type theory) | Value-indexed type families (`Term → Type`) | `CellReadView<Q, S>`, `FaceFluxView<F, A>`, `LoopFace<A>`, `GrownCell<G>`, `CellScratch<G, Q...>`, `PerAxis<T, N>`, `ResolvedView<T, Centering, AccessMode>`, `RealVectorParameter<N>` | C++ compile time | [ADR 0003](../adr/0003-stronger-physics-contracts.md), [ADR 0005](../adr/0005-static-stencil-offsets.md), [ADR 0007](../adr/0007-bounded-loop-combinators.md), [ADR 0008](../adr/0008-no-positional-indexing-in-user-code.md) |
| | Dependent functions (`Π`-types) & decidable proof obligations | `at<di, dj, dk>`, `along<A, n>`, `neighbor<n>`, `for_each_cell`/`for_each_face`/`reduce_cells`/`derive_cells`, `DirectionalFluxView::axis<A>()`, `PerAxis::along<A>()`, `for_each_axis` singletons | C++ compile time | [ADR 0005](../adr/0005-static-stencil-offsets.md), [ADR 0007](../adr/0007-bounded-loop-combinators.md), [ADR 0008](../adr/0008-no-positional-indexing-in-user-code.md) |
| | Lockstep static/dynamic coupling | `typed_task(...)` with `read_field<Q, S>(field)` binding serialized `Stencil` and typed view in one declaration | C++ compile time + plan compilation | [ADR 0003](../adr/0003-stronger-physics-contracts.md), [ADR 0005](../adr/0005-static-stencil-offsets.md) |
| | Refinement types (`Σ`-types) & sealed witnesses | `Quantity<Meaning, Measure>`, `QuantityAccess`, `Checked<T>`, `recover_internal_energy` → `ideal_gas_pressure`, `GlobalDiagnosticValue` | C++ compile time + runtime check | [ADR 0003](../adr/0003-stronger-physics-contracts.md) |
| | Indexed Hoare logic / typestate | Plan-visible `Lifecycle Predicate`s (`requires`, `forbids`, `establishes`, `invalidates`); runtime `HierarchyEpoch` & `StageTimeId` | Plan compilation + runtime | [ADR 0004](../adr/0004-plan-records-enforced-lifecycle-facts.md) |
| **Operator composition** (category theory) | Typed interfaces (objects) & effect morphisms | `Method-of-Lines Operator` `Task`s map read products to `Transport Flux` or `Local Source` effects; only `Advance` creates next state | Plan compilation + C++ compile time | [ADR 0001](../adr/0001-separate-transport-fluxes-and-local-sources.md) |
| | Commutative monoid enrichment & homomorphisms | Private zeroed scratch (`0`), pointwise accumulation (`+`), separated `Transport Flux` vs. `Local Source` monoids, reflux homomorphism | Runtime + plan compilation | [ADR 0001](../adr/0001-separate-transport-fluxes-and-local-sources.md) |
| | Naturality / parametricity & structural recursion | Physics-agnostic `ExplicitMethod` Runge-Kutta tableaus; `ScheduleBuilder::subcycled_amr(method)` recursion over AMR depth | Plan compilation | [ADR 0002](../adr/0002-bounded-amr-subcycles.md) |
| | Products, semilattices, & monoidal reductions | Multi-field view products, per-axis stencil join (`∨`), timestep constraint meet (`min`), MPI diagnostic monoids (`Sum`/`Min`/`Max`) | Plan compilation + runtime | [ADR 0003](../adr/0003-stronger-physics-contracts.md) |
| | Structure-preserving functors | Deterministic lowering: `Semantic Graph → Resolved Graph → Execution Plan → Runtime` | Plan compilation + runtime | [Architecture](../architecture.md) |

---

## Part 1: Dependent type theory in physics contracts

In a simply typed language, types depend only on other types (for example,
`std::vector<double>`). In **dependent type theory**, types can also depend on
*values* (for example, a vector type indexed by its length `n`, or a view type
indexed by a stencil `S`), and logical preconditions can be expressed as types
whose inhabitants act as **proofs** or **witnesses**.

PyQuokka adopts five ideas from dependent type theory—encoded through C++20
non-type template parameters, sealed constructors, and plan-time state
validation—to prevent the historical regression families catalogued in
[Quokka historical bug classification](../quokka-bug-classification.md).

### 1. Value-indexed type families (`Term → Type`)

A **type family** maps a value `i : I` to a distinct type `F(i)`. Two values of
the index produce two incompatible types, even when their underlying memory
representation is identical.

PyQuokka uses value-indexed type families across its callback boundary
([`resolved_view.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/resolved_view.hpp),
[`contracts.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/contracts.hpp)):

- **`CellReadView<QuantityT, Stencil S>`** ([ADR 0005](../adr/0005-static-stencil-offsets.md)):
  `S` is a compile-time `Stencil` *value* holding per-axis `[lower, upper]`
  index bounds. A view with a one-cell stencil (`[-1, 1]`) and a view with a
  two-cell stencil (`[-2, 2]`) have different C++ types, even though both wrap
  the exact same `amrex::Box` and `amrex::Array4<amrex::Real const>`.
- **`FaceFluxView<FluxT, Axis A>` and `LoopFace<A>`**: indexed by the
  coordinate axis value `A : Axis` (`Axis::x`, `Axis::y`, `Axis::z`). Storing
  into a `FaceFluxView<FluxT, Axis::x>` requires a `LoopFace<Axis::x>`; passing
  an `x`-face loop index to a `y`-face flux view is a compile error.
- **`ResolvedView<T, Centering, AccessMode>`**: indexed by centering (`cell` vs.
  `face`) and access mode (`read`, `create`, `contribute`), with `static_assert`
  enforcing `const T` for reads and mutable `T` for writes.
- **`RealVectorParameter<N>`**: a length-indexed vector parameter whose lookup
  returns `std::array<amrex::Real, N>` (the standard dependent `Vec n` family
  restricted to compile-time `N`), alongside **`PerAxisRealParameter`**, whose
  lookup returns `PerAxis<amrex::Real>`.

Alongside value indices, **Canonical Physical Quantities**
(`Quantity<Meaning, Measure>` and `Vec3Quantity<Meaning, Measure>` in
[`quantity.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/source/v1/quantity.hpp))
use nominal phantom tags to separate physically distinct quantities that share
the same `amrex::Real` storage:

- `hydro::TotalEnergy` vs. `hydro::InternalEnergy`
  ([`hydro.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/physics/hydro.hpp));
- `AbsoluteTime` vs. `Duration` (allowing `AbsoluteTime + Duration → AbsoluteTime`
  and `AbsoluteTime - AbsoluteTime → Duration`, while rejecting
  `AbsoluteTime + AbsoluteTime`);
- `GridVelocity` (`Vec3Quantity<VelocityTag, GridFrame>`) vs.
  `ParticleVelocity` (`Vec3Quantity<VelocityTag, ParticleFrame>`).

The `Measure` / `Frame` parameter (`Proper`, `GridFrame`, `ParticleFrame`,
`Comoving<Formulation>`) composes orthogonally with `Meaning` rather than
multiplying distinct hand-written classes. Physical dimensions themselves live
as structured `DimensionSpec` exponents on each `Field` / `Semantic Type` in
the Semantic Graph and Execution Plan rather than as a C++ template algebra on
`Quantity`, keeping kernel intermediates plain `amrex::Real` with zero codegen
overhead (guarded by `tests/check_zero_overhead.py`).

### 2. Dependent functions (`Π`-types), opaque index tokens, and decidable proofs

In dependent type theory, a **dependent function type** (`Π`-type) has the form:

```text
f : Π (x : A), P(x) → B(x)
```

Both the precondition proof `P(x)` and the return type `B(x)` may depend on the
input value `x`. PyQuokka uses three C++ encodings of this pattern:

#### Statically checked stencil offsets

Reading a neighbor cell from a `CellReadView<Q, S>` has the conceptual
dependent signatures:

```text
at       : Π (di, dj, dk : int),  S.contains_cell_offset(di, dj, dk)   → LoopCell    → Q
neighbor : Π (A : Axis) (n : int), S.contains_face_offset(A, n)        → LoopFace(A) → Q
```

In [`resolved_view.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/resolved_view.hpp),
the offset values `(di, dj, dk)` or `normal` are non-type template parameters,
and the membership proof is a decidable `constexpr` predicate discharged by
`static_assert`:

```cpp
template <int normal, Axis A>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
neighbor(LoopFace<A> face) const noexcept {
  static_assert(S.contains_face_offset(static_cast<int>(A), normal),
                "face-relative read offset is outside the Stencil declared "
                "for this CellReadView");
  return load(face.i() + (A == Axis::x ? normal : 0),
              face.j() + (A == Axis::y ? normal : 0),
              face.k() + (A == Axis::z ? normal : 0));
}
```

For a declared axis range `[lower, upper]`, `contains_face_offset` requires
`lower ≤ normal < upper`: face `f` sits between cells `f - 1` and `f`, so its
flux updates both cells and any cell read at `f + normal` must lie within the
declared stencil of *both* cells.

For this proof obligation to mean anything, kernels must not be able to compute
unchecked offsets like `i + 5` and pass them in. `LoopCell` and `LoopFace<A>`
are therefore **opaque index tokens** (analogous to bounded indices `Fin N`):
they support no arithmetic, and only the loop helpers `for_each_cell`,
`for_each_face`, and `reduce_cells` can construct them. Each helper takes its
bounds from a typed view, so a kernel can neither shift an index nor choose an
oversized loop box
([ADR 0007](../adr/0007-bounded-loop-combinators.md)).

`derive_cells<G, Q...>` fills plugin-private scratch on the update box grown by
a stencil `G`. Its token, `GrownCell<G>`, carries `G` in its type, so the proof
covers the whole grown box:

```text
at : Π (di, dj, dk : int), S.contains_grown_cell_offset(G, di, dj, dk) → GrownCell(G) → Q
```

Debug-mode NaN sentinel auditing (`PYQUOKKA_AUDIT_CONTRACTS=1`) remains an
independent check for unwritten or non-finite outputs.

#### Dependent elimination over axes with singleton types

In C++, a runtime `int dir` cannot select a differently typed
`FaceFluxView<FluxOf<Q>, A>`. PyQuokka bridges this with **singleton types**—a
standard dependent-type-emulation technique where each compile-time value `A`
corresponds to a one-inhabitant type `std::integral_constant<Axis, A>`:

```cpp
pyquokka::for_each_axis([&](auto axis_tag) {
  constexpr pyquokka::Axis A = axis_tag.value;
  auto const face_flux = fluxes.density.template axis<A>(); // FaceFluxView<FluxOf<Density>, A>
  // ...
});
```

Here `DirectionalFluxView<Q>::axis<A>()` is a dependent projection whose return
type depends on the value `A`, and `for_each_axis` eliminates over the finite
set of active axes (`x` in 1D; `x`, `y` in 2D) without `#if AMREX_SPACEDIM`
duplication.

#### Typed parameter lookup

`ParameterLookup::get(handle)`
([`source/v1/contracts.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/source/v1/contracts.hpp))
similarly maps each typed parameter handle to its value-indexed return type
(`IntegerParameter → std::int64_t`, `RealParameter → amrex::Real`,
`RealVectorParameter<N> → std::array<amrex::Real, N>`,
`PerAxisRealParameter → PerAxis<amrex::Real>`,
`SemanticTypeParameter → std::string_view`).

### 3. Single-declaration lockstep binding

A recurring hazard when embedding dependent types into C++ is **static/dynamic
drift**: the kernel's template parameter says stencil `2`, while the runtime
metadata says stencil `1`, or the callback reads a `Field` the `Task` never
declared.

PyQuokka closes this gap with `typed_task(...)` and `read_field<Q, S>(field)`
([`source/v1/plugin.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/source/v1/plugin.hpp)):

- `ReadBinding<Q, S>` carries both the runtime `Field` handle and the
  compile-time `Stencil` value `S`.
- Calling `.reads<HydroViews>(read_field<Density, hydro_stencil>(density), ...)`
  simultaneously records `S` on the serialized `Task` contract (which the
  compiler lowers into per-axis `ghost_axes`) **and** constructs
  `CellReadView<Density, hydro_stencil>` for the callback. If `HydroViews`
  declares a different stencil or quantity, aggregate initialization fails to
  compile.
- `TypedTaskBuilder<ReadViews, FluxViews, SourceViews>` transitions its type
  parameters from `NoViews` to the declared view structs, determining the exact
  callback signature accepted by `.timestep(...)` and `.evaluate_rhs(...)`.
  Untyped view lookups on `OperatorInvocation` are private to
  `detail::InvocationAccess` and unreachable from plugin code.

### 4. Refinement types (`Σ`-types), witness types, and total construction

A **refinement type** `{x : T | P(x)}`—equivalently a **dependent pair**
(`Σ`-type) `Σ (x : T), P(x)` pairing a value `x` with a proof of `P(x)`—restricts
values to those satisfying a predicate.

Because mesh field values come from runtime floating-point arithmetic,
value-dependent physical invariants (positivity, finiteness, admissibility)
cannot be proved at C++ compile time. PyQuokka instead uses **sealed witness
types** (smart constructors) combined with `Checked<T>` (representing the sum
type `1 + {x : T | P(x)}`):

- **Authoritative constitutive conversions**
  ([`hydro.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/physics/hydro.hpp)):
  `Quantity<Meaning, Measure>` has a private raw constructor accessible only to
  `QuantityAccess`. A kernel cannot relabel an arbitrary `amrex::Real` as
  `hydro::InternalEnergy`. Instead, `recover_internal_energy(TotalEnergy,
  Momentum, Density)` checks `density > 0`, finiteness, and
  `E - |m|² / (2ρ) > 0`, returning `Checked<InternalEnergy>`. Callers must
  check `.ok()` before unwrapping, and `ideal_gas_pressure` accepts only
  `InternalEnergy`—never `TotalEnergy` or raw `amrex::Real`.
- **MPI-consensus witnesses**
  ([`invocations.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/source/v1/invocations.hpp)):
  `HierarchyReduction<T, Op>` and `IoProcessorResult<T>` have private
  constructors friended only to `DiagnosticInvocation`. `DiagnosticResults`
  accepts only `GlobalDiagnosticValue`, which can be constructed solely from a
  runtime-executed MPI reduction (`reduce_sum`, `reduce_min`, `reduce_max`), a
  broadcast (`broadcast_from_io`), or `derived_from(reduction, value)`. The type
  witnesses that MPI consensus actually occurred, preventing rank-local scalars
  from leaking as global diagnostics.
- **Coordinate-space witnesses**
  ([`geometry.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/source/v1/geometry.hpp)):
  `GlobalCellIndex`, `LocalCellIndex`, and `PhysicalPoint` are distinct,
  non-convertible types. Converting between global and local indices requires an
  owning `BoxCoordinates` (which validates box containment), and mapping a cell
  to physical coordinates requires `LevelGeometry`.
- **Eliminating partial outputs**: `FluxOf<T>`, `RateOf<T>`, and
  `hydro::EulerFaceFlux` delete their default constructors (`= delete`). Removing
  the uninitialized inhabitant forces fixed-arity effect bundles to be totally
  constructed—a kernel cannot silently omit a conserved flux component.

### 5. Indexed Hoare logic / typestate: Lifecycle Predicates and epochs

In **Hoare Type Theory** and **indexed typestate** systems, stateful operations
are typed as state transitions `{P} op {Q}` where preconditions `P` and
postconditions `Q` are predicates indexed by locations.

PyQuokka splits this concept cleanly between **plan compilation** and
**runtime execution** so that it works for any runtime `max_level` (0–20)
without C++ template blowup:

#### Plan-time Lifecycle Predicates

In [`src/compiler/lifecycle_rules.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/compiler/lifecycle_rules.cpp)
([ADR 0004](../adr/0004-plan-records-enforced-lifecycle-facts.md)), every
schedule operation is governed by a single table of rules over four finite,
level- or interface-indexed boolean predicates:

- `GhostsValid(level=L)` for `L ∈ [0, max_level]`
- `CandidateValidated(level=L)` for `L ∈ [0, max_level]`
- `FluxDebtLive(level=L)` for coarse–fine interface `L ↔ L+1`, `L ∈ [0, max_level - 1]`
- `AverageDownPending(level=L)` for coarse–fine interface `L ↔ L+1`, `L ∈ [0, max_level - 1]`

Each rule row specifies four indexed sets—positive preconditions (`needs`),
negative preconditions (`forbids`), additions (`sets`), and deletions
(`clears`)—matching a Hoare/STRIPS transition:

```text
{ needs ∧ ¬forbids }   op(level=L)   { (state \ clears) ∪ sets }
```

Three examples from the rule table show how physical and AMR invariants become
mechanical state transitions:

- **Affine consumption of ghost validity:** the first stage of `Advance(L)`
  requires `GhostsValid(L)` and immediately invalidates `GhostsValid(L)`, so a
  second un-refilled step cannot reuse stale ghosts.
- **Reflux before average-down:** when operators contribute a `Transport Flux`,
  `Advance` sets `FluxDebtLive` on adjacent interfaces; `Reflux(L)` requires and
  clears `FluxDebtLive(L)` and sets `AverageDownPending(L)`; `AverageDown(L)`
  **forbids** `FluxDebtLive(L)` and clears `AverageDownPending(L)`.
- **Synchronized hierarchy as a conjunction of facts:** `Diagnostics` and
  `OptionalCheckpoint` require `CandidateValidated(level=0)` and forbid
  `CandidateValidated(level=1..max_level)`, `FluxDebtLive(level=0..max_level-1)`,
  and `AverageDownPending(level=0..max_level-1)`. There is no opaque
  "synchronized" flag—synchronization is literally the enforced conjunction of
  those predicates.

Every node in the Resolved Graph and canonical Execution Plan records the exact
resolved `requires_predicates`, `forbids_predicates`, `establishes_predicates`,
and `invalidates_predicates` that were enforced when compiling it.

#### Dynamic generational indices at runtime

Because regridding happens dynamically when refinement criteria trigger, mesh
ownership lifetimes cannot be fixed at compile time. PyQuokka uses two
lightweight dynamic indices:

- **`HierarchyEpoch`**
  ([`contracts.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/contracts.hpp),
  [`synchronized_hierarchy.hpp`](https://github.com/BenWibking/pyquokka/blob/main/src/runtime/synchronized_hierarchy.hpp)):
  a monotonic generation counter incremented on regrid.
  `SynchronizedHierarchyView` captures the epoch at creation and aborts on any
  access if regridding advances it; `StepExecutor` verifies that the epoch does
  not change mid-stage.
- **`StageTimeId`**: binds `(level, level_step, stage_index)` uniformly across
  all views passed to an operator invocation.

### 6. Where PyQuokka deliberately stops short of full dependent types

Full dependent type systems allow arbitrary expressions in types and can prove
deep mathematical theorems inside the type checker, at the cost of manual proof
terms, slow checking, and uncertain (or impossible) integration with C++/AMReX. PyQuokka instead
uses a **four-phase hybrid boundary**
([ADR 0003](../adr/0003-stronger-physics-contracts.md)):

| Phase | What it enforces | What it intentionally leaves to later phases |
| --- | --- | --- |
| **C++ compile time** | Nominal `Quantity` tags, `Axis` / `Centering` / `AccessMode` indices, static `Stencil` offset bounds, bounded loop combinators with opaque `LoopCell`/`LoopFace`/`GrownCell` tokens, private typed-view constructors, `CellScratch`, `PerAxis`, non-default-constructible fixed-arity effects, lockstep `typed_task` binding, MPI reduction witnesses | Runtime component graphs, runtime `max_level`, floating-point value refinements |
| **Plan compilation** | `Semantic Type` compatibility, unique `Field` ownership, unique `Capability` providers, `Local Source` zero-stencil & authority rules, RK stage weights, subcycle nesting, `Lifecycle Predicate` transitions | Dynamic regrid epochs, actual floating-point values inside cells |
| **Runtime guards** | `HierarchyEpoch`, `StageTimeId`, `Checked<T>` positivity/finiteness, box containment, `SynchronizedHierarchyView` synchronization invariants | Unwritten or non-finite outputs and raw `amrex::Array4` bypasses in release builds (unless auditing is enabled), numerical accuracy |
| **Debug auditing & property tests** | `PYQUOKKA_AUDIT_CONTRACTS=1` NaN poisoning of out-of-footprint ghosts, undeclared slices, and output scratch; Hypothesis tests for positivity, boundedness, consistency, symmetry, transpose equivariance, and box-decomposition invariance | Formal machine-checked proofs of PDE convergence |

---

## Part 2: Category theory in operator composition

Category theory studies systems through **objects** (typed interfaces or
states), **morphisms** (composable transformations between objects),
**algebraic laws** (identity, associativity, commutativity, naturality), and
**functors** (structure-preserving translations between domains).

PyQuokka does not expose abstract `Category` or `Monad` C++ templates to plugin
authors. Instead, its compiler and runtime bake a small, rigid set of
categorical structures directly into how `Method-of-Lines Operator`s,
integrators, diagnostics, and AMR lifecycle nodes compose.

### 1. Two levels of objects and morphisms

A central design decision in PyQuokka
([ADR 0001](../adr/0001-separate-transport-fluxes-and-local-sources.md)) is
separating **physics evaluation** from **state transition**. They live at two
different categorical levels:

1. **The physics right-hand-side level (effect morphisms):**
   A `Method-of-Lines Operator` `Task` is **not** an endomorphism
   `State → State` on conserved fields. In fact, `validate_component_task`
   ([`src/compiler/contract_validation.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/compiler/contract_validation.cpp))
   rejects any operator `Task` that attempts to `create` next state. Instead,
   an operator `Task` is a morphism from a finite product of typed read views
   into one of two distinct effect spaces:

   ```text
   Transport Task :  CellRead(Q_1, S_1) × … × CellRead(Q_m, S_m)  ──▶  FaceFlux(Q_1') × … × FaceFlux(Q_p')
   Source Task    :  CellRead(Q_1, 0)   × … × CellRead(Q_m, 0)    ──▶  CellRate(Q_1') × … × CellRate(Q_q')
   ```

   Only the runtime's finite-volume stage update maps
   `(step_start, stage_input, FaceFlux, CellRate)` to the next `Runge-Kutta Stage`
   state.

2. **The Execution Plan level (lifecycle-state transitions):**
   In the Resolved Graph and Execution Plan, the **objects** are hierarchy
   lifecycle states—assignments of the four `Lifecycle Predicate`s across
   levels `0 .. max_level`—and the **morphisms** are schedule operations
   (`FillGhosts`, `FillPatch`, `Advance`, `Reflux`, `AverageDown`,
   `CommitFineSubstep`, `Diagnostics`, `CommitCoarseStep`, …). Sequential
   composition `f ; g` is valid precisely when the post-state produced by `f`
   satisfies `g`'s `requires` and avoids `g`'s `forbids`. `apply_lifecycle_rules`
   verifies that the entire coarse-step schedule is a well-typed composable path.

### 2. Commutative monoid enrichment: parallel additive composition

If physics operators were composed sequentially as state endomorphisms
`T_2 ∘ T_1 : State → State`, composition would be order-dependent and an
operator could overwrite or corrupt another operator's updates.

PyQuokka avoids this by composing `Method-of-Lines Operator`s **in parallel**
into effect spaces that form **commutative monoids** `(M, +, 0)` (pointwise
addition with zero as identity, modulo floating-point rounding):

- **Identity (`0`):** before invoking each operator `Task` inside `Advance`,
  `StepExecutor`
  ([`src/runtime/step_executor.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/runtime/step_executor.cpp))
  gives it private, zeroed contribution scratch (`flux_scratch`,
  `source_scratch`). An operator that contributes nothing to a `Field` leaves
  the identity element `0`.
- **Composition (`+`):** every operator evaluates against the **same** immutable
  `stage_input`, and the runtime accumulates their contributions separately into
  the stage's combined flux and source buffers (`amrex::MultiFab::Add`):

  ```text
  F_stage(U) = F_1(U) + F_2(U) + … + F_k(U)    (Transport Flux monoid on faces)
  S_stage(U) = S_1(U) + S_2(U) + … + S_m(U)    (Local Source monoid on cells)
  ```

Because hom-sets into `FaceFlux` and `CellRate` are enriched over commutative
monoids, operators compose additively without knowing about one another, without
sharing mutable buffers, and without depending on registration order.

#### Why separating Transport Flux and Local Source preserves a monoid homomorphism

Inside `apply_stage_update`
([`src/runtime/amr_execution.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/runtime/amr_execution.cpp)),
the runtime maps the product `(F_stage, S_stage)` into the cell-centered rate
of change via the discrete conservation law:

```text
RHS(F, S) = S - ∇_h · F
```

Crucially, AMR coarse–fine flux-register accumulation is a **monoid
homomorphism** defined **only** on the `Transport Flux` channel:

```text
Φ : FaceFlux ──▶ FluxRegister
Φ(F_1 + F_2) = Φ(F_1) + Φ(F_2),    Φ(0) = 0
```

Each stage's combined face flux `F_stage` is accumulated with its Runge-Kutta
flux weight `w_s`, scaled by `Δt · face_area`, and sent to adjacent coarse–fine
flux registers; `Local Source`s map identically to zero in the flux register.

If a transport operator lowered its own flux into a cell-centered divergence
`-∇_h · F` and emitted it as a `Local Source`, the boundary flux information
needed by `Φ` would be erased and conservation at coarse–fine interfaces would
silently break. [ADR 0001](../adr/0001-separate-transport-fluxes-and-local-sources.md)
protects this algebraic separation by:

- giving `Transport Flux` and `Local Source` distinct `Resource` kinds,
  distinct typed views (`DirectionalFluxView` vs. `CellRateView`), and distinct
  capabilities (`Capability::flux` vs. `Capability::physical_source`);
- requiring `Stencil::zero()` on every `Local Source` `Task` (preventing a
  flux divergence from masquerading as a local source); and
- forbidding a single `Task` from contributing both a `Transport Flux` and a
  `Local Source` for the same `Field`.

### 3. Naturality and structural recursion: integrators and AMR subcycling

In category theory, a construction is **natural** (or parametrically
polymorphic) when it works uniformly across every object without inspecting or
special-casing the object's internal structure.

PyQuokka's integrator architecture
([`source/v1/schedule.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/source/v1/schedule.hpp),
[`plugins/integrator_ssprk2.cpp`](https://github.com/BenWibking/pyquokka/blob/main/plugins/integrator_ssprk2.cpp))
achieves this at two orthogonal layers:

1. **Parametric Runge-Kutta stage algebra (`ExplicitMethod`):**
   An integrator plugin declares only generic affine stage weights
   `(evaluation_time, start_weight, input_weight, rhs_weight)`:

   ```text
   U^(s+1) = start_weight · U^(0) + input_weight · U^(s) + rhs_weight · Δt · (S(U^(s)) - ∇_h · F(U^(s)))
   ```

   with `start_weight + input_weight = 1`, non-negative weights, and derived
   flux weights satisfying `Σ w_s = 1` (and `Σ w_s c_s = 1/2` for multi-stage
   methods, checked in
   [`src/compiler/schedule_validation.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/compiler/schedule_validation.cpp)).
   The integrator never names a `Field`, `Semantic Type`, or physics component.
   It is a polymorphic combinator that lifts *any* system of conserved `Field`s
   and `Method-of-Lines Operator`s into a time-stepping schedule while
   preserving discrete conservation uniformly across all fields.

2. **Structural recursion over AMR depth (`ScheduleBuilder::subcycled_amr`):**
   `ScheduleBuilder::subcycled_amr(method)` is a higher-order combinator—an
   inductive fold over refinement levels `0 .. max_level`
   ([ADR 0002](../adr/0002-bounded-amr-subcycles.md))—that wraps *any*
   level-local `ExplicitMethod` in ratio-2 AMR subcycling:

   ```text
   Step(L, M) =
     [if L < max_level: MaybeRegrid(L) ; ZeroFluxRegister(L)]
     ; (FillGhosts(0) if L == 0 else FillPatch(L))
     ; Integrate(L, M)
     ; [if L < max_level: BeginSubcycle(L+1, repeat=2) ; Step(L+1, M) ; EndSubcycle(L+1)
                          ; Reflux(L) ; AverageDown(L)]
     ; [if L > 0: CommitFineSubstep(L)]
   ```

   followed at the top level by
   `Diagnostics ; SteeringSafePoint ; OptionalCheckpoint ; CommitCoarseStep`.

   Notice how inter-level AMR recursion and level-local time integration factor
   orthogonally: Forward Euler and SSP-RK2 supply only their `ExplicitMethod`
   tableaus and reuse the exact same subcycling combinator.

### 4. Products, semilattices, and monoidal reductions

Several compiler and runtime composition rules are universal constructions in
order theory and category theory (where a preorder with joins or meets is a thin
category with finite coproducts or products):

- **Finite products for multi-field tasks:** a `Task`'s read interface
  (`HydroViews = Density × Momentum × TotalEnergy`) and flux interface
  (`HydroFluxes = Flux(Density) × Flux(Momentum) × Flux(TotalEnergy)`) are
  finite Cartesian products of typed views bound in lockstep by `typed_task`.
- **Bounded join-semilattice for stencil and ghost inference**
  (`plan_storage` in
  [`src/compiler/lowering.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/compiler/lowering.cpp)):
  when multiple `Task`s read the same `Field` with per-axis `Stencil`s
  `S_1, S_2, …`, the allocated ghost width on each axis is their least upper
  bound (join `∨`), with `Stencil::zero()` as bottom `⊥`:

  ```text
  ghost_axes(field, axis) = ⋁_{t reads field} ghost_width(S_{t,field}, axis)
                          = max_{t reads field} max(|lower_{t,field,axis}|, |upper_{t,field,axis}|)
  ```

  `AmrHierarchy` allocates the join width once, while each individual `Task` is
  still checked statically (and poisoned under `PYQUOKKA_AUDIT_CONTRACTS=1`)
  against its own narrower `S_{t,field} ≤ ghost_axes(field)`.
- **Meet-semilattice / min-monoid for timestep constraints**
  (`StepExecutor::select_timestep` in
  [`src/runtime/step_executor.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/runtime/step_executor.cpp)):
  each operator `Task`'s `.timestep(...)` callback returns a stability bound in
  `(0, +∞]`, where `+∞` is the identity element ("no constraint"). Composing
  operators across tasks, levels (rescaled by `1 / dt_scale`), boxes, and MPI
  ranks combines constraints via the commutative monoid
  `((0, +∞], min, +∞)`.
- **Commutative monoid homomorphisms for MPI diagnostics**
  ([`invocations.hpp`](https://github.com/BenWibking/pyquokka/blob/main/include/pyquokka/source/v1/invocations.hpp)):
  `DiagnosticInvocation` exposes `reduce_sum` `(ℝ, +, 0)`, `reduce_min`
  `(ℝ ∪ {+∞}, min, +∞)`, and `reduce_max` `(ℝ ∪ {-∞}, max, -∞)`. Because AMR
  cells are partitioned across MPI ranks and masked by `included` (so each
  uncovered physical cell belongs to exactly one level and one rank), restricting
  collective reductions to associative, commutative monoids guarantees
  rank-count-independent results.

### 5. Structure-preserving functors across the compiler pipeline

A **functor** maps objects and morphisms from one structured domain to another
while preserving composition and identities. PyQuokka's compiler pipeline
([`src/compiler/graph.cpp`](https://github.com/BenWibking/pyquokka/blob/main/src/compiler/graph.cpp),
[Architecture](../architecture.md)) is a chain of deterministic,
structure-preserving translations:

```text
  Python case description
            │
            ▼
     Semantic Graph       (components, Semantic Types, Fields, Stencils, Capabilities)
            │  validate_contracts + validate_schedule + record_lifecycle_facts
            ▼
     Resolved Graph       (versioned Resources, expanded AMR nodes, enforced Lifecycle Predicates)
            │  plan_storage + bind_nodes
            ▼
     Execution Plan       (packed StorageBindings, joined ghost_axes, BoundNodes, InvocationBindings)
            │  StepExecutor::execute_coarse_step
            ▼
     AMReX Runtime        (MultiFabs, flux registers, stage updates, SynchronizedHierarchyView)
```

Each stage preserves the invariants established by the previous stage while
refining representation:

- **Semantic Graph → Resolved Graph** validates unique `Field` ownership,
  unique `Capability` providers, structured metadata compatibility, `Local
  Source` restrictions, RK stage algebra, subcycle structure, and the
  `Lifecycle Predicate` state machine—stamping every node with the exact facts
  enforced at it.
- **Resolved Graph → Execution Plan** maps logical `Field`s to packed
  `StorageBinding` offsets and stencil-joined `ghost_axes`, binds generic
  `Advance` and `Diagnostics` nodes to concrete operator and diagnostic
  `InvocationBinding`s, and fixes concrete `dt_scale` and `time_offset` values.
- **Execution Plan → AMReX Runtime** interprets the plan deterministically,
  preserving loop nesting (`BeginSubcycle` / `EndSubcycle`), private scratch
  isolation, RK flux-register weighting, and synchronized observation views.

Canonical JSON serialization and SHA-256 hashing of the `Execution Plan` (along
with the build identity) give this functorial pipeline a checkable equivalence
invariant: checkpoints verify exact plan and provenance identity before reading
any field data.

### 6. Deliberate limits of operator composition today

PyQuokka intentionally restricts its compositional algebra compared to general
task-graph frameworks (see
[Comparison with Quokka, Uintah, and Parthenon](../architecture-comparison.md)):

- **No arbitrary sequential operator splitting yet:** Strang/Godunov splitting
  of non-commuting operators, stiff cell-local solves (`Local Update` tasks),
  transient preparation `Field`s, and subdivided timestep retry are **not** part
  of the implemented v1 interface (they are explored in the unaccepted proposal
  [Proposal: Heterogeneous physics execution](../physics-execution-design.md)).
- **No user-facing categorical DSL:** plugin authors never write monad
  transformers or compose raw morphisms by hand; they declare `Field`s,
  `typed_task(...)`s, and `ExplicitMethod`s against the fixed `pyquokka/source/v1`
  surface.

That restriction is the point: keeping operator composition inside a narrow
algebra—additive `Method-of-Lines Operator`s over separated `(Transport Flux,
Local Source)` monoids, lifted parametrically by `ExplicitMethod` and
`subcycled_amr`—is what makes coarse–fine conservation, per-axis ghost
inference, `Lifecycle Predicate` verification, and deterministic plan hashing
simple and mechanically checkable.

---

## How the two halves reinforce each other

Dependent type theory and category theory play complementary roles in PyQuokka:

- **Dependent type theory guards every wire.** It ensures that the data flowing
  into and out of each `Task` carries the right nominal physical meaning,
  coordinate axis, stencil bound, constitutive witness, MPI-consensus witness,
  and AMR lifecycle state.
- **Category theory governs how the wires connect.** It ensures that multiple
  operators compose additively without clobbering one another, that transport
  fluxes preserve the coarse–fine reflux homomorphism, that integrators and AMR
  subcycling lift arbitrary conserved physics uniformly, and that compiler
  lowering preserves those guarantees from Python case description down to
  AMReX `MultiFab` execution.

## Further reading

- [Architecture](../architecture.md)
- [Domain vocabulary](glossary.md)
- [Plugin authoring and operator testing](../plugin-authoring.md)
- [Comparison with Quokka, Uintah, and Parthenon](../architecture-comparison.md)
- [Quokka historical bug classification](../quokka-bug-classification.md)
- [ADR 0001: Separate Transport Fluxes and Local Sources](../adr/0001-separate-transport-fluxes-and-local-sources.md)
- [ADR 0002: Bounded AMR subcycles](../adr/0002-bounded-amr-subcycles.md)
- [ADR 0003: Hybrid Physics Contracts and Guarded Callback Seams](../adr/0003-stronger-physics-contracts.md)
- [ADR 0004: The plan records the lifecycle facts that were enforced](../adr/0004-plan-records-enforced-lifecycle-facts.md)
- [ADR 0005: Static stencil offsets in typed read views](../adr/0005-static-stencil-offsets.md)
- [ADR 0007: Bounded loop combinators for opaque cell and face tokens](../adr/0007-bounded-loop-combinators.md)
- [ADR 0008: No positional indexing in user-authored code](../adr/0008-no-positional-indexing-in-user-code.md)
