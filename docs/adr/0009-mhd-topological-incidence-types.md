# ADR 0009: Topological incidence types for constrained-transport MHD

## Status

Draft — design record only; implementation deferred to co-landing with the first
constrained-transport MHD physics consumer (and `Layout::face_vector()` /
`AmrPolicy::divergence_preserving` runtime support), per
[ADR 0003](0003-stronger-physics-contracts.md) and `AGENTS.md`.

## Context

Constrained-transport (CT) magnetohydrodynamics preserves the discrete
divergence-free condition `∇·B = 0` to machine precision by storing magnetic
flux densities on **cell faces** (`Layout::face_vector()`) and updating them via
the discrete curl of **edge-centered electromotive forces (EMFs)**.

Historically in Quokka, face- and edge-staggered indexing has been a frequent
source of silent corruption
([Quokka historical bug classification](../quokka-bug-classification.md)):

- passing an `x`-face array where a `y`-face or transverse component is
  expected (`#1278` — orthogonal `B`-field indexing corrupted when passive
  scalars shifted component offsets);
- confusing normal versus transverse offsets in EMF averaging across the four
  faces meeting an edge;
- applying a cell-centered divergence update or non-divergence-preserving AMR
  interpolation to face-centered `B`; and
- feeding `mhd::TotalEnergy` (`E_int + E_kin + E_mag`) into the 3-argument
  pure-hydro internal-energy recovery (omitting `E_mag`: `#1420`, `#1481`,
  `#1886`, `#1960`, `#2044`, `#2158`).

[ADR 0005](0005-static-stencil-offsets.md) and
[ADR 0007](0007-bounded-loop-combinators.md) already check normal face-relative
reads (`CellReadView<Q, S>::neighbor<n>(LoopFace<A>)`) and enforce bounded
loop tokens (`LoopCell`, `LoopFace<A>`), but explicitly defer face-centered
read views, transverse face-relative reads, and edge-centered EMF views until a
concrete MHD consumer arrives.

In dependent type theory and discrete exterior calculus (DEC), cells, faces,
and edges form a typed incidence complex (`3-cochains`, `2-cochains`,
`1-cochains`) where every valid neighbor lookup and discrete boundary operator
(`d₁ : Edge → Face`, `d₂ : Face → Cell`) is indexed by orientation axes with
`d₂ ∘ d₁ = 0`.

## Decision

When the first constrained-transport MHD operator lands, extend
`pyquokka/source/v1` and `pyquokka/physics/mhd.hpp` with **axis- and
incidence-indexed face/edge views** and runtime-owned constrained transport:

1. **Nominal MHD energy and magnetic-field types (`pyquokka/physics/mhd.hpp`).**
   - `mhd::TotalEnergy` is a distinct nominal `Quantity` and `Semantic Type`
     from `hydro::TotalEnergy`, with no dimensionless rescaling operator.
   - `mhd::MagneticFluxDensity` is a face-centered `Quantity` stored under
     `Layout::face_vector()`, `Evolution::constrained`, and
     `AmrPolicy::divergence_preserving`.
   - `mhd::recover_internal_energy(mhd::TotalEnergy, hydro::Momentum,
     hydro::Density, mhd::CellCenteredB)` is the sole authoritative path to
     `hydro::InternalEnergy` in MHD runs; the 3-argument hydro overload cannot
     compile against `mhd::TotalEnergy`.
2. **Axis-indexed face read views (`FaceReadView<Q, A, S>` and
   `DirectionalFaceReadView<Q, S>`).**
   - Each axis `A ∈ {x, y, z}` has a distinct read view type
     `FaceReadView<Q, A, S>` carrying its per-axis `Stencil S`.
   - Cell-relative reads (`at_low(LoopCell)`, `at_high(LoopCell)`, or
     statically checked offsets `at<di, dj, dk>(LoopCell)`) return the face
     values bounding a cell along axis `A` (for example, cell-averaged `B_A`
     from the two bounding `A`-faces).
   - Face-relative reads support both normal and transverse compile-time
     offsets `at_face<dn, dt1, dt2>(LoopFace<A>)` checked against `S` via
     `static_assert`, closing ADR 0005's transverse-offset deferral cleanly.
3. **Orientation-indexed edge tokens (`LoopEdge<A, B>`) and edge EMF views
   (`EdgeEmfView<EmfT, A, B>`).**
   - An edge is identified by the ordered pair of axes `(A, B)` spanning the
     plane orthogonal to the edge (in 2D, the single out-of-plane `z`-edge
     corresponds to `(Axis::x, Axis::y)`), with `static_assert(A != B)` and a
     canonical orientation convention (`A < B` or explicit permutation helper).
   - `LoopEdge<A, B>` has private constructors accessible only to
     `for_each_edge(EdgeEmfView<EmfT, A, B>, fn)`, matching
     [ADR 0007](0007-bounded-loop-combinators.md).
   - Reading the four surrounding faces or cells from a `LoopEdge<A, B>` uses
     statically checked incidence accessors (for example, `face_a<da, db>(edge)`
     and `face_b<da, db>(edge)`) so passing an `x`-face view where a `y`-face
     view is required—or reading outside `S`—is a compile error.
4. **Runtime-owned discrete curl (`d₁`) and single `StageTimeId` binding.**
   - Just as [ADR 0001](0001-separate-transport-fluxes-and-local-sources.md)
     prevents operator Tasks from updating cell state directly, an MHD
     operator Task contributes edge-centered EMFs (a distinct `Resource` kind)
     into private zeroed scratch; the native runtime sums EMF contributions and
     applies the discrete curl `d₁` to update face-centered `B` and perform
     divergence-preserving coarse–fine edge reflux / prolongation.
   - Cell-centered conserved views and face-centered `B` views in one
     invocation are bound to one shared `StageTimeId` and `HierarchyEpoch`.

## Consequences

- Mixing `x`-face and `y`-face magnetic fields, confusing cell-centered and
  face-centered views, passing `mhd::TotalEnergy` to hydro-only recovery, or
  overreading transverse stencils fails at compile time.
- Exact `∇·B = 0` becomes a structural consequence of runtime-owned `d₁` over
  edge-centered EMF contributions combined with `AmrPolicy::divergence_preserving`.
- Direction-sign mistakes inside an EMF formula (e.g., negating one transverse
  flux contribution) remain outside static incidence types and must be caught
  by Hypothesis reflection/rotation/transpose symmetry tests and exact
  `max |∇·B|` invariants.
- Implementing this ADR requires multi-allocation hierarchy storage for
  `Layout::face_vector()` (`AmrHierarchy`), divergence-preserving `FillPatch` /
  `AverageDown` / regrid hooks, and new EMF `Resource` bindings in the
  canonical `Execution Plan` (changing both build identity and restart
  identity).

## Verification plan (when implemented)

- **Concrete consumer:** co-land with a 2D constrained-transport ideal-MHD
  operator (HLLD or HLL + CT EMF) tested on circularly polarized Alfvén waves
  (convergence rate) and Orszag–Tang vortex / magnetic-field-loop advection
  (serial, 2-rank MPI, static & dynamic AMR).
- **Compile-fail tests:** extend `tests/cpp/stencil_offset_cases.cpp` to verify
  rejecting `Edge<Axis::x, Axis::x>`, passing `LoopFace<Axis::x>` to a
  `FaceReadView<..., Axis::y>`, passing `mhd::TotalEnergy` to 3-argument
  `hydro::recover_internal_energy`, forging `LoopEdge`, and out-of-stencil
  transverse reads.
- **Zero-overhead check:** verify `for_each_edge` and `FaceReadView` accessors
  compile with zero wrapper calls under `-O2`.
- **Property tests:** Hypothesis tests for `max |∇·B| == 0` (to roundoff)
  across multi-box, AMR, and regrid steps; reflection, rotation, and transpose
  equivariance; positivity of `recover_internal_energy`; and
  `PYQUOKKA_AUDIT_CONTRACTS=1` agreement.

## Alternatives considered

- **Represent face-centered `B` as three cell-centered fields with manual
  index shifts:** cannot guarantee `∇·B = 0` structurally across coarse–fine
  interfaces and reintroduces the axis/offset confusion seen in Quokka `#1278`.
- **Use runtime `int axis` parameters on `FaceReadView` and `EdgeEmfView`:**
  turns axis confusion into silent runtime bugs and prevents compile-time
  transverse stencil checking.
