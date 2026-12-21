# ADR 0007: Bounded loop combinators for opaque cell and face tokens

## Status

Proposed for domain review (implemented for the stock operators).

## Context

[ADR 0005](0005-static-stencil-offsets.md) made each `CellReadView<Q, S>` carry
its declared `Stencil` in its type and checked every relative read offset at
compile time, but left a trust gap at the loop boundary:

- `pyquokka::loop_cell(i, j, k)` and `pyquokka::loop_face<A>(i, j, k)` were
  public constructors taking arbitrary integers. A kernel could defeat the
  stencil check by passing shifted indices (`loop_cell(i + 5, j, k)`) or
  looping over the ghosted `view.region()` instead of `view.valid_box()`.
- `FaceFluxView::store(int, int, int, flux)` and
  `CellRateView::store(int, int, int, rate)` still accepted raw integer
  coordinates, bypassing `LoopFace<A>` and `LoopCell`.

In dependent type theory, this is the difference between a checked relative
offset and a **bounded index token** (`Fin N`) whose inhabitants can only be
produced by iterating over the valid domain.

## Decision

1. **Remove public `loop_cell` / `loop_face` constructors and raw integer
   `store` overloads.** `LoopCell` and `LoopFace<A>` can now be constructed
   only through `pyquokka::detail::LoopIndexAccess`. `FaceFluxView::store`
   accepts only `LoopFace<A>`, and `CellRateView::store` accepts only
   `LoopCell`.
2. **Introduce bounded loop combinators in `pyquokka/resolved_view.hpp`.**
   - `for_each_cell(CellReadView<Q, S> const &, fn)` iterates strictly over
     `view.valid_box()` and passes a `LoopCell`.
   - `for_each_cell(CellRateView<R> const &, fn)` iterates strictly over
     `view.region()` (bound to the Task's valid update box) and passes a
     `LoopCell`.
   - `for_each_face(FaceFluxView<F, A> const &, fn)` iterates strictly over
     `view.region()` (bound to the Task's axis-`A` surrounding faces) and
     passes a `LoopFace<A>`.
   - `reduce_cells<ReduceOp>(CellReadView<Q, S> const &, fn)` runs an
     `amrex::ReduceOps<ReduceOp>` reduction strictly over `view.valid_box()`
     and passes a `LoopCell`.
3. **Migrate both stock operators (`hydro_euler`, `advection_upwind`)** to use
   `for_each_face` and `reduce_cells<amrex::ReduceOpMax>`.

All combinators wrap `amrex::ParallelFor` / `amrex::ReduceOps` directly and
inline away under `-O2` (verified by `zero-overhead-codegen`).

## Consequences

- A kernel cannot forge a `LoopCell` or `LoopFace<A>` from arbitrary integers,
  cannot iterate over a ghosted read region while indexing with `at`/`neighbor`,
  and cannot write fluxes or rates using raw integer coordinates.
- Combined with [ADR 0005](0005-static-stencil-offsets.md), both the visited
  update box / face box and every relative stencil read offset are now enforced
  at compile time, assuming all views passed to one callback share the same
  underlying update box (which `invoke_operator` guarantees).
- Debug / opt-in contract sentinel auditing (`PYQUOKKA_AUDIT_CONTRACTS=1`)
  remains in place as independent defense in depth (for example, catching
  unwritten output cells or non-finite values).
- The change touches `include/pyquokka/resolved_view.hpp` and both stock
  operator sources, so the build identity changes and existing checkpoints are
  rejected. The canonical Execution Plan is unchanged, and numerical behavior
  is unchanged. External plugins must migrate from `loop_cell` / `loop_face`
  to `for_each_cell` / `for_each_face` / `reduce_cells`.
