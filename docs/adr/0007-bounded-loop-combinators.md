# ADR 0007: Bounded loop combinators for opaque cell and face tokens

## Status

Proposed for domain review. Decisions 1–3 are implemented for the stock
operators. Decisions 4–6 (typed plugin-private scratch) are proposed and not
yet implemented.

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

Closing that gap exposes a second one. An operator whose pointwise closure is
expensive must evaluate it once per cell and reuse the result at every face
that reads the cell. The stock Euler operator does not, and converts each cell
to primitives about `4 * AMREX_SPACEDIM` times per stage (see `RISKS.md`,
risk 1). The derived values have a single consumer, so by the seam test they
are plugin-private scratch, not a Resource. Filling that scratch requires a
loop over the update box grown by the reach the face loop will later read, and
a loop restricted to the update box cannot express it. In such a loop a read
at offset `d` is in bounds only if the grown extent shifted by `d` stays
inside the input's declared `Stencil`; checking `d` alone, as ADR 0005 does,
is not enough.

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

4. **Add a loop token that carries its extent.** `GrownCell<G>` identifies a
   cell of the update box grown by `Stencil` `G`, and like `LoopCell` can be
   constructed only through `pyquokka::detail::LoopIndexAccess`.
   `CellReadView<Q, S>::at<di, dj, dk>(GrownCell<G>)` compiles only if `G`
   shifted by `(di, dj, dk)` lies inside `S` on every axis. `LoopCell` is the
   case `G = Stencil{}`.
5. **Add `derive_cells<G, Q...>(view, fn)` and `CellScratch<G, Q...>`.**
   `derive_cells` allocates plugin-private storage on `view.valid_box()` grown
   by `G`, visits each of its cells once, and stores the `std::tuple<Q...>`
   that `fn(GrownCell<G>)` returns. The kernel returns values and never
   indexes the storage, so no scratch cell is left unset. The returned
   `CellScratch` owns the storage for the rest of the callback and hands out
   one `CellReadView<Q, G>` per quantity, so later loops read the scratch
   under the ADR 0005 checks, and a second `derive_cells` may read the first
   under the rule in decision 4. Views cannot be taken from a temporary
   `CellScratch`.

   ```cpp
   constexpr pyquokka::Stencil reconstruction =
       pyquokka::plugin::isotropic_stencil(2);

   auto const primitives =
       pyquokka::derive_cells<reconstruction, Pressure, SoundSpeed>(
           density, [=] AMREX_GPU_DEVICE(
                        pyquokka::GrownCell<reconstruction> cell) noexcept {
             return closure(density.at(cell), momentum.at(cell),
                            total_energy.at(cell));
           });
   auto const pressure = primitives.view<0>();
   // pressure.neighbor<-2>(face) ... pressure.neighbor<1>(face) compile;
   // pressure.neighbor<2>(face) does not.
   ```

6. **Restrict `CellReadView(RealCellReadView const &)`** to the typed-task
   binder and `CellScratch`. While it is public, a plugin can wrap storage it
   allocated itself in a typed view and bypass decisions 4 and 5.

The combinators in decision 2 wrap `amrex::ParallelFor` / `amrex::ReduceOps`
directly and inline away under `-O2` (verified by `zero-overhead-codegen`).
`derive_cells` must meet the same test before decisions 4–6 are accepted.

Per [`AGENTS.md`](../../AGENTS.md), decisions 4–6 land with a concrete
consumer: the stock Euler operator's primitive conversion, moved into one
`derive_cells` pass. That is a mechanical change and must reproduce the
current results bit for bit. The planned general-EOS material operator, whose
mixed-cell closure is an iterative solve, is the consumer that makes the
single pass necessary.

## Consequences

- A kernel cannot forge a `LoopCell` or `LoopFace<A>` from arbitrary integers,
  cannot iterate over a ghosted read region while indexing with `at`/`neighbor`,
  and cannot write fluxes or rates using raw integer coordinates.
- Combined with [ADR 0005](0005-static-stencil-offsets.md), both the visited
  update box / face box and every relative stencil read offset are now enforced
  at compile time, assuming all views passed to one callback share the same
  underlying update box (which `invoke_operator` guarantees).
- Once decisions 4–6 are implemented, the same holds for a loop that fills
  plugin-private scratch and for every later read of that scratch. An
  interface-normal estimate that reads `at<1>` while filling scratch of
  extent 2 compiles only against an input declared with a 3-cell `Stencil`.
  Not covered: a kernel that captures a raw `amrex::Array4`; an offset chosen
  at run time, which is still written as a choice between static reads; and
  reads transverse to a face, since `neighbor` reaches along the face normal
  only and transverse reads belong in the cell-centered pass. Scratch is
  allocated once per box per invocation and is not shared with the Task's
  `.timestep()` callback. No scratch Field or Resource is added, so the
  canonical Execution Plan is unchanged.
- Debug / opt-in contract sentinel auditing (`PYQUOKKA_AUDIT_CONTRACTS=1`)
  remains in place as independent defense in depth (for example, catching
  unwritten output cells or non-finite values).
- The change touches `include/pyquokka/resolved_view.hpp` and both stock
  operator sources, so the build identity changes and existing checkpoints are
  rejected. The canonical Execution Plan is unchanged, and numerical behavior
  is unchanged. External plugins must migrate from `loop_cell` / `loop_face`
  to `for_each_cell` / `for_each_face` / `reduce_cells`.
