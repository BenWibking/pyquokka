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
   shifted by `(di, dj, dk)` lies inside `S` on every axis
   (`Stencil::contains_grown_cell_offset`). A grown box extends `G`'s ghost
   width on both sides of each axis, as runtime-bound read regions do, so an
   asymmetric `G` is checked as its symmetric hull. A `GrownCell` does not
   convert to a `LoopCell` and cannot index a flux or rate view.
5. **Add `derive_cells<G, Q...>(view, fn)` and `CellScratch<G, Q...>`.**
   `derive_cells` allocates plugin-private storage on the update box grown by
   `G`, visits each of its cells once, and stores what `fn(GrownCell<G>)`
   returns: an `amrex::GpuTuple<Q...>`, or a bare `Q` when there is one
   quantity. `view` is any typed read view bound to the callback and supplies
   the update box. The kernel returns values and never indexes the storage,
   so no scratch cell is left unset. The returned `CellScratch` owns the
   storage and hands out one `CellReadView<Q, G>` per quantity through
   `view<Q>()`. The quantities must have distinct types, and there is no access
   by position: swapping two positions would compile and silently exchange
   values. Later loops read the scratch under the ADR 0005 checks, and a second
   `derive_cells` may read the first under the rule in decision 4.
   `CellScratch` is move-only, has no public constructor, and its `view`
   is deleted on temporaries.

   ```cpp
   constexpr pyquokka::Stencil reconstruction =
       pyquokka::plugin::isotropic_stencil(2);

   auto const primitives =
       pyquokka::derive_cells<reconstruction, Pressure, SoundSpeed>(
           density, [=] AMREX_GPU_DEVICE(
                        pyquokka::GrownCell<reconstruction> cell) noexcept {
             return closure(density.at(cell), momentum.at(cell),
                            total_energy.at(cell)); // GpuTuple<Pressure, SoundSpeed>
           });
   auto const pressure = primitives.view<Pressure>();
   // pressure.neighbor<-2>(face) ... pressure.neighbor<1>(face) compile;
   // pressure.neighbor<2>(face) does not.
   ```

6. **Make typed view constructors private.** Only `pyquokka::detail::ViewAccess`
   constructs `CellReadView`, `FaceFluxView`, `DirectionalFluxView`, and
   `CellRateView`; the typed-task binder and `CellScratch` go through it. A
   plugin can no longer wrap storage it allocated itself in a typed read, flux,
   or rate view to bypass decisions 1, 4, and 5 or forge bounded loop tokens
   over an arbitrary box.
7. **Move the stock Euler operator's primitive conversion into one
   `derive_cells` pass.** `hydro_euler` now converts each cell once per stage
   and keeps velocity, pressure and sound speed in plugin-private scratch for
   the per-axis reconstruction pass (decision 9). This is the concrete consumer
   `AGENTS.md` requires. The planned general-EOS material operator, whose
   mixed-cell closure is an iterative solve, is the consumer that makes the
   single pass necessary.

8. **Add axis-relative cell reads.** `CellReadView<Q, S>::along<A, n>(cell)`
   reads the cell `n` steps along axis `A` from a `LoopCell` or `GrownCell<G>`.
   It forwards to `at`, so decision 4 and ADR 0005 check it unchanged.
   `axis_stencil(A, r)` declares the matching reach. `neighbor` already served
   faces; without a cell counterpart, a per-cell reconstruction inside
   `for_each_axis` had to spell out `at<di, dj, dk>` with per-axis constants.
   The consumer is the stock Euler operator (decision 9).
9. **Reconstruct once per cell in the stock Euler operator.** `hydro_euler`
   used to run PLM in the face loop, so each cell was reconstructed twice per
   axis. It now fills scratch with both edge states of each cell in one
   `derive_cells` pass per axis, and the face loop only evaluates HLLC. This is
   Quokka's loop structure, and the one a costlier method such as PPM needs.
   The pass stores 14 values per cell. The arithmetic is unchanged.

All combinators and `derive_cells` wrap `amrex::ParallelFor` /
`amrex::ReduceOps` directly and inline away under `-O2` (verified by
`zero-overhead-codegen`). For `derive_cells` the check compares the loops and
the number of calls, not total instructions: the total is dominated by
allocation setup that runs once per box and varies between compilers.

## Consequences

- A kernel cannot forge a `LoopCell` or `LoopFace<A>` from arbitrary integers,
  cannot iterate over a ghosted read region while indexing with `at`/`neighbor`,
  and cannot write fluxes or rates using raw integer coordinates.
- Combined with [ADR 0005](0005-static-stencil-offsets.md), both the visited
  update box / face box and every relative stencil read offset are now enforced
  at compile time, assuming all views passed to one callback share the same
  underlying update box (enforced by both `invoke_operator` and the typed-task
  binder).
- The same holds for a loop that fills plugin-private scratch and for every
  later read of that scratch. An
  interface-normal estimate that reads `at<1>` while filling scratch of
  extent 2 compiles only against an input declared with a 3-cell `Stencil`.
  Not covered: a kernel that captures a raw `amrex::Array4`; an offset chosen
  at run time, which is still written as a choice between static reads; and
  reads transverse to a face, since `neighbor` reaches along the face normal
  only and transverse reads belong in the cell-centered pass. Scratch is
  allocated once per box per invocation and is not shared with the Task's
  `.timestep()` callback. No scratch Field or Resource is added.
- Contract sentinel auditing does not poison scratch, which the runtime never
  sees. `derive_cells` writes every scratch cell, and the values it stores are
  checked for finiteness only where they reach a declared output.
- Decisions 7 and 9 do not change the Euler operator's arithmetic, only how
  often the primitive conversion and the reconstruction run. Results were
  bit-for-bit identical to the previous build on the tested configuration
  (Clang, arm64). A compiler that
  contracts floating-point expressions across statements could fuse
  operations differently now that the conversion, the reconstruction and the
  flux are in separate loops.
- Decision 9 trades memory traffic for arithmetic. On that configuration,
  whole runs were about 10% faster in 2D (256 x 256 cells) and about 8%
  slower in 1D (65536 cells). GPU performance has not been measured.
- Debug / opt-in contract sentinel auditing (`PYQUOKKA_AUDIT_CONTRACTS=1`)
  remains in place as independent defense in depth (for example, catching
  unwritten output cells or non-finite values).
- The change touches public headers under `include/pyquokka/` and both stock
  operator sources, so the build identity changes and existing checkpoints are
  rejected. The canonical Execution Plan is unchanged. External plugins must
  migrate from `loop_cell` / `loop_face` to `for_each_cell` / `for_each_face` /
  `reduce_cells`, and can no longer construct typed views directly.
