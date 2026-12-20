# ADR 0005: Static stencil offsets in typed read views

## Status

Proposed for domain review (implemented for the stock operators).

## Context

[ADR 0003](0003-stronger-physics-contracts.md) gave each Task read a
per-resource, per-axis `Stencil` and lowered it into ghost widths, but left the
kernel side unchecked: `CellReadView::at(i, j, k)` took arbitrary integers. A
kernel that read farther than its Task declared was detected only by NaN
sentinel auditing, and only on the code paths and inputs an audited run
exercised. Stencil, centering, and axis errors are one of the five recurring
bug families in the
[Quokka historical bug classification](../quokka-bug-classification.md).

Read offsets in finite-volume kernels are almost always literal constants, so
the rule "every read lies within the declared Stencil" can be stated in C++
with non-type template parameters and checked by the compiler.

## Decision

1. **The Stencil is a template argument of the read view.**
   `CellReadView<Q, S>` carries its declared `Stencil` in its type.
   `read_field<Q, S>(field)` records `S` in the Task contract and binds a
   `CellReadView<Q, S>`, so the stencil the compiler allocates ghosts for and
   the stencil reads are checked against are one declaration. A view struct
   whose member type disagrees with its binding does not compile.
2. **Read offsets are template arguments.** `at<di, dj, dk>(LoopCell)` reads
   relative to an update cell and `neighbor<n>(LoopFace<A>)` reads relative to
   a face along its normal. Each `static_assert`s that the offset lies within
   `S`. For a declared axis range `[lower, upper]`, a face may read offsets
   `lower` through `upper - 1`, because the flux at face `f` updates both cell
   `f - 1` and cell `f`.
3. **Loop indices are opaque.** `LoopCell` and `LoopFace<A>` are produced only
   by `loop_cell(i, j, k)` and `loop_face<A>(i, j, k)` and support no
   arithmetic. The unchecked `at(int, int, int)` accessor is removed.

The check is entirely at compile time. Views keep the same data members, and
the canonical Execution Plan is unchanged.

## Consequences

- An out-of-stencil read in a stock or external operator is a build error with
  a diagnostic naming the Stencil, instead of a NaN in an audited run.
- The guarantee covers the offset, not the visited index. It assumes
  `loop_cell` and `loop_face` receive the unmodified indices of a loop over the
  Task's update region or its faces. Shifted indices or an oversized loop box
  are not detected at compile time, so NaN sentinel auditing remains necessary.
- `neighbor` covers offsets along the face normal only. Transverse
  face-relative reads, which corner-transport methods need, are deferred until
  an operator requires them.
- An offset chosen at run time must be written as a selection between
  statically checked reads. A loop-invariant choice should be hoisted out of
  the loop: selecting inside the loop prevented vectorization of the upwind
  kernel on the tested compiler.
- The change touches the `pyquokka/source/v1` headers and both stock operator
  sources, so the build identity changes and existing checkpoints are rejected.
  External plugins must be updated to the new accessors.
- Numerical behavior is unchanged. The stock operators read the same cells in
  the same order.
