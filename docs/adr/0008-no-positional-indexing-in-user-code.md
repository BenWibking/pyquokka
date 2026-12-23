# ADR 0008: No positional indexing in user-authored code

## Status

Accepted as a project rule. Existing code does not fully comply, and the
interface does not yet enforce it everywhere; see Consequences.

## Context

A position carries no meaning that the compiler or a reader can check.
Exchanging two positions compiles and silently exchanges values. For example,
`CellScratch::view<0>()` and `view<1>()` could swap the two edge states of a
reconstruction, which is why [ADR 0007](0007-bounded-loop-combinators.md)
replaced them with lookup by quantity type.

## Decision

1. **User-authored code does not index by position.** This covers plugins,
   simulation scripts, and every example in the documentation. Name a quantity
   by its type, a per-axis value by its axis, and a cell or face by its loop
   token. Integer literals, integer variables, and an axis cast to an integer
   are all positions.
2. **Relative stencil offsets are allowed as non-type template parameters,**
   as in `at<di, dj, dk>(cell)`, `along<A, n>(cell)`, and `neighbor<n>(face)`. The compiler checks these against the declared Stencil,
   so an out-of-bounds read does not compile.
3. **The literals `[0]`, `[1]`, and `[2]` are allowed on a 3-vector,** where they
   conventionally mean the x, y, and z components. In Python this is
   `block.array[..., 0]` on a vector Field. The exception does not cover integer
   variables, or arrays with one entry per simulated dimension such as `dx`:
   those have `AMREX_SPACEDIM` entries, so `[1]` is out of bounds in 1D.
4. **New interfaces must not require positional indexing.** If user code cannot
   be written without it, that is a gap in the interface: fix the interface
   instead of adding an exception. Framework internals may index by position.
5. **Per-axis values are read by axis.** `PerAxis<T, N>` holds one value per axis
   and offers only `along<A>()`, which does not compile for an axis without a
   value. `RealVectorParameter` lookups and the `dx`, `periodic`, `lower_bound`,
   and `upper_bound` members of `TaskContext` return it.
   `component_along<A>(vector)` selects a component of a 3-vector, and the Euler
   flux functions take the face normal as a template argument. The consumers are
   both stock operators and the plugin guide's example.

## Consequences

The following need new interfaces before the rule can hold:

- **Diagnostics.** `diagnostic_conserved_mass.cpp` uses raw `(box, i, j, k,
  component)` indices, because diagnostics have no typed views or bounded
  reduction. It also visits levels by index.
- **Loop tokens.** `i()`, `j()`, and `k()` expose raw indices on cell and face
  tokens.
- **Python.** Simulation scripts select an axis by number, as in
  `block.cell_centers(0)`.

Until those interfaces exist, do not add new uses where a named alternative is
available.
