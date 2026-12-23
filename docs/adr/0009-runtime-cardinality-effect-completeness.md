# ADR 0009: Runtime-cardinality effect completeness with indexed family combinators

## Status

Draft for review. Per [ADR 0003](0003-stronger-physics-contracts.md) and
`AGENTS.md`, the implementation lands with its first physics consumer: the
multi-material hydro operator on branch `feat/material-families`, where the case
file chooses the number of materials `N`. The names below are the ones it uses.
Passive scalars and multi-group radiation come later.

## Context

For fixed-arity conserved tuples, ADR 0003 enforces effect completeness at
compile time: `FluxOf<T>`, `RateOf<T>` and `hydro::EulerFaceFlux` have no
default constructor, so a kernel that builds a flux cannot leave out a
component.

That does not work for a **family** whose member count is chosen in the Python
case file. If a kernel receives a mutable view of `N` slots and loops over
`0 .. N` itself, an off-by-one bound or an early `continue` still compiles.
In Quokka's history, incomplete updates across passive scalars and radiation
groups are a recurring regression family
([Quokka historical bug classification](../quokka-bug-classification.md)).
`PYQUOKKA_AUDIT_CONTRACTS=1` catches unwritten output slots, but only when
auditing is on.

Two things stand in the way today:

- **Component counts are fixed at compile time.** `Field::shape` takes literal
  extents in the plugin definition, and `read_field<Q, S>`, `flux_field<Q>` and
  `source_field<Q>` require the Field to have exactly `Q::components`.
- **Materials are coupled.** Passive scalars can be updated one at a time.
  Materials cannot. The mixture pressure and temperature solve

  ```text
  sum_k rho_k v_k(P, T) = 1          (volumes fill the cell)
  sum_k rho_k e_k(P, T) = rho e      (energies add up)
  ```

  where `rho_k` is the partial density of material `k`, and `v_k` and `e_k` are
  its specific volume and energy. Every material enters every evaluation. Each
  also has its own equation-of-state parameters, whose count must equal `N`. A
  sum that skips a material is as wrong as a flux that does.

After plan compilation nothing assumes a fixed count: storage planning and
resource binding already carry a Field's component count as a run-time integer.

## Decision

1. **A family is one Field whose extent is resolved during plan compilation.**
   The component declares the family and its per-member parameters:

   ```cpp
   struct Materials { static constexpr char const *name = "materials"; };
   FamilyRealParameter<Materials> gamma{"gamma", 5.0 / 3.0};
   FamilyRealParameter<Materials> cv{"specific_heat", 1.0};
   Field partial_density("org.pyquokka.hydro.partial_density.cell_average@1");
   partial_density.members<Materials>();
   ```

   - The case file supplies each per-member parameter as a list. The common
     length of those lists is the member count. There is no separate count that
     could disagree with them.
   - Lists of different lengths, or empty lists, are a contract error raised
     before the run starts.
   - Per-member parameters cannot be steered, because that could change the
     count.
   - The resolved extent is recorded in the canonical Execution Plan.
2. **Opaque member tokens.** `FamilyIndex<Tag>` has no public constructor and no
   integer arithmetic, like `LoopCell` and `LoopFace<A>` in
   [ADR 0007](0007-bounded-loop-combinators.md). Family views and per-member
   parameters accept only a `FamilyIndex` with their own tag, never an `int`.
3. **Total fill for outputs.** Family flux and rate views have no public
   `store`. `fill_family_flux(view, face, fn)` owns the loop over members, and
   `fn` must return `FluxOf<Q>` for each one. A matching `fill_family_rate` for
   `RateOf<Q>` lands with the first family source; hydro needs only fluxes.
4. **Total fold for coupled reads.** `fold_family<T>(family, fn)` starts from
   `T{}`, calls `fn(FamilyIndex<Tag>)` once for every member in ascending order,
   and combines the results with `T`'s `+=`. `T` may be a struct, so one pass can
   gather all the sums a Newton step needs.
   - This is the only way to combine members inside a kernel. `+=` need not be
     addition: the mixture solve also takes the smallest stiffening pressure and
     the largest gamma among the materials present, in the same pass as its
     sums. That is why this is a fold and not a sum.
   - `T{}` must be the identity of `T`'s `+=`: zero for a sum, `+infinity` for a
     minimum, `-infinity` for a maximum. `T`'s author must ensure this through
     its default member values; the library cannot check it. A minimum that
     starts from zero returns zero for the stiffening pressures 6 and 11.
   - Because the order is fixed, results do not depend on box layout or rank
     count. Reordering members in the case file changes sums at roundoff.
5. **No per-cell array of length `N`.** The library offers neither
   `N`-sized local storage nor `N`-sized scratch, so there is no compiled-in
   maximum. The mixture solve does not need one: its unknowns are `P` and `T`,
   and the material terms are recomputed inside `fold_family`.
6. **One extent per tag in a Task.** All read views, output views and per-member
   parameters that a Task binds with the same tag must have the same resolved
   extent.
   - Within one component instance, plan compilation rejects per-member lists of
     different lengths and sizes the instance's own family Fields from them.
   - A Task may read a family Field that another component owns. Typed Tasks
     record the families they bind, and plan validation rejects a Task whose
     family Fields and per-member lists differ in extent, or that uses a Field as
     a family its owner does not declare. Without this check, a two-entry list
     folded over a three-member Field would be read past its end.
   - A component without per-member lists takes the extent from the Field.
   - Untyped view lookups are private to `detail::InvocationAccess`
     ([ADR 0003](0003-stronger-physics-contracts.md)), so plugins cannot take
     family views from an untyped Task; only internal `detail::InvocationAccess`
     callers bypass this check.
7. **Auditing covers every member.** `PYQUOKKA_AUDIT_CONTRACTS=1` poisons each
   member's output slot and checks that it is finite afterwards.

A face kernel for the first consumer then reads, in outline:

```cpp
auto const eos = mixture.from_thermal_energy(partial_at_face, thermal);
auto const density = pyquokka::fold_family<Sum>(
    materials, [&](pyquokka::FamilyIndex<Materials> k) {
      return Sum{partial_at_face(k)};
    });
// ...
pyquokka::fill_family_flux(
    partial_flux, face, [&](pyquokka::FamilyIndex<Materials> k) {
      return pyquokka::FluxOf<PartialDensity>::from_raw(mass_flux(k));
    });
```

## Consequences

- Within a fill or a fold, a kernel cannot skip a member, or use a raw integer
  or another family's index. It cannot run past the end of a view or parameter
  list either, because plan validation enforces decision 6.
- **Not covered at compile time:** a kernel that never calls the fill at all
  still compiles, and leaves zero flux. The contract audit catches that. A
  member kernel that returns a wrong value, such as zero, is a physics error
  that only tests catch. So is a fold whose `T{}` is not the identity of its
  `+=`: it visits every member and passes the audit, but the result is wrong.
- Changing `N` needs no recompilation, but it changes the Execution Plan. A
  checkpoint cannot be restarted with a different number or order of members.
- Loops over members have a run-time bound, so they may vectorize less well
  than fixed-arity code. The cost for small `N` must be measured.
- Kernels that need a dense solve across members, such as implicit radiation
  coupling between groups, are not served by decisions 4 and 5. Design that
  with its consumer.
- The change touches public headers under `include/pyquokka/` (adding
  `include/pyquokka/family.hpp` and updating `pyquokka/source/v1/`, changing
  the build identity) and records resolved extents in the Execution Plan's
  existing `components` and `shape` fields (affecting restart identity for
  family Fields). Fixed-shape Fields serialize as they do now, so existing
  plans do not change.

## Verification plan

- **Consumer:** multi-material hydro in 1D and 2D with `N = 1, 2, 3, 5`, from one
  compiled build, with AMR subcycling and reflux, on one and two MPI ranks.
- **Reduction to one material:** the `N = 1` equation of state matches the
  single-material stiffened gas to roundoff, and `N = 1` runs converge at second
  order to the same kind of exact solution. The two operators do not agree to
  roundoff. The single-material one limits energy per mass; the mixture limits
  thermal energy per volume, like the partial densities, because that keeps a
  two-material contact uniform to roundoff.
- **Property tests:** each material's mass is conserved across AMR interfaces;
  partial densities stay non-negative at reconstructed faces; splitting a
  material into identical parts, and reordering materials, leave the flow
  unchanged to roundoff; transpose symmetry; bit-identical results for different
  box layouts and with auditing on.
- **Compile-fail tests:** raw `int` indexing, a `FamilyIndex` from another
  family, constructing a `FamilyIndex`, direct `store` on a family view, and a
  fill kernel with the wrong return type.
- **Contract errors:** per-member lists that are empty or differ in length;
  restart with a different `N`; a Task that reads another component's family
  Field with a different extent from its own per-member lists, or reads two
  family Fields of different extents.
- **Fold identity:** a fold that takes a minimum over members with positive
  values returns the smallest value, not zero.
- **Audit test:** a Task that never fills its family flux aborts under auditing.
- **Overhead:** extend `tests/cpp/zero_overhead_kernel.cpp` to compare
  `fill_family_flux` and `fold_family` with hand-written loops, per innermost
  loop.

## Open questions for review

1. **One Field or `N` Fields?** The earlier draft expanded a family into a list
   of member Fields. This one uses a single Field with `N` components, because
   storage is then contiguous by construction and binding needs no name lookup
   per member. The cost is that a member has no Semantic Type of its own, so
   something that takes a scalar Field, such as the conserved-mass diagnostic,
   needs a way to select one component.
2. **Mixed kinds of EOS.** Decision 1 covers real-valued parameters, which is
   enough for stiffened gases. Choosing a different EOS kind or data file for
   each material needs a per-member name parameter. That should land with
   tabulated materials.
3. **Families without parameters.** Passive scalars may have no per-member list
   to take a count from. An integer parameter could supply it; decide with that
   consumer.

## Alternatives considered

- **Rely only on `PYQUOKKA_AUDIT_CONTRACTS=1`:** it sees only the paths an
  audited run exercises, and it cannot detect a sum that skips a member.
- **Make `N` a C++ template parameter:** changing the number of materials would
  mean recompiling, against PyQuokka's run-time case selection.
- **Fix a compiled-in maximum `N`:** simple, and it allows per-cell arrays, but it
  adds an arbitrary limit that the first consumer does not need.
- **Give kernels a plain component count and `operator()(cell, n)`:** the smallest
  change, but it gives up the index and completeness checks this ADR is for.
