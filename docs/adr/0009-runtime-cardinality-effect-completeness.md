# ADR 0009: Runtime-cardinality effect completeness with indexed family combinators

## Status

Accepted (implementation lands with multi-material hydro). Per
[ADR 0003](0003-stronger-physics-contracts.md) and `AGENTS.md`, the
implementation lands with its first physics consumer: the multi-material hydro
operator (PR #49), where the case file chooses the materials and their count
`N`. All decisions below land with that consumer before PR #49 merges; update
this status once implemented. Passive scalars and multi-group radiation come
later.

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

Three things stand in the way today:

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

- **Python callbacks should not index members by position or change rank at
  `N = 1`.** Under [ADR 0008](0008-no-positional-indexing-in-user-code.md),
  simulation scripts should name members rather than index `block.array[..., k]`
  by integer, and a 1-member family should not collapse to a scalar array shape
  that forces special cases between `N = 1` and `N > 1`.

After plan compilation nothing assumes a fixed count: storage planning and
resource binding already carry a Field's component count as a run-time integer.

## Decision

1. **A family is one Field whose extent and member names are resolved during
   plan compilation.** The component declares the family and its per-member
   parameters:

   ```cpp
   struct Materials { static constexpr char const *name = "materials"; };
   FamilyRealParameter<Materials> gamma{"gamma", 5.0 / 3.0};
   FamilyRealParameter<Materials> cv{"specific_heat", 1.0};
   Field partial_density("org.pyquokka.hydro.partial_density.cell_average@1");
   partial_density.members<Materials>();
   ```

   In the Python case file, each per-member parameter is a non-empty ordered
   mapping from member name to value:

   ```python
   hydro = simulation.add(
       "org.pyquokka.hydro.material_mixture:stiffened_gas_llf",
       gamma={"gas": 1.4, "rock": 4.4},
       specific_heat={"gas": 2.0, "rock": 0.7},
   )
   ```

   - Every family tag `Tag` must provide a non-null, non-empty `Tag::name`
     checked at compile time (`Field::members<Tag>()`,
     `FamilyRealParameter<Tag>`, `read_family`, `flux_family`, and family
     views/tokens reject null or empty `Tag::name` via `static_assert`), so a
     malformed tag cannot collide with the empty-string sentinel for non-family
     Fields or parameters.
   - The ordered keys of those mappings define both the member names and the
     member count `N`. There is no separate count or separate names list that
     could disagree with the parameters.
   - Non-mapping values (such as scalars or lists — including lists shaped like
     the internal Python-to-C++ wire encoding), empty mappings, invalid
     (non-string or empty) member names, duplicate member names, invalid values
     (`bool`, non-numeric, or non-finite reals), or supplied per-member
     mappings of one family whose ordered key sequences differ (in length,
     names, or order — including partial subsets of keys) are contract errors
     raised before the run starts.
   - **Defaults and omission (per component instance and family tag):** within
     each component instance and family tag independently, when the component
     owns a family Field of that tag or declares any
     `FamilyRealParameter<Tag>`, at least one per-member parameter of that tag
     must be supplied as a mapping to establish the ordered member names and
     `N` (omitting every per-member parameter of a family is a contract error
     rather than inventing a synthetic member name). Any other omitted
     `FamilyRealParameter<Tag>` of that same component instance and tag
     broadcasts its declared scalar default across the resolved ordered member
     names, and is materialized as that ordered per-member sequence in
     canonical `RuntimeParameterBinding`, `ResolvedPlan::components`, and
     `SemanticGraph::components` serialization so `ParameterStore` sees `N`
     entries and omitting a sibling parameter with default `d` produces the
     same `SemanticGraph`, `ResolvedPlan`, `ExecutionPlan`, and `plan_hash` as
     supplying `{name: d, ...}` explicitly. Finite numeric entries (including
     integer literals such as `1`, while still rejecting `bool`) are normalized
     to `double` during plan compilation so `{name: 1}` and `{name: 1.0}`
     produce the same canonical serialization and `plan_hash` as an omitted
     `1.0` default.
   - **Order-preserving Python-to-C++ transport and plan serialization.**
     Because `Value::Object` is a key-sorted `std::map` and canonical JSON
     sorts object keys, `GraphCompiler` validates on the Python side that every
     supplied per-member parameter value is a `Mapping` (so a raw list matching
     the wire format cannot slip past C++ validation) and that every key is a
     non-empty `str` (without coercing keys via `str(...)`), then passes
     entries to C++ in an order-preserving sequence (rather than a
     `Value::Object`) so insertion order survives into compiler validation and
     canonical `RuntimeParameterBinding` serialization. C++ compiler validation
     independently rejects non-string, empty, or duplicate member names in that
     sequence so direct native C++ callers of `compile(...)` observe the same
     contract and `block.member(name)` keys remain unique. During
     `GraphCompiler.compile()`, `CompiledSimulation.components[...].parameters`
     is populated for every family parameter (both supplied and omitted
     siblings) from the compiled `ExecutionPlan.parameters`, decoded to an
     insertion-ordered `dict[str, float]`, so omitted defaults and integer
     literals already have normalized mapping form immediately after
     `compile()`. On the return path after `run()` or `restore()`,
     `PythonRunSession::sync_parameters()` must not overwrite
     `CompiledSimulation.components[...].parameters[name]` with the raw wire
     sequence (it either decodes identically to an insertion-ordered
     `dict[str, float]` or skips immutable family parameters, which are already
     materialized).
   - Per-member parameters cannot be steered, because that could change the
     member set or count. `FamilyRealParameter` deletes `mutable_at` at compile
     time, and compiler contract validation rejects any family parameter with a
     non-null `mutable_at` (even if set through a base `Parameter` reference).
   - **Member count is tracked separately from `Q::components`.** A family
     Field has a fixed per-member component count `member_components` (matching
     `Q::components`, defaulting to `1` for scalar members) and a resolved
     `member_count = N`; total stored components are `N * member_components`,
     laid out member-major in the packed AMReX `MultiFab` (component
     `member * member_components + c`, matching the
     `(*spatial, N, member_components)` view in decision 7).
     `Field::members<Tag>()` preserves any declared per-member `shape` instead
     of overwriting it with `{1}`. The compiler (`FieldSchema`),
     `ResolvedPlan::fields`, and `ExecutionPlan::storage` (`StorageBinding`,
     which both determines `plan_hash` / restart identity and drives
     `PythonAmrCore` block views) record `member_count`, `member_components`,
     and ordered `member_names` separately from total `components`;
     `FieldSchema` also records the owner's family tag name (`Tag::name`) so
     plan validation can enforce decision 6. Likewise, `ParameterPolicy`,
     family `RuntimeParameterBinding` entries (omitted on non-family parameters
     so existing plans serialize unchanged), and `RuntimeParameterValue` carry
     each `FamilyRealParameter<Tag>`'s declared `Tag::name` for both plan
     validation and runtime lookup checks.
     Multi-material hydro needs only scalar members (`Q::components == 1`), so
     vector-per-member C++ family views (such as 3-vector fluxes per group in
     multi-group radiation) land with their first consumer without changing the
     compiler's family model or plan schema.
2. **Opaque member tokens and ADR 0007 view parity.** `FamilyIndex<Tag>` and
   the family handle `Family<Tag>` (obtained via `.members()` on a family view
   or `FamilyValues<Tag>`) have no public constructors and no integer
   arithmetic, like `LoopCell` and `LoopFace<A>` in
   [ADR 0007](0007-bounded-loop-combinators.md) and in line with
   [ADR 0008](0008-no-positional-indexing-in-user-code.md). Like ADR 0007
   decision 6, family views (`FamilyReadView`, `FamilyFaceFluxView`,
   `FamilyDirectionalFluxView`) and looked-up per-member parameter views
   (`FamilyValues<Tag>`) also have private constructors accessible only through
   `detail::FamilyAccess` (used by `TypedTaskBuilder`, `FamilyCellScratch`, and
   `ParameterLookup`, keeping the header dependency from `family.hpp` to
   `resolved_view.hpp` one-way), so a plugin cannot wrap arbitrary storage or
   forge a `Family<Tag>` with a mismatched `N` to bypass decision 6. Because
   `FamilyRealParameter<Tag>` has a public constructor,
   `ParameterLookup::get(FamilyRealParameter<Tag>)` also verifies that the
   resolved `RuntimeParameterValue`'s recorded family tag matches `Tag::name`
   (aborting on mismatch), preventing a kernel from looking up another family's
   parameter under the wrong tag to forge a mismatched `Family<Tag>` or read
   past a view's end. Family
   views and `FamilyValues<Tag>` accept only a `FamilyIndex` with their own
   tag, never an `int`. `TypedTaskBuilder` binds family Fields with
   `read_family<Q, Tag, S>(field)` and `flux_family<Q, Tag>(field)` (paralleling
   `read_field<Q, S>` and `flux_field<Q>`). `FamilyReadView` mirrors
   `CellReadView`'s statically checked stencil accessors (`at`, `along<A, n>`,
   `neighbor`) with a `FamilyIndex<Tag>` argument, and both `FamilyReadView`
   and `FamilyDirectionalFluxView` / `FamilyFaceFluxView` participate in
   `TypedTaskBuilder`'s matching valid-box check so a `LoopFace<A>` from
   `for_each_face` is guaranteed in-bounds for `fill_family_flux`. The ADR 0007
   bounded loop combinators also accept family views as their box anchor:
   `for_each_cell`, `reduce_cells`, and `derive_cells<G, Q...>` accept
   `FamilyReadView` (producing fixed-arity `CellScratch<G, Q...>`; see decision
   5 for per-member scratch via `derive_family_cells`), and `for_each_face`
   accepts `FamilyFaceFluxView`, so a Task with only family Fields does not
   need a non-family view to drive loops.
3. **Total fill for outputs.** Family flux and rate views have no public
   `store`. `fill_family_flux(view, face, fn)` owns the loop over members, and
   `fn` must return `FluxOf<Q>` for each one. A matching `fill_family_rate` for
   `RateOf<Q>` lands with the first family source; hydro needs only fluxes.
4. **Total fold for coupled reads.** `fold_family<T>(family, fn)` takes a
   `Family<Tag>` handle, starts from `T{}`, calls `fn(FamilyIndex<Tag>)` once
   for every member in ascending order, and combines the results with `T`'s
   `+=`. `T` may be a struct, so one pass can gather all the sums a Newton step
   needs.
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
5. **No per-cell stack array of length `N`; dynamic family scratch via
   `derive_family_cells`.** The library offers no per-cell local array of length
   `N`, so there is no compiled-in maximum. For per-member derived values that
   should be computed once per cell rather than recomputed at every face (such
   as PLM/PPM edge states of `partial_density`, mirroring
   [ADR 0007](0007-bounded-loop-combinators.md) decision 9, or expensive
   per-member EOS terms), `derive_family_cells<G, Q...>(anchor, fn)` allocates
   plugin-private `FamilyCellScratch<G, Tag, Q...>` backed by an
   `amrex::FArrayBox` sized dynamically at run time to `N` members per distinct
   quantity `Q` (quantity-major, member-major within each quantity) on
   `anchor`'s update box grown by `G`. `anchor` is a
   `FamilyReadView<AnchorT, Tag, S>` supplying both the update box and the
   family's runtime `N`. `derive_family_cells` owns both loops (cells and
   members), calling `fn(GrownCell<G>, FamilyIndex<Tag>)` once for every cell
   and member and storing the returned `amrex::GpuTuple<Q...>` (or bare `Q` for
   a single quantity) directly into the `FArrayBox`, so no cell or member is
   left unset and no per-cell array of length `N` is needed. Like `CellScratch`
   (ADR 0007 decision 5), `FamilyCellScratch` is move-only, has no public
   constructor, forbids duplicate quantity types and positional lookup, deletes
   `view<Q>()` on temporaries, and hands out `FamilyReadView<Q, Tag, G>` via
   `view<Q>()` checked under ADR 0005 and ADR 0007 stencil rules. Coupled
   mixture unknowns (`P`, `T`, sound speed, velocity) still use fixed-arity
   `derive_cells`, and a subsequent `derive_family_cells` pass can read both
   `CellScratch` and input family views.
6. **One member set per tag in a Task.** All read views, output views and
   per-member parameters that a Task binds with the same tag must have the same
   resolved `member_count` and ordered member names.
   - Within one component instance, plan compilation rejects per-member mappings
     whose ordered keys differ and sizes the instance's own family Fields from
     them.
   - A Task may read a family Field that another component owns. Typed Tasks
     (`read_family<Q, Tag, S>`, `flux_family<Q, Tag>`) record the family tag
     and expected per-member component count (`Q::components`) of each family
     Field they bind, and plan validation compares each bound Field's recorded
     `member_count` and ordered `member_names` — never its total `components` —
     against the Task's other family Fields and per-member mappings under the
     same tag, while also verifying that the binding's expected `Q::components`
     equals the bound Field's `member_components`. Across all Tasks (including
     untyped and diagnostic Tasks such as `conserved_mass`, until member-aware
     diagnostic reads land), plan validation rejects binding a non-family Field
     as a family, binding a family Field through any non-family read/flux/source
     binding (even when `N * member_components == Q::components`, such as
     `N = 1` with a scalar quantity or diagnostic `read_scalar`, or `N = 3`
     with a 3-vector quantity), binding a family Field under a different
     `Tag::name` than its owner declared, binding a family Field with a
     mismatched per-member component count (`Q::components !=
     member_components`), or mismatches in member count or order, while
     allowing a future Task to bind both scalar (`N` components) and vector
     (`3 * N` components) family Fields of the same `N`-member tag. (If a
     future generic component needs to bind an arbitrary family Field
     regardless of its owner's tag name, design that relaxation with its
     consumer.) Without these checks, a two-entry parameter folded over a
     three-member Field would read past its end, two differently ordered
     two-entry mappings would silently swap members, a non-family
     `Vec3Quantity` read could silently reinterpret three scalar family members
     as a 3-vector, and a scalar family binding on a 3-vector `N`-member Field
     would misinterpret `3 * N` total components as `3 * N` scalar members.
   - A component that declares no `FamilyRealParameter<Tag>` takes
     `member_count` and member names from the bound Field.
   - Untyped view lookups are private to `detail::InvocationAccess`
     ([ADR 0003](0003-stronger-physics-contracts.md)), so plugins cannot take
     family views from an untyped Task; only internal `detail::InvocationAccess`
     callers bypass this check. Likewise,
     `ParameterLookup::get(FamilyRealParameter<Tag>)` enforces `Tag::name`
     equality against the parameter's recorded family tag at runtime.
7. **Named Python member views and a uniform member axis for `N = 1`.**
   - On a scalar-member family Field (`member_components == 1`), `block.array`
     in `AMReXBlock` (initial conditions) and `AMReXTaggingBlock` (refinement
     tagging) always keeps the trailing member axis of length `N` (shape
     `(*spatial, N)`), even when `N = 1`. Non-family scalar Fields keep their
     existing `(*spatial)` shape. For future vector-per-member families
     (`member_components > 1`), the member axis stays separate from the
     per-member component axis (`(*spatial, N, member_components)`).
   - `AMReXBlock` and `AMReXTaggingBlock` expose `block.member(name)` returning
     a spatial view for that member (`(*spatial)` for scalar members, or
     `(*spatial, member_components)` for future vector members; writable during
     initialization, read-only during refinement tagging), plus
     `block.member_names` returning the ordered tuple of member names (or `()`
     on a bound non-family Field). Both respect callback lease expiration.
     Calling `block.member(name)` with an unknown name raises `KeyError`,
     calling it on a non-family Field raises `ValueError`, and accessing either
     `block.member(name)` or `block.member_names` on an `AMReXTaggingBlock`
     without a bound `field` raises `AttributeError` (matching `block.array`).
   - This lets Python simulation scripts name members (complying with
     [ADR 0008](0008-no-positional-indexing-in-user-code.md)) while keeping
     `block.array` uniform across `N = 1` and `N > 1` for vectorized operations.
8. **Auditing covers every member.** `PYQUOKKA_AUDIT_CONTRACTS=1` poisons each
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

- Within a fill, fold, or `derive_family_cells`, a kernel cannot skip a member,
  or use a raw integer or another family's index. It cannot run past the end of
  a view or per-member parameter either, because plan validation enforces
  decision 6.
- Like `CellScratch` (ADR 0007), `FamilyCellScratch` lives for one callback
  invocation on one box, is plugin-private (invisible to the `ExecutionPlan`),
  and is not poisoned by contract auditing; its values are checked for
  finiteness where they reach a declared output.
- **Not covered at compile time:** a kernel that never calls the fill at all
  still compiles, and leaves zero flux. The contract audit catches that. A
  member kernel that returns a wrong value, such as zero, is a physics error
  that only tests catch. So is a fold whose `T{}` is not the identity of its
  `+=`: it visits every member and passes the audit, but the result is wrong.
- Changing `N` or renaming/reordering members needs no recompilation, but it
  changes the Execution Plan. A checkpoint cannot be restarted with a different
  member count, member names, or member order.
- Loops over members have a run-time bound, so they may vectorize less well
  than fixed-arity code. The cost for small `N` must be measured.
- Kernels that need a dense solve across members, such as implicit radiation
  coupling between groups, are not served by decisions 4 and 5. Design that
  with its consumer.
- The first consumer (multi-material hydro) uses only scalar family members
  (`Q::components == 1`), so v1 C++ family views (`FamilyReadView`,
  `FamilyFaceFluxView`, `FamilyDirectionalFluxView`) and `FamilyCellScratch`
  enforce `Q::components == 1`.
  Because the compiler and Execution Plan already track `member_count`
  separately from `member_components`, future PRs can add vector-per-member
  family views (such as 3-vector fluxes per group in multi-group radiation)
  without redesigning plan serialization or Task validation.
- The change touches public headers under `include/pyquokka/` (adding
  `include/pyquokka/family.hpp` and updating `pyquokka/source/v1/`, changing
  the build identity) and records `member_count`, `member_components`, and
  ordered `member_names` alongside total `components` on family Field
  `StorageBinding` entries in `ExecutionPlan` (and `ResolvedPlan::fields`),
  and the declared family tag name on family `RuntimeParameterBinding` entries,
  affecting restart identity for family Fields and parameters. Fixed-shape
  Fields and non-family parameters serialize without family metadata as they do
  now, so existing plans do not change.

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
  family, a family tag with a null or empty `Tag::name`, constructing a
  `FamilyIndex`, `Family`, `FamilyCellScratch`, family view (`FamilyReadView`,
  `FamilyFaceFluxView`, `FamilyDirectionalFluxView`), or `FamilyValues<Tag>`
  directly, taking `view<Q>()` from a temporary `FamilyCellScratch`, duplicate
  or absent quantity types in `FamilyCellScratch`, direct `store` on a family
  view, calling `mutable_at` on a `FamilyRealParameter`, an out-of-stencil
  `GrownCell<G>` read inside `derive_family_cells`, and a fill or
  `derive_family_cells` kernel with the wrong return type.
- **Contract errors and defaults:** non-mapping values (scalars or lists,
  including lists shaped like the Python-to-C++ wire encoding), empty mappings,
  invalid (non-string or empty) keys rejected on the Python side without
  coercion, duplicate or invalid member names rejected by C++ compiler
  validation, invalid values (`bool`, non-numeric, or non-finite), supplied
  mappings that disagree in length, names, or insertion order (including
  partial key subsets) across the Python-to-C++ boundary, omitting all
  per-member parameters of a family tag on a component that owns a family Field
  or declares `FamilyRealParameter<Tag>`, and any family parameter marked
  steerable (`mutable_at`); omitted sibling parameters broadcast their scalar
  defaults independently per component instance and family tag and materialize
  into `RuntimeParameterBinding`, `ResolvedPlan::components`, and
  `SemanticGraph::components` with numeric entries normalized to `double` so
  omitting a default `d` matches supplying `{name: d, ...}` explicitly
  (including integer literals such as `1` matching `1.0`), and
  `CompiledSimulation.components[...].parameters` exposes insertion-ordered
  `dict[str, float]` mappings (including materialized omitted sibling defaults)
  after `compile()`, `run()`, and `restore()`; restart with a different member
  count, names, or order; a Task (including an untyped or diagnostic Task such as
  `conserved_mass`) that binds a non-family Field as a family, binds a family
  Field through a non-family read/flux/source binding (including `N = 1` scalar
  or diagnostic `read_scalar` and `N = 3` 3-vector collisions), binds a family
  Field under a different `Tag::name` than its owner declared, reads another
  component's family Field with a different member count or key order from its
  own per-member mappings, or reads two family Fields of different member sets
  under the same tag; and at runtime, `ParameterLookup::get` aborts when a
  `FamilyRealParameter<Tag>` looks up a family parameter registered under a
  different `Tag::name`.
- **Separate member count vs. `Q::components`:** compiler tests verify that a
  family Field resolves total `components = member_count * member_components`
  (preserving declared per-member shape), records the owner's family tag name
  on `FieldSchema` and records `member_count`, `member_components`, and ordered
  `member_names` on `StorageBinding` in `ExecutionPlan` (and
  `ResolvedPlan::fields`) independently of total `components`, validates a Task
  that binds both a scalar (`member_components == 1`) and a vector
  (`member_components > 1`) family Field of the same tag by comparing
  `member_count` and `member_names` rather than total `components`, and rejects
  a Task that binds a family Field with a mismatched per-member component count
  (`Q::components != member_components`, such as binding a 3-vector family
  Field through a scalar family view).
- **Python member views:** `block.array` has shape `(*spatial, 1)` for `N = 1`
  and `(*spatial, N)` for `N > 1` on a family Field (while non-family scalar
  Fields keep shape `(*spatial)`); `block.member(name)` returns writable
  (initialization) and read-only (tagging) views matching `block.array` in
  `block.member_names` order; `block.member_names` returns `()` on a bound
  non-family Field; unknown names raise `KeyError`, `block.member(name)` on a
  non-family Field raises `ValueError`, expired leases raise
  `LeaseExpiredError`, and `block.member(name)` / `block.member_names` on an
  unbound `AMReXTaggingBlock` raise `AttributeError`.
- **Fold identity:** a fold that takes a minimum over members with positive
  values returns the smallest value, not zero.
- **Audit test:** a Task that never fills its family flux aborts under auditing.
- **Overhead:** extend `tests/cpp/zero_overhead_kernel.cpp` to compare
  `fill_family_flux`, `fold_family`, and `derive_family_cells` with
  hand-written loops, per innermost loop.

## Deferred extensions

1. **Mixed kinds of EOS.** Decision 1 covers real-valued parameters, which is
   enough for stiffened gases. Choosing a different EOS kind or data file for
   each material needs a per-member name parameter. That should land with
   tabulated materials.
2. **Families without parameters.** Passive scalars may have no per-member
   real-valued mapping to take member names and count from. A dedicated list of
   member names (or count) could supply them; decide with that consumer.

## Alternatives considered

- **Expand a family into `N` separate Fields:** an earlier draft expanded a
  family into a list of member Fields, which would give each member its own
  Semantic Type, but loses guaranteed contiguous storage and requires
  per-member binding lookups. A single Field with `N` named members (decisions
  1 and 7) keeps storage contiguous by construction, keeps Python callbacks
  free of positional indexing, and gives future scalar consumers (such as the
  conserved-mass diagnostic) a member name to select by.
- **Rely only on `PYQUOKKA_AUDIT_CONTRACTS=1`:** it sees only the paths an
  audited run exercises, and it cannot detect a sum that skips a member.
- **Make `N` a C++ template parameter:** changing the number of materials would
  mean recompiling, against PyQuokka's run-time case selection.
- **Fix a compiled-in maximum `N`:** simple, and it allows per-cell arrays, but it
  adds an arbitrary limit that the first consumer does not need.
- **Give kernels a plain component count and `operator()(cell, n)`:** the smallest
  change, but it gives up the index and completeness checks this ADR is for.
