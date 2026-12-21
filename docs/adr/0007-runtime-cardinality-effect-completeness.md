# ADR 0007: Runtime-cardinality effect completeness with indexed family combinators

## Status

Draft — design record only; implementation deferred to co-landing with the first
runtime-cardinality physics consumer (passive-scalar transport or multi-group
radiation), per [ADR 0003](0003-stronger-physics-contracts.md) and `AGENTS.md`.

## Context

For fixed-arity conserved tuples, [ADR 0003](0003-stronger-physics-contracts.md)
enforces effect completeness at compile time by making flux and rate wrappers
(`FluxOf<T>`, `RateOf<T>`, `hydro::EulerFaceFlux`) non-default-constructible: a
kernel cannot omit a conserved component without failing to compile.

That mechanism breaks down for **runtime-cardinality families** whose member
count is selected in the Python case file rather than fixed in C++ source—most
notably passive scalars (`N` advected species, `Evolution::carried`) and
multi-group radiation (`G` energy groups). If a kernel receives a mutable view
of `N` slots and iterates `0 .. N` manually, an off-by-one loop, early
`continue`, or omitted scalar update still compiles cleanly. In Quokka's
history, incomplete coupled updates across passive scalars and multi-group slots
are a recurring regression family
([Quokka historical bug classification](../quokka-bug-classification.md)).

Debug-mode NaN sentinel auditing (`PYQUOKKA_AUDIT_CONTRACTS=1`) catches
unwritten output slots at runtime when auditing is enabled, but does not catch
missing slots statically or in unaudited release builds.

In dependent type theory, a runtime-sized family of length `N` is indexed by
bounded indices `Fin N`, and completeness is expressed as a **total function**
`Π (m : Fin N), FluxOf<Member>` rather than imperative mutation of an array.

## Decision

When the first runtime-cardinality physics consumer lands, extend
`pyquokka/source/v1` with **indexed family views and total fill combinators**
so kernels supply every family member by construction:

1. **Family declarations in the Semantic Graph.**
   Components declare runtime-sized families (for example, `AdvectedScalars` or
   `RadiationGroups`) whose concrete member `Field` list is resolved during plan
   compilation and recorded in the canonical `Execution Plan`.
2. **Opaque family member tokens (`FamilyIndex<FamilyTag>`).**
   Each family defines an opaque index token (`FamilyIndex<FamilyTag>`) with no
   public constructor and no integer arithmetic, analogous to `LoopCell` and
   `LoopFace<A>` in [ADR 0006](0006-bounded-loop-combinators.md). A kernel
   cannot index family slot `m` with a raw `int`.
3. **Total family effect combinators instead of raw mutable spans.**
   Family output views (`FamilyFaceFluxView<Q, FamilyTag, A>`,
   `FamilyCellRateView<R, FamilyTag>`) expose no raw `store(int member, ...)`
   method. Instead, kernels populate every member through a total combinator
   that iterates all `0 .. count - 1` members internally and requires the
   callback to return a non-default-constructible `FluxOf<Q>` or `RateOf<Q>`:

   ```cpp
   // Conceptual API sketch (co-lands with first passive-scalar or radiation consumer)
   pyquokka::for_each_face(
       density_flux,
       [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
         auto const hydro_flux = /* ... */;
         density_flux.store(face, hydro_flux.mass);
         // Visits every active scalar member 0..N-1 and stores the returned
         // non-default-constructible FluxOf<AdvectedScalar> unconditionally.
         pyquokka::fill_family_flux(
             scalar_fluxes.template axis<A>(), face,
             [=](pyquokka::FamilyIndex<AdvectedScalars> s) noexcept
                 -> pyquokka::FluxOf<AdvectedScalar> {
               auto const q_upwind = select_upwind(scalars.member(s), face, hydro_flux.mass);
               return pyquokka::FluxOf<AdvectedScalar>::from_raw(
                   hydro_flux.mass.raw() * q_upwind.raw());
             });
       });
   ```

   Because the callback's return type is `FluxOf<Q>` (non-default-constructible)
   and the combinator owns the loop over `0 .. count - 1`, omitting a member or
   forgetting to write a slot becomes a compile error.
4. **Coherent family-count binding in `typed_task` and plan validation.**
   `typed_task(...)` binds matching `FamilyReadView<Q, FamilyTag, S>` and
   `FamilyDirectionalFluxView<Q, FamilyTag>` handles against the same expanded
   `Field` list. Plan validation verifies that primary and fallback operators
   expand to identical family member sets before execution.
5. **Defense in depth via NaN sentinel auditing.**
   `PYQUOKKA_AUDIT_CONTRACTS=1` continues to poison every expanded family
   output slice and verify post-kernel finiteness across all members.

## Consequences

- Omitting a passive scalar or radiation group in a transport or source kernel
  fails to compile rather than silently leaving zero flux or relying solely on
  audited debug runs.
- `FamilyIndex<FamilyTag>` prevents cross-family index confusion (indexing a
  radiation-group view with a passive-scalar index fails to compile).
- Kernels that couple all members simultaneously (for example, a matrix
  solve across radiation frequency groups) will need a companion
  `fill_family_rates` / batch combinator rather than a purely per-member map;
  that variant should be designed only when a concrete multi-group radiation
  consumer requires it.
- Landing this abstraction changes the `pyquokka/source/v1` headers (build
  identity) and adds expanded family bindings to the canonical `Execution Plan`
  (restart identity).

## Verification plan (when implemented)

- **Concrete consumer:** co-land with passive-scalar advection/transport on
  `hydro_euler` (testing `N = 0, 1, 3` scalars in 1D and 2D, serial and MPI,
  with AMR subcycling and reflux).
- **Compile-fail tests:** verify rejecting raw `int` family indexing,
  cross-family `FamilyIndex` mixing, default-constructed `FluxOf` returns, and
  unbound family output views.
- **Zero-overhead check:** extend `tests/cpp/zero_overhead_kernel.cpp` to verify
  `fill_family_flux` inlines to the same loop instructions as raw component
  indexing under `-O2`.
- **Property tests:** Hypothesis tests verifying scalar conservation across
  AMR interfaces, concentration bounds (`0 <= q_s <= 1` / sum-to-one when
  applicable), transpose equivariance, box-decomposition invariance, and
  `PYQUOKKA_AUDIT_CONTRACTS=1` bit-identical agreement.

## Alternatives considered

- **Rely solely on `PYQUOKKA_AUDIT_CONTRACTS=1` NaN poisoning:** catches missed
  writes only on exercised code paths in audited builds; does not prevent
  compile-time index confusion between two families.
- **Encode family cardinality `N` as a C++ template parameter:** requires
  recompiling native extensions whenever a user changes the number of passive
  scalars or radiation groups in a Python case script, violating PyQuokka's
  runtime case-selection model.
