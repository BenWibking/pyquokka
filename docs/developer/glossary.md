# Domain vocabulary

PyQuokka's core design relies on precise semantic typing, so consistent
terminology across code, tests, ADRs, and documentation is essential.

The single source of truth for project terminology is
[`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md) at
the repository root. Where this page and `CONTEXT.md` ever disagree,
`CONTEXT.md` takes precedence.

## Core terms

**Field**
: A mesh quantity whose semantic identity and storage schema are declared
together.

**Semantic Type**
: A stable description of what a quantity means independently of its storage.

**Resource**
: A versioned use of a Field or Semantic Type, such as current state, next
state, a Transport Flux, or a Local Source.

**Transport Flux**
: A face-centered transfer of a conserved Field between control volumes.
Transport Fluxes participate in flux-register accumulation and reflux at
coarse-fine interfaces.

**Local Source**
: A cell-centered creation, destruction, or exchange rate that does not
represent transport between control volumes. A Local Source is applied by the
stage update, or by a **Split Source** step, and never enters a flux register.

**Task**
: A declared operation with explicit resource reads, creations, contributions,
and spatial footprint.

**Field Family**
: A Field with one member slice per member of a named set, such as materials,
whose member names and count are set in the case file (ADR 0009). The compiler
takes the ordered member names and count from the family's per-member parameter
mappings. Kernels visit every member through `fold_family`, `fill_family_flux`,
and `derive_family_cells`; they cannot select one by integer. Python callbacks
name members through `block.member(name)` and `block.member_names`.
_Avoid_: species array, component vector

**Carrier Field**
: The Field relative to which AMR interpolates another, declared with
`interpolate_relative_to`. The part of the other Field that is a constant times
the Carrier Field, such as offset energy carried by density, is added back after
interpolation.

**Physical Boundary**
: What lies beyond one side of a non-periodic axis, chosen in the case file:
outflow or reflecting. Outflow lets gas leave and never lets it in. The runtime
fills those ghost cells and limits the fluxes; operators do not.

**Boundary Ledger**
: The running amount of each state component that has left the domain through each
side, from the fluxes the stage updates applied. It is part of the checkpointed
state.
_Avoid_: conservation ledger, which means the proposed gas-particle exchange
record (`docs/stronger-physics-contracts-design.md`)

**Spatial Vector**
: A Field whose three components are the x, y and z parts of a vector, declared
with `spatial_vector`. A Physical Boundary can flip the normal one.

**Split Source**
: A Task whose Local Sources act for half a step before the Runge-Kutta Stages and
half a step after them, instead of inside them.

**Lockstep Schedule**
: An AMR schedule in which every level takes the same timestep. With subcycling,
each finer level takes half the step of the level below it. (Avoid "synchronized
schedule": "synchronized" describes a hierarchy after reflux and average-down.)

**Method-of-Lines Operator**
: A spatial discretization Task that evaluates an explicit right-hand side from
one stage state without owning timestep integration or embedding a temporal
predictor.

**Runge-Kutta Stage**
: A runtime-created version of the conserved Fields together with the time and
affine coefficients needed to evaluate and combine a Method-of-Lines Operator.

**Canonical Physical Quantity**
: A nominally identified physical value (`Quantity<Meaning, Measure>`) whose
meaning, measure, and frame are part of its compile-time contract at callback
and constitutive boundaries. Equal scalar representations do not make two
Canonical Physical Quantities interchangeable.

**Lifecycle Predicate**
: A plan-visible fact, tracked per level or per coarse-fine interface, that an
operation requires, forbids, establishes or invalidates. The four are
`GhostsValid`, `CandidateValidated`, `FluxDebtLive` and `AverageDownPending`.
Every Lifecycle Predicate recorded in a plan was enforced when it was compiled.

**Hierarchy Epoch**
: The identity of one hierarchy layout and ownership generation. Regridding
advances the Hierarchy Epoch and invalidates views and attachments from earlier
generations.

**Execution Plan**
: The authoritative ordered form containing resolved storage, per-axis ghost
requirements, invocations, Lifecycle Predicates, and AMR lifecycle operations.

## Relationships

- A **Field** has exactly one **Semantic Type** identity.
- A **Field** supplies current, next, **Transport Flux**, and **Local Source**
  Resources.
- A **Task** reads, creates, or contributes **Resources**.
- Every operator **Task** is a **Method-of-Lines Operator** or a **Split Source**.
- An integrator creates **Runge-Kutta Stages** without naming physics Fields or
  Tasks.
- A transport **Task** contributes a **Transport Flux**; a source **Task**
  contributes a **Local Source**.
- A **Local Source** Task has zero spatial footprint and requires explicit
  physical-source authority.
- Physics callbacks bind typed views over **Canonical Physical Quantities**
  through a single typed registration builder rather than untyped view lookups.
- The compiler validates **Lifecycle Predicates** and per-resource, per-axis
  stencils when lowering **Tasks** into one **Execution Plan**.
- Only the runtime creates a Field's next **Resource**: the stage update, and the
  steps that apply **Split Sources** around it.
- Regridding advances the **Hierarchy Epoch**, invalidating stale synchronized
  hierarchy views.

## Vocabulary hygiene

- **Do not drift to synonyms.** Avoid using "component", "kernel", "operator",
  and "task" interchangeably, and do not introduce new architectural terms
  without updating `CONTEXT.md` (see
  [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md#9-domain-vocabulary-drifting)).
- **Flagged ambiguity (`field`):** "field" previously meant only a storage
  schema; it now always means the combined semantic and storage declaration.
- **Provisional terms in proposals:** Terms introduced inside the unaccepted
  parts of [Design Proposals](proposals.md) (such as `Local Update`, `Evolution
  Partition`, `Level Interval`, `Level Step`, `Effect Signature`) are
  **provisional** and are not yet part of `CONTEXT.md` or the implemented
  interface.
