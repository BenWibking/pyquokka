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
stage update and never enters a flux register.

**Task**
: A declared operation with explicit resource reads, creations, contributions,
and spatial footprint.

**Method-of-Lines Operator**
: A spatial discretization Task that evaluates an explicit right-hand side from
one stage state without owning timestep integration or embedding a temporal
predictor.

**Runge-Kutta Stage**
: A runtime-created version of the conserved Fields together with the time and
affine coefficients needed to evaluate and combine a Method-of-Lines Operator.

**Execution Plan**
: The authoritative ordered form containing resolved storage, invocations, and
AMR lifecycle operations.

## Relationships

- A **Field** has exactly one **Semantic Type** identity.
- A **Field** supplies current, next, **Transport Flux**, and **Local Source**
  Resources.
- A **Task** reads, creates, or contributes **Resources**.
- Every operator **Task** is a **Method-of-Lines Operator**.
- An integrator creates **Runge-Kutta Stages** without naming physics Fields or
  Tasks.
- A transport **Task** contributes a **Transport Flux**; a source **Task**
  contributes a **Local Source**.
- A **Local Source** Task has zero spatial footprint and requires explicit
  physical-source authority.
- The stage update is the sole creator of a Field's next **Resource**.
- The compiler lowers **Tasks** into one **Execution Plan**.

## Vocabulary hygiene

- **Do not drift to synonyms.** Avoid using "component", "kernel", "operator",
  and "task" interchangeably, and do not introduce new architectural terms
  without updating `CONTEXT.md` (see
  [`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md#9-domain-vocabulary-drifting)).
- **Flagged ambiguity (`field`):** "field" previously meant only a storage
  schema; it now always means the combined semantic and storage declaration.
- **Provisional terms in proposals:** Terms introduced inside the unaccepted
  [Design Proposals](proposals.md) (such as `Local Update`, `Evolution
  Partition`, `Level Interval`, `Level Step`, `Canonical Physical Quantity`,
  `Effect Signature`, `Lifecycle Predicate`, `Hierarchy Epoch`) are
  **provisional** and are not yet part of `CONTEXT.md` or the implemented
  interface.
