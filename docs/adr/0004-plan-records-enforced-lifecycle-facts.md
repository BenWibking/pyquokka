# ADR 0004: The plan records the lifecycle facts that were enforced

## Status

Proposed for domain review; implemented.

## Context

ADR 0003 made Lifecycle Predicates visible in the Execution Plan. The checks
and the recorded text were separate code. Two hand-written validators
enforced the rules, and a third function produced the strings. The strings
used names the validators never tested (`StageReady`, `HierarchySynchronized`,
`CommittedStepStart`, `HierarchyEpochCurrent`, `FluxRegisterZeroed`,
`CommittedSubstep`, `FluxCorrected`, `InterfaceSynchronized`). The plan also
omitted things the validators did enforce: every invalidation, every
must-not-hold condition, and the flux-debt and average-down bookkeeping. A
reader of a plan could not tell which recorded predicates were checked.

## Decision

Lifecycle rules are one table in `src/compiler/lifecycle_rules.cpp`. A row
names an operation and stage position and lists the facts it needs, forbids,
sets and clears. One generic loop enforces the rows.

There are four facts, each tracked per level or per coarse-fine interface:
`GhostsValid`, `CandidateValidated`, `FluxDebtLive` and `AverageDownPending`.
Flux debt is a boolean, because it was only ever compared with zero.

Each node in the Resolved Graph and the Execution Plan records four lists
generated from the rows that applied to it: `requires`, `forbids`,
`establishes` and `invalidates` (`*_predicates` on bound nodes). Terms are
resolved to concrete levels, written `Fact(level=L)` or `Fact(level=A..B)`. A
row guarded on flux contribution is recorded only when the guard holds. A term
whose level does not exist on the hierarchy is omitted.

The eight unenforced names are removed. `HierarchySynchronized` is now the
`forbids` list on `Diagnostics` and `OptionalCheckpoint`. `SteeringSafePoint`
records nothing, because only its position in the schedule is checked.

Level domains and the structural checks in `schedule_validation.cpp` are
enforced but are not facts, and are not recorded on nodes.

## Consequences

- The canonical Execution Plan changes for every case, so plan hashes and
  restart identity change. Checkpoints written before this change do not
  restart. The build identity is unaffected.
- Any later edit to the table changes restart identity again.
- Replaying a plan's recorded lists reproduces the compiler's accept or
  reject decision for schedules whose nodes are on valid levels. A test
  checks this against a frozen copy of the old validators.
- Failure messages are generated, for example
  `Advance on level 1 requires GhostsValid(level=1)`. Their wording changed.
- Tools that read `HierarchySynchronized` or the other removed names from a
  plan must read the new lists.
- The glossary definition of Lifecycle Predicate in `CONTEXT.md` narrows to
  the four tracked facts. `CommittedStepStart` and `HierarchySynchronized`
  remain ordinary words in prose, not plan predicates.

## Alternatives considered

- Keep the old names as labels on the rows. This leaves the plan
  byte-identical but keeps unenforced names in it. It was implemented first
  and the maintainer chose to change the strings instead.
- Record only `requires` and `establishes`. The plan would still hide
  invalidations and the synchronization conditions.
