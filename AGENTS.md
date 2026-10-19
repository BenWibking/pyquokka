## Agent skills

### Issue tracker

Issues and PRDs are tracked in GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the repository's canonical five-role triage vocabulary. See `docs/agents/triage-labels.md`.

### Domain docs

This is a single-context repository; read `docs/architecture.md`, root `CONTEXT.md` when present, and relevant ADRs. See `docs/agents/domain.md`.

### Physics operators

The in-tree plugins under `plugins/` are not style references; see
`RISKS.md` before writing or porting a physics operator. Every physics
operator must have property-based tests for the invariants it claims
(positivity, boundedness, consistency, symmetry, admissibility,
conservation). A change that adds or modifies an operator is not done until
those tests exist and pass. See "Testing physics operators" in
`docs/plugin-authoring.md`.
