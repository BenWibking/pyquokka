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

- State the operator's guarantees, valid input range, and limitations next
  to its declaration. For new or changed numerical methods, also show an
  accuracy test against an independent reference or expected convergence
  rate. Name an incorrect implementation the test would catch.
- Keep minimized counterexamples. Do not weaken tolerances, exclude inputs,
  or add floors or clipping just to make a test pass. Justify any change to
  the numerical method or its supported range and obtain domain review.
- For Quokka ports, record the upstream commit, source paths, omissions, and
  numerical differences alongside the code. Compare a shared problem.
- Only a domain expert can approve a canonical example. Until one is listed
  here and in the authoring guide, do not copy patterns from nearby plugins.
- Target the supported 1D and 2D CPU backends. GPU execution and 3D are
  deferred; do not infer support from device annotations or compilation.

### Architecture and review

- Use the terms in `CONTEXT.md`. Design proposals are not specifications.
  Flag conflicts between code, architecture, and accepted ADRs rather than
  silently resolving them. Record consequential decisions in ADRs.
- Require a concrete physics consumer for each new framework abstraction.
  Explain why the current interface is insufficient and land the consumer
  and its tests with the feature, unless a maintainer approves a staged plan.
- Keep one numerical change per PR. Separate mechanical refactors from
  changes in numerical behavior. Use the [PR checklist](.github/pull_request_template.md)
  and request domain-expert review for numerical changes.
- Report the dimensions, MPI ranks, and AMR cases actually tested and any
  gaps. Call out changes to the canonical Execution Plan or restart identity;
  even comments in compiled plugin sources affect the build identity.
