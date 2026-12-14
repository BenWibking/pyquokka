## Change and rationale

<!-- What changed and why? For a new abstraction, name the physics consumer
and explain why the existing interface is insufficient. Link relevant ADRs. -->

## Verification

<!-- Give commands and results, including dimensions, MPI ranks, AMR layouts
and any gaps. Note changes to the canonical Execution Plan or restart identity. -->

## Numerical review

<!-- Delete this section for non-numerical changes. Include evidence or links
for each applicable item. Leave domain approval to the reviewer. -->

- [ ] Describe the equation or approximation changed, separately from mechanical edits.
- [ ] State the supported regime, limitations, and guarantees. Link passing property tests for each claimed invariant.
- [ ] Show accuracy against a reference or expected convergence rate. Give measured errors, justify tolerances, and name a defect the test detects.
- [ ] For a bug fix, retain the failing input as a regression test.
- [ ] For a port, record the upstream commit, paths, omissions, numerical differences, and shared-problem comparison.
- [ ] Domain expert has reviewed the numerical reasoning and verification results.
