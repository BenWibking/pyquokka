# Unaccepted design proposals

> **Not implemented — not specifications:** The documents in this section are
> **design proposals for review**. They explore future architecture directions
> and do **not** describe PyQuokka's current source interface, compiler, or
> runtime.

Authoritative behavior is documented in:

- [Architecture](../architecture.md) — implemented compiler and runtime design;
- [Domain vocabulary](glossary.md) and
  [`CONTEXT.md`](https://github.com/BenWibking/pyquokka/blob/main/CONTEXT.md) —
  accepted domain terminology;
- [Architecture decision records](../adr/overview.md) — accepted and
  in-review architectural decisions.

Before implementing any piece of a proposal, review
[`RISKS.md`](https://github.com/BenWibking/pyquokka/blob/main/RISKS.md#6-proposals-that-read-like-specifications)
and [`AGENTS.md`](https://github.com/BenWibking/pyquokka/blob/main/AGENTS.md):
new abstractions require a concrete physics consumer, and resolved design
decisions must be recorded as ADRs rather than inferred from proposal text.

## Proposals under review

- **[Proposal: Heterogeneous physics execution](../physics-execution-design.md)** —
  Explores plan-driven multi-allocation hierarchy storage (including
  face-centered Fields), transactional `Local Update` tasks, `Evolution
  Partition`s, symmetric operator splitting, nested subcycling, per-stage
  first-order flux correction, and subdivided `Level Step` retry.
- **[Proposal: Stronger physics contracts](../stronger-physics-contracts-design.md)** —
  Explores nominal C++ physical quantity types, schema-complete effect
  signatures, carry policies, conservation ledgers, and lifecycle/spatial
  typestates on top of the heterogeneous execution direction.
- **[Proposal: CuPy and DLPack GPU callback integration](../cupy-dlpack-design.md)** —
  Explores zero-copy DLPack array views and CuPy GPU execution across NVIDIA
  CUDA and AMD ROCm/HIP for refinement tagging (including JIT kernels), Field
  initialization, custom Python diagnostics, and future pure-SoA particle
  initialization.
