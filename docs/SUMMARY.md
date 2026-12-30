# Summary

[Introduction](introduction.md)

# User Guide

- [Quick start](user/quickstart.md)
  - [Nix and Lix setup (macOS and Linux)](nix-setup.md)
  - [HPC and containers (Apptainer)](user/hpc-and-containers.md)
- [Writing a simulation case](user/writing-simulations.md)
- [Built-in components](user/built-in-components.md)
- [CLI, outputs, and checkpoints](user/cli-and-outputs.md)

# Developer Guide

- [Architecture](architecture.md)
- [Domain vocabulary](developer/glossary.md)
- [Dependent types and category theory in PyQuokka](developer/type-and-category-theory.md)
- [Comparison with Quokka, Uintah, and Parthenon](architecture-comparison.md)
- [Quokka historical bug classification](quokka-bug-classification.md)
- [Building and testing](developer/building-and-testing.md)
- [Plugin authoring and operator testing](plugin-authoring.md)
- [Distributing fork patches with Nix](developer/nix-patches-for-forks.md)
- [Architecture decision records](adr/overview.md)
  - [ADR 0001: Separate Transport Fluxes and Local Sources](adr/0001-separate-transport-fluxes-and-local-sources.md)
  - [ADR 0002: Bounded AMR subcycles](adr/0002-bounded-amr-subcycles.md)
  - [ADR 0003: Hybrid Physics Contracts and Guarded Callback Seams](adr/0003-stronger-physics-contracts.md)
  - [ADR 0004: The plan records the lifecycle facts that were enforced](adr/0004-plan-records-enforced-lifecycle-facts.md)
  - [ADR 0005: Static stencil offsets in typed read views](adr/0005-static-stencil-offsets.md)
  - [ADR 0006: Raise fatal runtime errors on single-rank Python runs](adr/0006-raise-fatal-errors-on-single-rank-runs.md)
  - [ADR 0007: Bounded loop combinators for opaque cell and face tokens](adr/0007-bounded-loop-combinators.md)
  - [ADR 0008: No positional indexing in user-authored code](adr/0008-no-positional-indexing-in-user-code.md)
  - [ADR 0009: Runtime-cardinality effect completeness with indexed family combinators](adr/0009-runtime-cardinality-effect-completeness.md)
  - [ADR 0010: Interpolate Fields relative to a carrier Field across AMR levels](adr/0010-carrier-relative-amr-interpolation.md)
  - [ADR 0011: Use general-EOS HLLC as the default flux for material hydro](adr/0011-general-eos-hllc.md)
  - [ADR 0012: Fill physical boundaries by kind, with one tagged loop per phase](adr/0012-physical-boundary-fills.md)
  - [ADR 0013: Record what leaves through each side of the domain](adr/0013-boundary-ledger.md)
  - [ADR 0014: Apply gravity as a split source](adr/0014-split-sources-and-gravity.md)
  - [ADR 0015: Advance all AMR levels with one timestep](adr/0015-lockstep-amr-schedule.md)

# Design Proposals

- [Unaccepted design proposals](developer/proposals.md)
  - [Proposal: Heterogeneous physics execution](physics-execution-design.md)
  - [Proposal: Stronger physics contracts](stronger-physics-contracts-design.md)
  - [Proposal: CuPy and DLPack GPU callback integration](cupy-dlpack-design.md)
