# ADR 0002: Bounded AMR subcycles

## Status

Proposed for domain review; implemented for the stock integrators.

## Context

Unrolling ratio-two subcycling duplicates every descendant step. With 20
fine levels, Forward Euler needs 2,097,151 dynamic advances per fully active
coarse step. Neither the compiler nor inspection tools should allocate that
many copies of identical Task bindings. Compressing just the diagram would
leave compilation, hashing and checkpoint serialization exponential.

## Decision

Use structured, counted AMR loops in the ordered native schedule, resolved
graph and Execution Plan. A `BeginSubcycle` names its child level and stores
`repeat_count`. Its matching `EndSubcycle` names the same level. No arbitrary
jumps or data-dependent trip counts are permitted. Limits are 20 nested
loops and two iterations each. Lower-level flat schedules remain supported.

The compiler checks the complete shape of structured steps, including one
contiguous integration sequence per level, timestep divisors, nested child
steps, interface synchronization and a final fine commit. Each child settles
its own interfaces and accumulates only into its parent's register. Thus
checking synchronization debt needs a single pass over the stored bodies.
Control operations occur only once after the outer synchronization.

The native executor uses a stack of active loop positions and counts. It
checks active levels on entry after any parent regrid. Each pair starts on
the parent's clock to bound roundoff from repeated fine timestep additions.
This can change last-bit evaluation times compared with free-running fine
clocks. The timestep selection pass evaluates each static stage-zero binding
once on synchronized data, not once per later substep. The numerical stage
coefficients and flux weights are unchanged.

## Consequences

The plan, hash input, and diagram grow linearly in the configured depth.
A stored node index identifies a static instruction, not an execution count.
The time and memory cost of actual refinement is not removed. At high depths
use block-local tagging and check integer plotfile and grid limits.

Both loop markers and the count enter canonical serialization. AMR plan
hashes change, and the source-interface change also changes build identity.
Older checkpoints are not restart-compatible; no migration is attempted.
