# Giant impact in PyQuokka: infrastructure gaps, filled one physics slice at a time

Each slice lands one gap with the physics that needs it, and ends in a runnable test. One numerical change per PR, each with property tests and an independent accuracy check. "Stage N" means the stages in Quokka's `giant_impact_plan.md`. New ADRs start at 0015, numbered in merge order; drafts #46 and #47 also claim 0015 and 0016.

## Written (status on 2026-12-30)
Slice 0 is on `main`. Slices 1-4 are in open PRs that merge in this order: #50, #49, #51, #52, #55. They await numerical review by a domain expert.

0. **Typed scratch and Field families.** Merged: #44 (ADRs 0007, 0008) and #45 (ADR 0009). Also merged: #56 (subnormal numbers broke checkpoints on macOS) and #57 (test output filled the disk).
1. **One material.** Now the N = 1 case of slice 2. #48 is closed.
2. **N materials, N chosen in the case file.** #50 (ADR 0010) makes AMR interpolation independent of the energy offset. #49 adds `hydro.material:stiffened_gas` with named materials.
3. **Shock tubes and slab release.**
   - *Flux (ADR 0011, in #49):* HLLC is the default, LLF remains as `stiffened_gas_llf`, and HLLE was dropped (#53 and #54 are closed). It needs only pressure, sound speed and dP/d(rho e). A contact at rest is kept bit for bit on one grid.
   - *Boundaries (#51, ADR 0012):* outflow and reflecting. Outflow blocks inflow exactly.
   - *Boundary Ledger (#52, ADR 0013):* totals leaving through each side. This will measure escaped mass in the collision. It does not record gravity.
4. **Hydrostatic column.** #55 (ADR 0014, amends ADR 0001). Gravity acts as half a kick before the stages and half after, each with the exact change in kinetic energy. Second order across refinement edges; not well balanced.

**Before slice 5:** find out why the container image build fails on #51.

## To do
5. **Same tests without subcycling.** *Gap: synchronized AMR schedule.* All levels share one timestep, and all levels are kicked together, as in Quokka. Done when the tests of slices 2-4 pass under both schedules.
6. **Strong shocks into near-vacuum.** *Gap: failure handling.* Start from a pinned case that breaks HLLC. Validate the candidate state, repair with first-order fluxes, then reject and halve the step; count every correction. More urgent now that HLLC is the default. (Stage 3)
   - A retry must save the state from before the first half kick, which overwrites it.
   - Also cover AMR interpolation of kinetic energy, which is still limited separately, and energy below the cold curve.
7. **Real materials.** *Gap: table assets.* One named data file per tabulated material, with its checksum in the plan and restart identity; a missing table is an error. Iron and forsterite shock tubes. (Stage 2)
   - *Tables:* `ANEOS_forsterite_S19.txt` and `ANEOS_iron_S20.txt` (Zenodo 12732259, CC-BY-4.0), as in GIZMO's test suite. They hold u, P, cs and S on a (rho, T) grid. dP/d(rho e) can come from differencing them. If that is too noisy, regenerate them with M-ANEOS (MIT), which computes the derivatives, after reproducing the published tables. Handle dP/de <= 0 in cold or mixed-phase matter.
   - *Phase boundaries:* the fundamental derivative G changes sign there, and HLLC's wave speeds are not shown to be large enough. Detect and switch: where G changes sign or the phase flags differ, and pressure or normal velocity also jumps, use LLF with the wave-speed bound of Clayton, Guermond & Popov (2022). Contacts at rest stay exact.
   - *Tests:* the van der Waals composite wave from that paper and the Bizarrium problem (Heuze, Jaouen & Jourdren 2009), both with PLM.
8. **Jeans waves.** *Gap: hierarchy solver.* A Poisson solve in periodic 2D that publishes acceleration as a Field, applied by slice 4's split source. Done when growth rates match theory on one level and with AMR. Measure energy drift here.
9. **3D backend.** *Gap: `_native_3d`, build, CI and tests.* Rerun slices 2, 3, 5 and 8 in 3D with axis-permutation tests, then sphere advection. (Stage 6)
10. **One planet: first milestone.** *Gap: isolated gravity; potential, pressure and temperature in plotfiles.* Profile generator, then a planet at rest and boosted at 10 km/s across refinement. Use the source plan's go/no-go targets. Decide here whether hydrostatic balance needs a well-balanced scheme. (Stages 7-8)
11. **Collision.** *Gap: none expected.* Head-on, then oblique, at 200 and 100 km; remnant and disk classifier on plotfiles. (Stage 9)
12. **50 km runs and timing.** *Gap: GPU backend.* Measure CPU cost in slice 11 before committing. (Stage 10)

## Order
- Slice 5 is next: 6 and 8 need it. Slice 6 should follow it directly. Slice 7 can run in parallel with either.
- 3D comes late on purpose: every gap except isolated gravity can be proven in 1D/2D, where tests are cheap.
- THINC interface sharpening is optional. Decide after slice 9, from measured interface diffusion.

## Open decisions
- **3D and GPU:** `AGENTS.md` defers both. Slice 9 needs the 3D deferral lifted; GPU can wait until slice 12.
- **Retry scope:** the suggestion is to reject the whole synchronized step, not one level at a time: simpler, and all this problem needs.
- **Self-gravity timing:** the suggestion is one solve per step. Kicks leave density unchanged, but reflux and regridding do not, so slice 8 must check that it is enough.
- **Needed from the benchmark's authors:** confirmation that the benchmark used the same tables as GIZMO's test suite, and its initial conditions. Without them the result is only a Figure 17 analogue.

## Risks
- The open stack is five PRs deep. Each new slice on top makes review and rebasing harder.
- Forced thermal equilibrium in mixed cells may heat contacts between real materials. If slice 7 shows this, stop and evolve volume fractions instead.
- HLLC can grow carbuncles where strong shocks follow the grid in 2D and 3D. Nothing detects them yet.
- Every slice changes the build identity, so checkpoints do not survive between slices. They also cannot be restarted with different materials.
