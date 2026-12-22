# Built-in components

PyQuokka ships with a small set of compiled C++ source components in both the
1D and 2D CPU double-precision backends. You can list and inspect the components
compiled into your active installation at any time:

```bash
pyquokka components list --dimension 1
pyquokka components list --dimension 2
pyquokka components inspect org.pyquokka.hydro:euler_hllc --dimension 2
```

## Physics operators

### `org.pyquokka.advection:upwind`

First-order upwind scalar advection contributing a conservative face-centered
Transport Flux.

- **Supported dimensions:** 1D, 2D (CPU).
- **Stencil footprint:** `[-1, 1]` (1 ghost cell).
- **Exposed Fields:**

  | Handle attribute | Semantic Type ID | Components | Role |
  | --- | --- | --- | --- |
  | `.scalar` | `org.pyquokka.test.advected_scalar.cell_average@1` | 1 | Conserved, checkpointed cell average |

- **Parameters:**

  | Parameter | Type | Default | Steerable? | Notes |
  | --- | --- | --- | --- | --- |
  | `velocity` | real vector (`dimension`) | `(1.0,)` in 1D; `(1.0, 0.0)` in 2D | No | Constant advection velocity along each axis |
  | `cfl` | real | `0.8` | Yes (`AFTER_COARSE_STEP`) | Must lie in `(0, 1]` |

- **Example:**
  [`examples/advection_amr.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/advection_amr.py)

---

### `org.pyquokka.hydro:euler_hllc`

Quokka-derived ideal gamma-law Euler hydrodynamics operator using
primitive-variable piecewise-linear (PLM) reconstruction with Quokka's default
Sweby limiter and an HLLC Riemann solver. Contributes conservative face-centered
Transport Fluxes for mass, momentum, and total energy.

- **Supported dimensions:** 1D, 2D (CPU).
- **Stencil footprint:** `[-2, 2]` (2 ghost cells).
- **Exposed Fields:**

  | Handle attribute | Semantic Type ID | Components | Role |
  | --- | --- | --- | --- |
  | `.density` | `org.pyquokka.hydro.mass_density.cell_average@1` | 1 | Conserved, checkpointed mass density |
  | `.momentum` | `org.pyquokka.hydro.momentum_density.cell_average@1` | **3** | Conserved, checkpointed 3-component momentum density (all 3 components are stored even in 1D and 2D) |
  | `.total_energy` | `org.pyquokka.hydro.total_energy_density.cell_average@1` | 1 | Conserved, checkpointed total energy density |

- **Parameters:**

  | Parameter | Type | Default | Steerable? | Notes |
  | --- | --- | --- | --- | --- |
  | `gamma` | real | `5.0 / 3.0` | No | Adiabatic index (`gamma > 1`) |
  | `cfl` | real | `0.4` | Yes (`AFTER_COARSE_STEP`) | Must lie in `(0, 1]` |

- **Current limitations:** Intentionally does not yet
  include Quokka's PPM reconstruction, dual-energy formalism, first-order flux
  correction (FOFC), timestep retry, passive scalars, physical boundary
  conditions, MHD, dust, or radiation coupling.
- **Examples:**
  [`examples/hydro_acoustic.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/hydro_acoustic.py)
  (1D),
  [`examples/hydro_richtmeyer_meshkov.py`](https://github.com/BenWibking/pyquokka/blob/main/examples/hydro_richtmeyer_meshkov.py)
  (2D). Recommended with `org.pyquokka.integrator:ssprk2`.

---

### `org.pyquokka.hydro.material:stiffened_gas`

Energy-based Euler hydrodynamics for one stiffened gas,
`P = (gamma - 1) rho (e - q) - gamma P_inf`. It reconstructs density, velocity
and specific energy with PLM (Sweby limiter), evaluates the equation of state at
each face, and uses the two-wave HLLE flux. Apart from that flux, it is ported
from Quokka's material EOS path.

`org.pyquokka.hydro.material:stiffened_gas_llf` is the same operator with the
local Lax-Friedrichs (LLF) flux, which smears shocks more. Use it to compare with
Quokka's material EOS runs.

`org.pyquokka.hydro.material:stiffened_gas_hllc` is the same operator with the HLLC
flux. It keeps contacts and shear layers at rest sharp, but adds less dissipation,
so strong shocks are more likely to stop the run, and shocks along the grid can grow
carbuncles in 2D.

- **Supported dimensions:** 1D, 2D (CPU).
- **Stencil footprint:** `[-2, 2]` (2 ghost cells).
- **Exposed Fields:** `.density`, `.momentum` and `.total_energy`, with the same
  Semantic Types as `euler_hllc`.
- **Parameters:**

  | Parameter | Type | Default | Steerable? | Notes |
  | --- | --- | --- | --- | --- |
  | `gamma` | real | `5.0 / 3.0` | No | `gamma > 1` |
  | `stiffening_pressure` | real | `0.0` | No | `P_inf >= 0`; `0` is an ideal gas |
  | `energy_offset` | real | `0.0` | No | Energy zero `q`; may be negative |
  | `cfl` | real | `0.4` | Yes (`AFTER_COARSE_STEP`) | Must lie in `(0, 1 / dimension]` |

- **Valid states:** `rho > 0` and `rho (e - q) > P_inf`. Pressure and energy may
  be negative. A cell or reconstructed face outside this domain stops the run;
  nothing is floored.
- **Current limitations:** One material. Strong shocks and rarefactions into
  near-vacuum can stop the run, because limiting density and energy separately
  can leave the valid domain and there is no first-order
  fallback. HLLE and LLF both smear contacts, even at rest; HLLC does not.

### `org.pyquokka.hydro.material_mixture:stiffened_gas`

Euler hydrodynamics for any number of stiffened gases that share one velocity,
pressure and temperature in each cell. The number of materials is the length of
the parameter lists in the case file; changing it needs no rebuild. It uses the HLLE
flux; `org.pyquokka.hydro.material_mixture:stiffened_gas_llf` is the same operator
with LLF, and `org.pyquokka.hydro.material_mixture:stiffened_gas_hllc` with HLLC.

```python
hydro = simulation.add(
    "org.pyquokka.hydro.material_mixture:stiffened_gas",
    gamma=[1.4, 4.4],
    stiffening_pressure=[0.0, 6.0],
    energy_offset=[0.0, -20.0],
    specific_heat=[2.0, 0.7],
)
```

- **Supported dimensions:** 1D, 2D (CPU).
- **Stencil footprint:** `[-2, 2]` (2 ghost cells).
- **Exposed Fields:** `.partial_densities` (one component per material, in list
  order: mass of that material per total cell volume), `.momentum` and
  `.total_energy`. There is no separate bulk density; it is the sum. With one
  material, `.partial_densities` is a scalar Field.
- **Parameters:** `gamma`, `stiffening_pressure`, `energy_offset` and
  `specific_heat` are lists of equal, nonzero length and are not steerable.
  `specific_heat` (at constant volume, positive) sets how materials share heat.
  `cfl` is as above.
- **Valid states:** every partial density is non-negative, their sum is
  positive, and the thermal energy per volume exceeds the smallest
  `stiffening_pressure` among the materials present. Anything else stops the
  run; nothing is floored.
- **Guarantees:** each material's mass is conserved to roundoff, and a contact
  between two materials at equal pressure, temperature and velocity stays so to
  roundoff.
- **Current limitations:** Those of the single-material operator. In addition,
  materials in one cell share a temperature at once, so a moving contact between
  materials at different temperatures is heated artificially; a pure cell of a
  stiff material beside a softer one can leave the valid domain; and where three
  or more materials meet, pressure is uniform only to truncation error. A
  checkpoint can be restarted only with the same materials in the same order.

### `org.pyquokka.gravity:constant`

Constant gravitational acceleration for a hydro operator. It acts for half a step before
the Runge-Kutta stages and half a step after them. Each half changes the momentum by
`rho g dt / 2` and the total energy by the resulting change in kinetic energy, so gravity
never heats or cools the gas. Total energy does not include gravitational energy. Use `org.pyquokka.gravity:constant` with operators that have a
`.density`, and `org.pyquokka.gravity:constant_material_mixture` with
`org.pyquokka.hydro.material_mixture` operators.

```python
simulation.add("org.pyquokka.gravity:constant", acceleration=(0.0, -9.8))
```

- **Supported dimensions:** 1D, 2D (CPU).
- **Exposed Fields:** none. The hydro operator owns the Fields.
- **Parameters:**

  | Parameter | Type | Default | Steerable? | Notes |
  | --- | --- | --- | --- | --- |
  | `acceleration` | real vector (`dimension`) | `0` | No | Any finite value |
  | `cfl` | real | `0.1` | Yes (`AFTER_COARSE_STEP`) | Limits the step to `sqrt(cfl dx / abs(g))`; must lie in `(0, 1]` |

- **Current limitations:** A column at rest is held only to truncation error. Beside
  a wall the error is first order: the gas there is first pushed to about
  `g dx / (2 c)`. The Boundary Ledger does not record the momentum and energy that
  gravity adds.

## Time integrators

Both stock integrators advance any compatible set of Method-of-Lines physics
operators using bounded ratio-2 AMR subcycling (`max_level` 0–20) with reflux
before average-down and synchronized diagnostics, steering, and checkpointing.
Neither integrator takes parameters.

| Component ID | Order | Method | Notes |
| --- | --- | --- | --- |
| `org.pyquokka.integrator:subcycled_forward_euler` | 1st | Explicit Forward Euler | Good match for first-order `advection:upwind` |
| `org.pyquokka.integrator:ssprk2` | 2nd | Strong Stability Preserving RK2 (Heun / Shu–Osher) | Recommended for PLM `hydro:euler_hllc` |

## Diagnostics

### `org.pyquokka.diagnostic:conserved_mass`

Computes the composite hierarchy-wide volume integral of a scalar Field across
all uncovered cells (using AMR coverage masks so coarse cells covered by fine
levels are not double-counted) and tracks the relative drift from the initial
baseline. Baseline state persists across checkpoint/restart.

- **Parameters:**

  | Parameter | Type | Default | Steerable? | Notes |
  | --- | --- | --- | --- | --- |
  | `field` | `FieldRef` (scalar Field) | *(required)* | No | Target scalar Field (for example, `advection.scalar` or `hydro.density`) |
  | `every` | integer | `1` | Yes (`AFTER_COARSE_STEP` via `SetDiagnosticInterval` or `SetParameter`) | Must be a positive integer |

- **Emitted quantities:**
  - `mass`: composite volume integral of `field` over the domain.
  - `outflow`: net amount of `field` that has left through the domain boundaries
    since the start of the run. Zero on a periodic domain.
  - `relative_mass_error`: relative drift of `mass + outflow` from the step-0
    baseline (`|mass + outflow - baseline| / |baseline|`, or the absolute
    difference if `baseline == 0`). Gas that leaves is not an error.
