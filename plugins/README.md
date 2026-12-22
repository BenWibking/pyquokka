# Prototype plugins — not style references

None of these agent-written plugins is a canonical example of how to use
`pyquokka/source/v1`:

- Physics operators: `advection_upwind.cpp`, `hydro_euler.cpp`,
  `hydro_material.cpp`, `hydro_material_mixture.cpp`
- Integrators: `integrator_forward_euler.cpp`, `integrator_ssprk2.cpp`
- Diagnostic: `diagnostic_conserved_mass.cpp`

Before adapting one, read [the known pitfalls](../RISKS.md) and the
[plugin authoring guide](../docs/plugin-authoring.md). A domain expert must
approve a reference implementation before it is listed as such in that
guide and in [AGENTS.md](../AGENTS.md).
