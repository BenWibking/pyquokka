from __future__ import annotations

from pathlib import Path

import pytest
import pyquokka as qk

from pyquokka.components import ComponentCatalog, build_identity


def test_euler_hllc_declares_separate_conserved_fields() -> None:
    contract = ComponentCatalog().resolve(
        "org.pyquokka.hydro:euler_hllc"
    ).contract
    assert contract.exposed_fields.keys() == {
        "density",
        "momentum",
        "total_energy",
    }
    assert [field.components for field in contract.fields] == [1, 3, 1]
    task = contract.tasks[0]
    assert task.id == "EulerHllcFlux"
    assert task.footprint == (-2, 2)
    assert len(task.reads) == 3
    assert len(task.flux_contributions) == 3
    assert not task.source_contributions


@pytest.mark.amrex
def test_uniform_euler_state_is_preserved(tmp_path: Path) -> None:
    dimension = int(build_identity()["dimension"])
    cells = (32,) * dimension
    lower = (0.0,) * dimension
    upper = (1.0,) * dimension
    periodic = (True,) * dimension
    simulation = qk.Simulation(
        dimension=dimension,
        domain=qk.Domain(
            cells=cells,
            lower=lower,
            upper=upper,
            periodic=periodic,
        ),
        amr=qk.AMR(
            max_level=0,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=16,
        ),
        output_directory=tmp_path,
    )
    gamma = 1.4
    density_value = 2.0
    velocity = (0.25, -0.125, 0.0625)
    pressure = 1.0
    momentum_value = tuple(density_value * value for value in velocity)
    total_energy_value = pressure / (gamma - 1.0) + 0.5 * density_value * sum(
        value * value for value in velocity
    )
    hydro = simulation.add(
        "org.pyquokka.hydro:euler_hllc", gamma=gamma, cfl=0.4
    )
    simulation.set_integrator(
        "org.pyquokka.integrator:ssprk2"
    )
    density_diagnostic = simulation.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass",
        field=hydro.density,
        every=1,
    )
    energy_diagnostic = simulation.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass",
        field=hydro.total_energy,
        every=1,
    )

    @simulation.initial_condition(hydro.density)
    def initialize_density(ctx):
        for block in ctx.blocks():
            block.array[...] = density_value

    @simulation.initial_condition(hydro.momentum)
    def initialize_momentum(ctx):
        for block in ctx.blocks():
            block.array[...] = momentum_value

    @simulation.initial_condition(hydro.total_energy)
    def initialize_energy(ctx):
        for block in ctx.blocks():
            block.array[...] = total_energy_value

    result = simulation.run(stop_time=0.02)
    by_instance: dict[str, list[dict[str, object]]] = {}
    for record in result.diagnostics:
        by_instance.setdefault(str(record["instance_id"]), []).append(record)
    for diagnostic in (density_diagnostic, energy_diagnostic):
        records = by_instance[diagnostic.instance_id]
        assert records[-1]["values"]["relative_mass_error"] < 1.0e-14
    assert result.final_time == pytest.approx(0.02)
    assert result.coarse_steps > 0


@pytest.mark.amrex
def test_euler_density_is_conserved_across_amr_interface(tmp_path: Path) -> None:
    dimension = int(build_identity()["dimension"])
    simulation = qk.Simulation(
        dimension=dimension,
        domain=qk.Domain(
            cells=(32,) * dimension,
            lower=(0.0,) * dimension,
            upper=(1.0,) * dimension,
            periodic=(True,) * dimension,
        ),
        amr=qk.AMR(
            max_level=1,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=16,
        ),
        output_directory=tmp_path,
    )
    gamma = 1.4
    pressure = 1.0
    velocity = (0.2, 0.1, 0.0)
    density_amplitude = 0.1
    hydro = simulation.add(
        "org.pyquokka.hydro:euler_hllc", gamma=gamma, cfl=0.35
    )
    simulation.set_integrator(
        "org.pyquokka.integrator:ssprk2"
    )
    mass = simulation.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass",
        field=hydro.density,
        every=1,
    )

    @simulation.initial_condition(hydro.density)
    def initialize_density(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            block.array[...] = 1.0 + density_amplitude * ctx.xp.sin(
                2.0 * ctx.xp.pi * x
            )

    @simulation.initial_condition(hydro.momentum)
    def initialize_momentum(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")[..., 0]
            density = 1.0 + density_amplitude * ctx.xp.sin(
                2.0 * ctx.xp.pi * x
            )
            block.array[...] = 0.0
            for component, value in enumerate(velocity):
                block.array[..., component] = density * value

    @simulation.initial_condition(hydro.total_energy)
    def initialize_energy(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            density = 1.0 + density_amplitude * ctx.xp.sin(
                2.0 * ctx.xp.pi * x
            )
            kinetic = 0.5 * density * sum(value * value for value in velocity)
            block.array[...] = pressure / (gamma - 1.0) + kinetic

    @simulation.refinement_policy
    def fixed_refinement(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            mask = (x >= 0.25) & (x < 0.75)
            for axis in ("x", "y")[1:dimension]:
                coordinate = block.cell_centers(axis)
                mask = mask & (coordinate >= 0.25) & (coordinate < 0.75)
            block.tag_where(mask)

    result = simulation.run(stop_time=0.03)
    records = [
        record
        for record in result.diagnostics
        if record["instance_id"] == mass.instance_id
    ]
    assert records[-1]["values"]["relative_mass_error"] < 1.0e-13


@pytest.mark.amrex
def test_euler_hllc_rejects_nonperiodic_domain(tmp_path: Path) -> None:
    from .test_fatal_errors import run_failure_case

    dimension = int(build_identity()["dimension"])
    run_failure_case(
        tmp_path, "nonperiodic", "periodic boundaries", extra_args=(str(dimension),)
    )


@pytest.mark.amrex
def test_stock_operators_pass_contract_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dimension = int(build_identity()["dimension"])
    cells = tuple(16 for _ in range(dimension))
    velocity = (1.0,) if dimension == 1 else (1.0, 0.5)

    def run_advection(output_dir: Path) -> list[str]:
        sim = qk.Simulation(
            dimension=dimension,
            domain=qk.Domain(
                cells=cells,
                lower=tuple(0.0 for _ in range(dimension)),
                upper=tuple(1.0 for _ in range(dimension)),
                periodic=tuple(True for _ in range(dimension)),
            ),
            amr=qk.AMR(
                max_level=1,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=8,
            ),
            output_directory=output_dir,
        )
        advection = sim.add(
            "org.pyquokka.advection:upwind", velocity=velocity, cfl=0.5
        )
        sim.set_integrator("org.pyquokka.integrator:ssprk2")

        @sim.initial_condition(advection.scalar)
        def init_scalar(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                block.array[...] = 1.0 + 0.2 * ctx.xp.sin(2.0 * ctx.xp.pi * x)

        @sim.refinement_policy
        def refine_center(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                mask = (x >= 0.25) & (x < 0.75)
                for axis in ("x", "y")[1:dimension]:
                    coordinate = block.cell_centers(axis)
                    mask = mask & (coordinate >= 0.25) & (coordinate < 0.75)
                block.tag_where(mask)

        res = sim.run(stop_time=0.05)
        return [level.fingerprint for level in res.state.levels]

    def run_hydro(output_dir: Path) -> list[str]:
        gamma = 1.4
        sim = qk.Simulation(
            dimension=dimension,
            domain=qk.Domain(
                cells=cells,
                lower=tuple(0.0 for _ in range(dimension)),
                upper=tuple(1.0 for _ in range(dimension)),
                periodic=tuple(True for _ in range(dimension)),
            ),
            amr=qk.AMR(
                max_level=1,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=8,
            ),
            output_directory=output_dir,
        )
        hydro = sim.add("org.pyquokka.hydro:euler_hllc", gamma=gamma, cfl=0.4)
        sim.set_integrator("org.pyquokka.integrator:ssprk2")

        @sim.initial_condition(hydro.density)
        def init_rho(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                block.array[...] = 1.0 + 0.1 * ctx.xp.sin(2.0 * ctx.xp.pi * x)

        @sim.initial_condition(hydro.momentum)
        def init_mom(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")[..., 0]
                rho = 1.0 + 0.1 * ctx.xp.sin(2.0 * ctx.xp.pi * x)
                block.array[...] = 0.0
                block.array[..., 0] = rho * 0.4

        @sim.initial_condition(hydro.total_energy)
        def init_energy(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                rho = 1.0 + 0.1 * ctx.xp.sin(2.0 * ctx.xp.pi * x)
                block.array[...] = 1.0 / (gamma - 1.0) + 0.5 * rho * 0.16

        @sim.refinement_policy
        def refine_center(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                mask = (x >= 0.25) & (x < 0.75)
                for axis in ("x", "y")[1:dimension]:
                    coordinate = block.cell_centers(axis)
                    mask = mask & (coordinate >= 0.25) & (coordinate < 0.75)
                block.tag_where(mask)

        res = sim.run(stop_time=0.03)
        return [level.fingerprint for level in res.state.levels]

    monkeypatch.setenv("PYQUOKKA_AUDIT_CONTRACTS", "0")
    adv_plain = run_advection(tmp_path / "adv_plain")
    hydro_plain = run_hydro(tmp_path / "hydro_plain")

    monkeypatch.setenv("PYQUOKKA_AUDIT_CONTRACTS", "1")
    adv_audited = run_advection(tmp_path / "adv_audited")
    hydro_audited = run_hydro(tmp_path / "hydro_audited")

    assert adv_audited == adv_plain
    assert hydro_audited == hydro_plain
