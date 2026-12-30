# ABOUTME: Budgets of what leaves the domain through each side.
# ABOUTME: Checked against the change in the state itself and against exact fluxes.
"""Boundary ledger tests.

What is left in the domain plus what the ledger says has left must equal what was
there at the start, for every component. The two halves come from different
places: plotfiles and face fluxes. A fine face counted twice, a covered coarse
face, a missed substep, a wrong stage weight or a wrong area breaks the budget.
A budget cannot tell sides apart, so exact fluxes check each side.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pyquokka as qk
from pyquokka.errors import CheckpointMismatchError

from .test_boundaries import (
    ALL,
    DIMENSION,
    EULER,
    GAMMA,
    IDEAL_GAS,
    OUTFLOW,
    SCHEDULES,
    WALL,
    Flow,
    build,
    random_flow,
    refined,
    stack_components,
    testing,
)

pytestmark = pytest.mark.amrex


def outflow(simulation, result) -> np.ndarray:
    """(component, axis, side), in the order of ``stack_components``."""
    return np.concatenate(
        [
            result.boundary_outflow[field].array
            for field in (simulation.mass, simulation.momentum, simulation.energy)
        ]
    )


def integrals(path: Path, spacing: float):
    """Volume integral of each component, and of its magnitude."""
    # The coarse level holds averages of finer ones, so it covers the domain.
    state = stack_components(testing.read_plotfile(str(path)))[0]
    axes = tuple(range(1, DIMENSION + 1))
    volume = spacing**DIMENSION
    return state.sum(axes) * volume, np.abs(state).sum(axes) * volume


SIDES = {
    "open": [(OUTFLOW, OUTFLOW)] * DIMENSION,
    "walls": [(WALL, WALL)] * DIMENSION,
    "mixed": [(WALL, OUTFLOW), (OUTFLOW, WALL)][:DIMENSION],
    "half_periodic": ([(OUTFLOW, WALL), None])[:DIMENSION],
}


@pytest.mark.parametrize("levels", [0, 1, 2])
@pytest.mark.parametrize("sides", SIDES)
@SCHEDULES
@ALL
def test_budgets_close(
    tmp_path: Path, operator, sides: str, levels: int, subcycling: bool
) -> None:
    """Fine levels touch the boundary and move, so regridding is covered too."""
    cells = (32,) * DIMENSION
    spacing = 1.0 / 32
    window = [0.0, 0.4]
    simulation = build(
        tmp_path,
        operator,
        random_flow(5, cells),
        cells=cells,
        boundaries=SIDES[sides],
        spacing=spacing,
        tag=(lambda x, *_: (x > window[0]) & (x < window[1])) if levels else None,
        max_level=levels,
        regrid_interval=2 if levels else None,
        plot_interval=1,
        subcycling=subcycling,
    )

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def move(status):
        window[:] = [0.6, 1.0] if status.coarse_step % 6 >= 3 else [0.0, 0.4]
        return []

    result = simulation.run(stop_time=0.15)
    assert result.coarse_steps > 6
    assert (
        len(stack_components(testing.read_plotfile(str(result.plotfiles[0]))))
        == levels + 1
    )
    assert any(
        len(stack_components(testing.read_plotfile(str(path)))) == levels + 1
        for path in result.plotfiles[3:]
    )
    left = outflow(simulation, result)
    before, magnitude = integrals(result.plotfiles[0], spacing)
    after, _ = integrals(result.plotfiles[-1], spacing)
    # Impulses on opposite walls cancel in the sum, but not their rounding.
    scale = magnitude + np.abs(left).sum((1, 2))
    # Out-of-plane momentum is zero in no case here, so every scale is positive.
    assert np.all(scale > 0.0)
    assert np.all(np.abs(after + left.sum((1, 2)) - before) <= 1.0e-13 * scale)
    # Not a budget of nothing: the momentum always changes.
    assert np.abs(after - before)[-4] > 1.0e-6

    materials = len(before) - 4
    for axis, pair in enumerate(SIDES[sides]):
        for side in range(2):
            amounts = left[:, axis, side]
            if pair is None:
                assert np.all(amounts == 0.0)
            elif pair[side] is WALL:
                normal = materials + axis
                assert np.all(np.delete(amounts, normal) == 0.0)
                assert amounts[normal] * (2 * side - 1) > 0.0
            else:
                # Exactly zero if gas pushes inward there for the whole run.
                assert np.all(amounts[:materials] >= 0.0)
    if sides == "open":
        assert left[:materials].sum() > 0.0


@IDEAL_GAS
def test_each_side_matches_exact_fluxes(tmp_path: Path, operator) -> None:
    """Uniform supersonic flow out of the upper side, from a closed lower side."""
    density, speed, pressure, stop_time = 1.3, 3.0, 0.9, 0.05
    cells = (32,) + (8,) * (DIMENSION - 1)
    spacing = 1.0 / 32
    area = (8 * spacing) ** (DIMENSION - 1)
    velocity = np.zeros((3,) + cells)
    velocity[0], velocity[1] = speed, 0.5
    uniform = Flow(np.full(cells, density), velocity, np.full(cells, pressure))
    simulation = build(
        tmp_path,
        operator,
        lambda level: refined(uniform, 2**level),
        cells=cells,
        boundaries=[(WALL, OUTFLOW)] + [None] * (DIMENSION - 1),
        spacing=spacing,
        tag=lambda x, *_: x > 0.8,
    )
    left = outflow(simulation, simulation.run(stop_time=stop_time))
    energy = pressure / (GAMMA - 1.0) + 0.5 * density * (speed**2 + 0.25)
    flux = [
        density * speed,
        density * speed**2 + pressure,
        density * speed * 0.5,
        0.0,
        (energy + pressure) * speed,
    ]
    exact = np.array(flux) * stop_time * area
    # The wake of the closed side travels at u + c and has not arrived.
    assert left[:, 0, 1] == pytest.approx(exact, rel=1.0e-9, abs=1.0e-14)


@IDEAL_GAS
def test_a_wall_records_its_impulse(tmp_path: Path, operator) -> None:
    pressure, stop_time = 0.7, 0.2
    cells = (16,) * DIMENSION
    rest = Flow(np.full(cells, 1.1), np.zeros((3,) + cells), np.full(cells, pressure))
    simulation = build(
        tmp_path,
        operator,
        lambda level: refined(rest, 2**level),
        cells=cells,
        boundaries=[(WALL, WALL)] * DIMENSION,
        spacing=1.0 / 16,
        tag=lambda x, *_: x < 0.4,
    )
    left = outflow(simulation, simulation.run(stop_time=stop_time))
    for axis in range(DIMENSION):
        assert left[1 + axis, axis] == pytest.approx(
            [-pressure * stop_time, pressure * stop_time], rel=1.0e-12
        )


def test_conserved_mass_accounts_for_what_leaves(tmp_path: Path) -> None:
    cells = (32,) * DIMENSION
    simulation = build(
        tmp_path,
        EULER,
        random_flow(9, cells),
        cells=cells,
        boundaries=[(OUTFLOW, OUTFLOW)] * DIMENSION,
        spacing=1.0 / 32,
        tag=lambda x, *_: x < 0.4,
    )
    simulation.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass", field=simulation.mass, every=1
    )
    result = simulation.run(stop_time=0.2)
    first, last = (result.diagnostics[index]["values"] for index in (0, -1))
    assert first["outflow"] == 0.0
    assert last["mass"] < 0.99 * first["mass"]
    assert last["relative_mass_error"] < 1.0e-13
    assert last["outflow"] == pytest.approx(
        result.boundary_outflow[simulation.mass].total, rel=1.0e-14
    )


@SCHEDULES
def test_ledger_survives_a_restart(tmp_path: Path, subcycling: bool) -> None:
    """A restarted run ends with the same totals, bit for bit."""

    def case(directory: Path):
        cells = (32,) * DIMENSION
        simulation = build(
            directory,
            EULER,
            random_flow(4, cells),
            cells=cells,
            boundaries=[(WALL, OUTFLOW)] * DIMENSION,
            spacing=1.0 / 32,
            tag=lambda x, *_: x > 0.6,
            subcycling=subcycling,
        )
        simulation.add_diagnostic(
            "org.pyquokka.diagnostic:conserved_mass", field=simulation.mass, every=1
        )

        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def save(status):
            return [qk.RequestCheckpoint()] if status.coarse_step == 3 else []

        return simulation

    whole_simulation = case(tmp_path / "whole")
    whole = whole_simulation.run(stop_time=0.1)
    assert whole.coarse_steps > 5
    resumed_simulation = case(tmp_path / "resumed")
    resumed = resumed_simulation.run(stop_time=0.1, restart=whole.checkpoints[0])
    assert resumed.state == whole.state
    expected = outflow(whole_simulation, whole)
    assert np.any(expected != 0.0)
    assert np.array_equal(outflow(resumed_simulation, resumed), expected)
    assert resumed.diagnostics == whole.diagnostics
    assert resumed.boundary_outflow == whole.boundary_outflow


def test_boundary_outflow_named_api_and_family_members(tmp_path: Path) -> None:
    """ADR 0008 / ADR 0009: named axis/side/member access and read-only arrays."""
    from .test_boundaries import ONE_GAS, THREE_MATERIALS

    cells = (16,) * DIMENSION
    simulation = build(
        tmp_path,
        THREE_MATERIALS,
        random_flow(7, cells),
        cells=cells,
        boundaries=[(WALL, OUTFLOW)] * DIMENSION,
        spacing=1.0 / 16,
    )
    result = simulation.run(stop_time=0.05)

    energy = result.boundary_outflow[simulation.energy]
    assert isinstance(energy.total, float)
    assert isinstance(energy.side("x", "upper"), float)
    assert energy.side("x", "lower") == 0.0
    assert energy.axis("x").lower == energy.side("x", "lower")
    assert energy.axis("x").upper == energy.side("x", "upper")
    assert not energy.array.flags.writeable
    with pytest.raises(ValueError, match="only available for family"):
        energy.member("gas")
    with pytest.raises(ValueError, match="axis must be"):
        energy.side("z", "upper")
    with pytest.raises(ValueError, match="side must be"):
        energy.side("x", "left")
    with pytest.raises(TypeError, match="axis must be"):
        energy.side(0, "upper")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="side must be"):
        energy.side("x", 1)  # type: ignore[arg-type]

    momentum = result.boundary_outflow[simulation.momentum]
    wall_impulse = momentum.side("x", "lower")
    assert wall_impulse.shape == (3,)
    assert not wall_impulse.flags.writeable
    assert wall_impulse[0] < 0.0
    assert wall_impulse[1] == 0.0
    assert np.array_equal(momentum.axis("x").lower, wall_impulse)
    assert np.array_equal(momentum.axis("x").upper, momentum.side("x", "upper"))
    assert not momentum.axis("x").lower.flags.writeable

    masses = result.boundary_outflow[simulation.mass]
    assert masses.member_names == ("gas", "water", "ice")
    for name in masses.member_names:
        part = masses.member(name)
        assert isinstance(part.total, float)
        assert part.side("x", "lower") == 0.0
        assert part.side("x", "upper") >= 0.0
    assert sum(masses.member(n).total for n in masses.member_names) == pytest.approx(
        masses.total.sum(), rel=1.0e-14
    )
    with pytest.raises(KeyError):
        masses.member("unknown")

    # N = 1 Field Family keeps shape (1,) on total/side/axis and float on member().
    single = build(
        tmp_path / "single",
        ONE_GAS,
        random_flow(7, cells),
        cells=cells,
        boundaries=[(WALL, OUTFLOW)] * DIMENSION,
        spacing=1.0 / 16,
    )
    single_result = single.run(stop_time=0.05)
    single_masses = single_result.boundary_outflow[single.mass]
    assert len(single_masses.member_names) == 1
    assert isinstance(single_masses.total, np.ndarray) and single_masses.total.shape == (1,)
    assert not single_masses.total.flags.writeable
    assert isinstance(single_masses.side("x", "upper"), np.ndarray)
    assert single_masses.side("x", "upper").shape == (1,)
    member_name = single_masses.member_names[0]
    assert isinstance(single_masses.member(member_name).total, float)


def test_verify_checkpoint_rejects_wrong_boundary_outflow_length(
    tmp_path: Path,
) -> None:
    """CheckpointManager::inspect validates BoundaryOutflow.json length."""
    cells = (16,) * DIMENSION
    simulation = build(
        tmp_path / "run",
        EULER,
        random_flow(3, cells),
        cells=cells,
        boundaries=[(WALL, OUTFLOW)] * DIMENSION,
        spacing=1.0 / 16,
    )

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def save(status):
        return [qk.RequestCheckpoint()] if status.coarse_step == 1 else []

    result = simulation.run(stop_time=0.05)
    checkpoint = result.checkpoints[0]
    compiled = simulation.compile()
    qk.verify_checkpoint(checkpoint, simulation=simulation, compiled=compiled)

    outflow_file = checkpoint / "BoundaryOutflow.json"
    outflow_file.write_text(json.dumps([0.0]), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError, match="boundary outflow size mismatch"):
        qk.verify_checkpoint(checkpoint, simulation=simulation, compiled=compiled)

    outflow_file.write_text(json.dumps(["bad"] * (5 * 2 * DIMENSION)), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError):
        qk.verify_checkpoint(checkpoint, simulation=simulation, compiled=compiled)

    outflow_file.unlink()
    with pytest.raises(CheckpointMismatchError):
        qk.verify_checkpoint(checkpoint, simulation=simulation, compiled=compiled)


def test_verify_checkpoint_rejects_v5_schema_without_boundary_outflow(
    tmp_path: Path,
) -> None:
    """Pre-ledger v5 checkpoints (schema=5, no BoundaryOutflow.json) are rejected."""
    cells = (16,) * DIMENSION
    simulation = build(
        tmp_path / "run",
        EULER,
        random_flow(3, cells),
        cells=cells,
        boundaries=[(WALL, OUTFLOW)] * DIMENSION,
        spacing=1.0 / 16,
    )

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def save(status):
        return [qk.RequestCheckpoint()] if status.coarse_step == 1 else []

    result = simulation.run(stop_time=0.05)
    checkpoint = result.checkpoints[0]
    compiled = simulation.compile()

    header_file = checkpoint / "Header.json"
    header = json.loads(header_file.read_text(encoding="utf-8"))
    header["schema"] = 5
    header_file.write_text(json.dumps(header), encoding="utf-8")
    (checkpoint / "BoundaryOutflow.json").unlink()

    with pytest.raises(CheckpointMismatchError, match="unsupported checkpoint schema"):
        qk.verify_checkpoint(checkpoint, simulation=simulation, compiled=compiled)


@SCHEDULES
def test_forward_euler_boundary_budget_closes_with_amr(
    tmp_path: Path, subcycling: bool
) -> None:
    """Boundary ledger budget closes for single-stage Forward Euler."""
    cells = (32,) * DIMENSION
    spacing = 1.0 / 32
    boundaries = ((WALL, OUTFLOW),) * DIMENSION
    sim = qk.Simulation(
        dimension=DIMENSION,
        domain=qk.Domain(
            cells=cells,
            lower=(0.0,) * DIMENSION,
            upper=(1.0,) * DIMENSION,
            periodic=(False,) * DIMENSION,
            boundaries=boundaries,
        ),
        amr=qk.AMR(
            max_level=1,
            refinement_ratio=2,
            subcycling=subcycling,
            max_grid_size=16,
        ),
        output_directory=tmp_path,
        plot_interval=1,
    )
    hydro = sim.add("org.pyquokka.hydro:euler_hllc", gamma=GAMMA, cfl=0.2)
    sim.set_integrator("org.pyquokka.integrator:subcycled_forward_euler")

    @sim.initial_condition(hydro.density)
    def init_rho(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            block.array[...] = 1.2 + 0.2 * np.cos(2.0 * np.pi * x)

    @sim.initial_condition(hydro.momentum)
    def init_mom(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            block.array[...] = 0.0
            block.array[..., 0] = 0.5 * (1.2 + 0.2 * np.cos(2.0 * np.pi * x))

    @sim.initial_condition(hydro.total_energy)
    def init_e(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            rho = 1.2 + 0.2 * np.cos(2.0 * np.pi * x)
            block.array[...] = 1.5 / (GAMMA - 1.0) + 0.5 * rho * 0.25

    @sim.refinement_policy
    def refine(ctx):
        for block in ctx.blocks():
            mask = block.cell_centers("x") > 0.5
            if DIMENSION == 2:
                mask = mask & np.isfinite(block.cell_centers("y"))
            block.tag_where(mask)

    result = sim.run(stop_time=0.05)
    assert result.coarse_steps >= 3
    left = np.concatenate(
        [
            result.boundary_outflow[field].array
            for field in (hydro.density, hydro.momentum, hydro.total_energy)
        ]
    )
    before, magnitude = integrals(result.plotfiles[0], spacing)
    after, _ = integrals(result.plotfiles[-1], spacing)
    scale = magnitude + np.abs(left).sum((1, 2))
    assert np.all(np.abs(after + left.sum((1, 2)) - before) <= 1.0e-13 * scale)
    assert result.boundary_outflow[hydro.density].side("x", "upper") > 0.0


@pytest.mark.skipif(DIMENSION != 2, reason="non-square dx != dy is 2D-only")
def test_non_square_cells_record_exact_wall_impulses_and_budget(
    tmp_path: Path,
) -> None:
    """With dx != dy, x-faces integrate over dy and y-faces integrate over dx.

    Swapping dx and dy in face_area makes the x-wall impulse off by 2x and the
    y-wall impulse off by 0.5x.
    """
    cells = (16, 16)
    lx, ly = 1.0, 0.5
    dx, dy = lx / cells[0], ly / cells[1]
    pressure, density, stop_time = 0.7, 1.1, 0.1

    def make_nonsquare(directory: Path, boundaries, *, uniform: bool):
        sim = qk.Simulation(
            dimension=2,
            domain=qk.Domain(
                cells=cells,
                lower=(0.0, 0.0),
                upper=(lx, ly),
                periodic=(False, False),
                boundaries=boundaries,
            ),
            amr=qk.AMR(
                max_level=1,
                refinement_ratio=2,
                subcycling=True,
                max_grid_size=8,
            ),
            output_directory=directory,
            plot_interval=None if uniform else 1,
        )
        hydro = sim.add("org.pyquokka.hydro:euler_hllc", gamma=GAMMA, cfl=0.4)
        sim.set_integrator("org.pyquokka.integrator:ssprk2")

        # Piecewise-constant on coarse cells so L1 averages down to L0 exactly at t=0.
        base = random_flow(5, cells)(0)
        base_vel = base.velocity.copy()
        base_vel[0] = np.abs(base_vel[0]) + 0.5
        base_vel[1] = -(np.abs(base_vel[1]) + 0.5)
        base_mom = base.density * base_vel
        base_e = base.pressure / (GAMMA - 1.0) + 0.5 * base.density * (base_vel**2).sum(0)

        def coarse_index(block):
            ix = np.floor(np.ravel(block.cell_centers("x")) / dx).astype(int)
            iy = np.floor(np.ravel(block.cell_centers("y")) / dy).astype(int)
            return np.ix_(ix, iy)

        @sim.initial_condition(hydro.density)
        def init_rho(ctx):
            for block in ctx.blocks():
                if uniform:
                    block.array[...] = density
                else:
                    block.array[...] = base.density[coarse_index(block)]

        @sim.initial_condition(hydro.momentum)
        def init_mom(ctx):
            for block in ctx.blocks():
                block.array[...] = 0.0
                if not uniform:
                    where = coarse_index(block)
                    block.array[..., 0] = base_mom[0][where]
                    block.array[..., 1] = base_mom[1][where]
                    block.array[..., 2] = base_mom[2][where]

        @sim.initial_condition(hydro.total_energy)
        def init_e(ctx):
            for block in ctx.blocks():
                if uniform:
                    block.array[...] = pressure / (GAMMA - 1.0)
                else:
                    block.array[...] = base_e[coarse_index(block)]

        @sim.refinement_policy
        def refine(ctx):
            for block in ctx.blocks():
                mask = (block.cell_centers("x") < 0.4) & np.isfinite(
                    block.cell_centers("y")
                )
                block.tag_where(mask)

        return sim, hydro

    wall_sim, wall_hydro = make_nonsquare(
        tmp_path / "walls", ((WALL, WALL), (WALL, WALL)), uniform=True
    )
    wall_res = wall_sim.run(stop_time=stop_time)
    mom_out = wall_res.boundary_outflow[wall_hydro.momentum]
    assert mom_out.side("x", "lower")[0] == pytest.approx(
        -pressure * stop_time * ly, rel=1.0e-12
    )
    assert mom_out.side("x", "upper")[0] == pytest.approx(
        pressure * stop_time * ly, rel=1.0e-12
    )
    assert mom_out.side("y", "lower")[1] == pytest.approx(
        -pressure * stop_time * lx, rel=1.0e-12
    )
    assert mom_out.side("y", "upper")[1] == pytest.approx(
        pressure * stop_time * lx, rel=1.0e-12
    )

    open_sim, open_hydro = make_nonsquare(
        tmp_path / "open", ((WALL, OUTFLOW), (OUTFLOW, WALL)), uniform=False
    )
    open_res = open_sim.run(stop_time=0.05)
    left = np.concatenate(
        [
            open_res.boundary_outflow[field].array
            for field in (
                open_hydro.density,
                open_hydro.momentum,
                open_hydro.total_energy,
            )
        ]
    )
    before_state = stack_components(testing.read_plotfile(str(open_res.plotfiles[0])))[0]
    after_state = stack_components(testing.read_plotfile(str(open_res.plotfiles[-1])))[0]
    volume = dx * dy
    before = before_state.sum((1, 2)) * volume
    after = after_state.sum((1, 2)) * volume
    scale = np.abs(before_state).sum((1, 2)) * volume + np.abs(left).sum((1, 2))
    assert np.all(np.abs(after + left.sum((1, 2)) - before) <= 1.0e-13 * scale)
    assert open_res.boundary_outflow[open_hydro.density].side("x", "upper") > 0.0
    assert open_res.boundary_outflow[open_hydro.density].side("y", "lower") > 0.0


def test_field_boundary_outflow_validates_family_shape() -> None:
    from pyquokka.runtime import FieldBoundaryOutflow

    with pytest.raises(ValueError, match="family boundary outflow"):
        FieldBoundaryOutflow(
            np.zeros((2, 1, 2)),
            member_names=("a", "b", "c"),
            _member_components=1,
            _axis_names=("x",),
        )
    with pytest.raises(ValueError, match="family boundary outflow"):
        FieldBoundaryOutflow(
            np.zeros((2, 1, 2)),
            member_names=("a", "b"),
            _member_components=0,
            _axis_names=("x",),
        )
