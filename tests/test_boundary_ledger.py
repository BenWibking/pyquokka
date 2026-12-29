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
@ALL
def test_budgets_close(tmp_path: Path, operator, sides: str, levels: int) -> None:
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
    )

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def move(status):
        window[:] = [0.6, 1.0] if status.coarse_step % 6 >= 3 else [0.0, 0.4]
        return []

    result = simulation.run(stop_time=0.15)
    assert result.coarse_steps > 6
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


def test_ledger_survives_a_restart(tmp_path: Path) -> None:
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
    from .test_boundaries import THREE_MATERIALS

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
    assert energy.axis("x") == (energy.side("x", "lower"), energy.side("x", "upper"))
    assert not energy.array.flags.writeable
    with pytest.raises(ValueError, match="only available for family"):
        energy.member("gas")
    with pytest.raises(ValueError, match="axis must be"):
        energy.side("z", "upper")
    with pytest.raises(ValueError, match="side must be"):
        energy.side("x", "left")

    momentum = result.boundary_outflow[simulation.momentum]
    wall_impulse = momentum.side("x", "lower")
    assert wall_impulse.shape == (3,)
    assert not wall_impulse.flags.writeable
    assert wall_impulse[0] < 0.0
    assert wall_impulse[1] == 0.0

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
