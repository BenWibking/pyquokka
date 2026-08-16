# ABOUTME: End-to-end tests for runs, steering, checkpoints, and convergence.
# ABOUTME: Also validates the typed native execution host protocol contract.
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyquokka.checkpoint import verify_checkpoint
from pyquokka.errors import CheckpointMismatchError

from .helpers import make_simulation


def test_two_level_subcycling_reflux_steering_and_restart(tmp_path: Path) -> None:
    uninterrupted = make_simulation(tmp_path / "uninterrupted", steering=True)
    result = uninterrupted.run(stop_time=0.1)
    assert result.final_time == pytest.approx(0.1)
    assert result.diagnostics[-1]["relative_mass_error"] < 1.0e-14
    assert result.dt_history[3] == pytest.approx(result.dt_history[0] / 2.0)
    assert [event["command"] for event in result.steering_log] == [
        "SetParameter",
        "SetDiagnosticInterval",
        "RequestCheckpoint",
    ]
    assert len(result.checkpoints) == 1

    restarted = make_simulation(tmp_path / "restarted", steering=True)
    restart_result = restarted.run(stop_time=0.1, restart=result.checkpoints[0])
    assert restart_result.state == result.state
    assert restart_result.diagnostics == result.diagnostics
    assert not list(result.checkpoints[0].rglob("*.npy"))
    assert (result.checkpoints[0] / "Level_0" / "CellState_old_H").is_file()
    assert (result.checkpoints[0] / "Level_1" / "CellState_old_H").is_file()


def test_checkpoint_plugin_hash_mismatch_is_rejected_before_state_read(
    tmp_path: Path,
) -> None:
    simulation = make_simulation(tmp_path / "run", steering=True)
    result = simulation.run(stop_time=0.06)
    checkpoint = result.checkpoints[0]
    manifest_path = checkpoint / "SoftwareManifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["plugins"][0]["dso_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError, match="field data were not read"):
        verify_checkpoint(
            checkpoint, simulation=simulation, compiled=simulation.compile()
        )


def test_native_execution_host_validates_protocol_arguments(tmp_path: Path) -> None:
    from pyquokka import _native

    compiled = make_simulation(tmp_path, max_level=0).compile()

    def make_host(**overrides):
        arguments = {
            "plan": compiled.execution_plan,
            "state_old": {},
            "state_new": {},
            "face_flux": {},
            "flux_register": None,
            "geometries": [object()],
            "periodicities": [object()],
            "coarse_dx": 1.0 / 64,
            "ratio": 2,
            "operator_api": 1,
            "operator_parameters": {"velocity": (1.0,), "cfl": 0.8},
            "diagnostic_parameters": {"every": 1},
            "dt_history": [],
            "record_diagnostic": lambda **kwargs: None,
            "steering_commands": lambda status: [],
            "apply_command": lambda command, status: None,
            "checkpoint": lambda *args, **kwargs: None,
            "state_summary": lambda: None,
        }
        arguments.update(overrides)
        return _native.ExecutionHost(**arguments)

    host = make_host()
    assert host.checkpoint_requested is False
    assert host.stop_requested is False
    host.checkpoint_requested = True
    assert host.checkpoint_requested is True

    with pytest.raises(ValueError, match="component API"):
        make_host(operator_api=0)
    with pytest.raises(ValueError, match="coarse"):
        make_host(coarse_dx=0.0)
    with pytest.raises(ValueError, match="refinement ratio"):
        make_host(ratio=0)


def test_single_level_one_period_is_first_order(tmp_path: Path) -> None:
    errors = []
    for cells in (64, 128):
        simulation = make_simulation(tmp_path / str(cells), cells=cells, max_level=0)
        result = simulation.run(stop_time=1.0)
        errors.append(result.reference_l1_error)
        assert result.diagnostics[-1]["relative_mass_error"] < 1.0e-14
    assert errors[0] < 0.01
    assert 1.7 < errors[0] / errors[1] < 2.3
