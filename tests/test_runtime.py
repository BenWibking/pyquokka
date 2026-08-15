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


def test_single_level_one_period_is_first_order(tmp_path: Path) -> None:
    errors = []
    for cells in (64, 128):
        simulation = make_simulation(tmp_path / str(cells), cells=cells, max_level=0)
        result = simulation.run(stop_time=1.0)
        errors.append(result.reference_l1_error)
        assert result.diagnostics[-1]["relative_mass_error"] < 1.0e-14
    assert errors[0] < 0.01
    assert 1.7 < errors[0] / errors[1] < 2.3
