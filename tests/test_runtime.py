# ABOUTME: End-to-end tests for runs, steering, checkpoints, and convergence.
# ABOUTME: Also validates the typed native execution host protocol contract.
from __future__ import annotations

import json
from pathlib import Path

import pytest
import pyquokka as qk

from pyquokka.checkpoint import checkpoint_identity, load_checkpoint, verify_checkpoint
from pyquokka.errors import CheckpointMismatchError

from .helpers import make_simulation


def test_two_level_subcycling_reflux_steering_and_restart(tmp_path: Path) -> None:
    uninterrupted = make_simulation(tmp_path / "uninterrupted", steering=True)
    result = uninterrupted.run(stop_time=0.1)
    assert result.final_time == pytest.approx(0.1)
    initial_mass = result.diagnostics[0]["values"]["mass"]
    final_mass = result.diagnostics[-1]["values"]["mass"]
    assert abs(final_mass - initial_mass) / abs(initial_mass) < 1.0e-14
    assert result.diagnostics[-1]["values"]["relative_mass_error"] < 1.0e-14
    assert result.dt_history[3] == pytest.approx(result.dt_history[0] / 2.0)
    assert [event["command"] for event in result.steering_log] == [
        "SetParameter",
        "SetDiagnosticInterval",
        "RequestCheckpoint",
    ]
    assert len(result.checkpoints) == 1
    assert (tmp_path / "uninterrupted" / "diagnostics.jsonl").is_file()
    assert not (tmp_path / "uninterrupted" / "conserved_mass.jsonl").exists()

    restarted = make_simulation(tmp_path / "restarted", steering=True)
    restart_result = restarted.run(stop_time=0.1, restart=result.checkpoints[0])
    assert restart_result.state == result.state
    assert restart_result.diagnostics == result.diagnostics
    assert not list(result.checkpoints[0].rglob("*.npy"))
    assert (result.checkpoints[0] / "Level_0" / "CellState_old_H").is_file()
    assert (result.checkpoints[0] / "Level_1" / "CellState_old_H").is_file()
    inspected = load_checkpoint(
        result.checkpoints[0], simulation=uninterrupted, compiled=uninterrupted.compile()
    )
    assert inspected["header"]["schema"] == 5
    assert inspected["fine_bounds"] == (16, 48)
    assert inspected["diagnostics"][0] == result.diagnostics[0]


def test_checkpoint_metadata_is_strictly_typed_and_unicode_safe(
    tmp_path: Path,
) -> None:
    from pyquokka import _native

    simulation = make_simulation(tmp_path / "run", steering=True)
    checkpoint = simulation.run(stop_time=0.06).checkpoints[0]
    compiled = simulation.compile()
    manifest, plan = checkpoint_identity(simulation, compiled)
    manifest["note"] = "Δ🚀"
    (checkpoint / "SoftwareManifest.json").write_text(
        json.dumps(manifest, ensure_ascii=True), encoding="utf-8"
    )
    record = _native.inspect_checkpoint(str(checkpoint), manifest, plan)
    assert record["software_manifest"]["note"] == "Δ🚀"
    assert isinstance(record["header"], dict)
    assert isinstance(record["diagnostic_state"], dict)
    assert isinstance(record["steering_log"], list)

    header_path = checkpoint / "Header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["schema"] = "5"
    header_path.write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(
        _native.NativeCheckpointMismatchError,
        match="schema must be an integer.*field data were not read",
    ):
        _native.inspect_checkpoint(str(checkpoint), manifest, plan)


def test_checkpoint_build_identity_mismatch_is_rejected_before_state_read(
    tmp_path: Path,
) -> None:
    simulation = make_simulation(tmp_path / "run", steering=True)
    result = simulation.run(stop_time=0.06)
    checkpoint = result.checkpoints[0]
    manifest_path = checkpoint / "SoftwareManifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["build_id"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError, match="field data were not read"):
        verify_checkpoint(
            checkpoint, simulation=simulation, compiled=simulation.compile()
        )


def test_checkpoint_hierarchy_mismatch_is_rejected_before_state_read(
    tmp_path: Path,
) -> None:
    simulation = make_simulation(tmp_path / "source", steering=True)
    checkpoint = simulation.run(stop_time=0.06).checkpoints[0]
    metadata_path = checkpoint / "Level_1" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["coarse_bounds"][0] += 1
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    restarted = make_simulation(tmp_path / "restarted", steering=True)
    with pytest.raises(CheckpointMismatchError, match="field data were not read"):
        restarted.run(stop_time=0.1, restart=checkpoint)


def test_existing_checkpoint_is_not_overwritten(tmp_path: Path) -> None:
    output = tmp_path / "run"
    make_simulation(output, steering=True).run(stop_time=0.06)
    with pytest.raises(FileExistsError, match="checkpoint already exists"):
        make_simulation(output, steering=True).run(stop_time=0.06)


def test_two_sequential_runs_share_one_process(tmp_path: Path) -> None:
    # Each run finalizes its AMReX environment; MPI must stay alive so the
    # second run can re-initialize AMReX in the same process.
    first = make_simulation(tmp_path / "first").run(stop_time=0.02)
    second = make_simulation(tmp_path / "second").run(stop_time=0.02)
    assert first.final_time == pytest.approx(0.02)
    assert second.final_time == pytest.approx(0.02)


def test_native_run_session_applies_stop_command(tmp_path: Path) -> None:
    simulation = make_simulation(tmp_path / "stopped", steering=False)

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def stop_after_two_steps(status):
        return [qk.RequestStop()] if status.coarse_step == 2 else []

    result = simulation.run(stop_time=0.1)
    assert result.coarse_steps == 2
    assert result.final_time < 0.1
    assert [event["command"] for event in result.steering_log] == ["RequestStop"]


def test_native_surface_exposes_run_session_not_execution_host(tmp_path: Path) -> None:
    from pyquokka import _native

    make_simulation(tmp_path, max_level=0).compile()
    assert hasattr(_native, "RunSession")
    assert not hasattr(_native, "ExecutionHost")


def test_run_result_has_no_problem_specific_reference_error(tmp_path: Path) -> None:
    result = make_simulation(tmp_path, max_level=0).run(stop_time=0.01)

    assert not hasattr(result, "reference_l1_error")
    assert all("mass" not in record for record in result.diagnostics)
    assert all("relative_mass_error" not in record for record in result.diagnostics)
