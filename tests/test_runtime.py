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


@pytest.mark.parametrize("integrator", ["org.pyquokka.integrator:subcycled_forward_euler",
                                        "org.pyquokka.integrator:ssprk2"])
@pytest.mark.parametrize("max_level", [1, 2, 3])
def test_subcycling_reflux_steering_and_restart(tmp_path: Path, integrator: str,
                                              max_level: int) -> None:
    options = {"steering": True, "integrator": integrator, "max_level": max_level}
    uninterrupted = make_simulation(tmp_path / "uninterrupted", **options)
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

    restarted = make_simulation(tmp_path / "restarted", **options)
    restart_result = restarted.run(stop_time=0.1, restart=result.checkpoints[0])
    assert restart_result.state == result.state
    assert restart_result.diagnostics == result.diagnostics
    assert not list(result.checkpoints[0].rglob("*.npy"))
    for level in range(max_level + 1):
        assert (result.checkpoints[0] / f"Level_{level}" / "CellState_old_H").is_file()
    inspected = load_checkpoint(
        result.checkpoints[0], simulation=uninterrupted, compiled=uninterrupted.compile()
    )
    assert inspected["header"]["schema"] == 5
    if max_level == 1:
        assert inspected["fine_bounds"] == (16, 48)
    assert inspected["diagnostics"][0] == result.diagnostics[0]


@pytest.mark.parametrize("value", [0.0, 5.0e-324, 1.0e-310, 1.0e-300])
def test_restart_reads_tiny_values(tmp_path: Path, value: float) -> None:
    """libc++ cannot read a subnormal back from text, so none may be written as text.

    Counterexample: with AMReX's default header, which lists the extrema of each
    box, 1e-310 made the checkpoint unreadable on macOS.
    """

    def simulate(name: str):
        simulation = make_simulation(tmp_path / name, steering=True)
        field, _ = simulation._initial_conditions[0]

        def initialize(ctx):
            for block in ctx.blocks(include_ghosts=False):
                x = block.cell_centers("x")
                block.array[...] = ctx.xp.where(x < 0.4, value, 1.0)

        simulation._initial_conditions[0] = (field, initialize)
        return simulation

    result = simulate("whole").run(stop_time=0.1)
    (checkpoint,) = result.checkpoints
    restarted = simulate("restarted").run(stop_time=0.1, restart=checkpoint)
    assert restarted.state == result.state
    header = (checkpoint / "Level_0" / "CellState_old_H").read_text().splitlines()
    assert header[0] == "2"  # NoFabHeader_v1: no extrema


def test_checkpoint_metadata_is_strictly_typed_and_unicode_safe(
    tmp_path: Path,
) -> None:
    simulation = make_simulation(tmp_path / "run", steering=True)
    checkpoint = simulation.run(stop_time=0.06).checkpoints[0]
    compiled = simulation.compile()
    manifest, plan = checkpoint_identity(simulation, compiled)
    manifest["note"] = "Δ🚀"
    (checkpoint / "SoftwareManifest.json").write_text(
        json.dumps(manifest, ensure_ascii=True), encoding="utf-8"
    )
    record = compiled.backend.inspect_checkpoint(str(checkpoint), manifest, plan)
    assert record["software_manifest"]["note"] == "Δ🚀"
    assert isinstance(record["header"], dict)
    assert isinstance(record["diagnostic_state"], dict)
    assert isinstance(record["steering_log"], list)

    header_path = checkpoint / "Header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["schema"] = "5"
    header_path.write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(
        compiled.backend.NativeCheckpointMismatchError,
        match="schema must be an integer.*field data were not read",
    ):
        compiled.backend.inspect_checkpoint(str(checkpoint), manifest, plan)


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
    from .test_fatal_errors import run_failure_case

    run_failure_case(tmp_path, "restart_hierarchy", "field data were not read")


def test_existing_checkpoint_is_not_overwritten(tmp_path: Path) -> None:
    from .test_fatal_errors import run_failure_case

    run_failure_case(tmp_path, "checkpoint_collision", "checkpoint already exists")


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
    compiled = make_simulation(tmp_path, max_level=0).compile()
    assert hasattr(compiled.backend, "RunSession")
    assert not hasattr(compiled.backend, "ExecutionHost")


def test_run_result_has_no_problem_specific_reference_error(tmp_path: Path) -> None:
    result = make_simulation(tmp_path, max_level=0).run(stop_time=0.01)

    assert not hasattr(result, "reference_l1_error")
    assert all("mass" not in record for record in result.diagnostics)
    assert all("relative_mass_error" not in record for record in result.diagnostics)


@pytest.mark.parametrize("integrator", ["org.pyquokka.integrator:subcycled_forward_euler",
                                        "org.pyquokka.integrator:ssprk2"])
def test_diagnostic_batches_follow_regridded_layouts(tmp_path, integrator):
    from dataclasses import replace
    from pyquokka.simulation import ComponentHandle

    simulation = make_simulation(tmp_path, max_level=0, integrator=integrator)
    simulation.amr = replace(simulation.amr, max_level=1, regrid_interval=1)
    simulation.plot_interval = 1
    advection = ComponentHandle(simulation._component_specs[0])
    simulation.add_diagnostic("org.pyquokka.diagnostic:conserved_mass",
                              field=advection.scalar, every=1)
    region = [0.125, 0.375]

    @simulation.refinement_policy
    def moving_region(ctx):
        for block in ctx.blocks():
            x = block.cell_centers("x")
            block.tag_where((x >= region[0]) & (x < region[1]))

    @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def move_region(status):
        if status.coarse_step == 2:
            region[:] = [0.625, 0.875]
        return [qk.RequestCheckpoint()] if status.coarse_step in (1, 6) else []

    result = simulation.run(stop_time=0.08)
    assert len(result.checkpoints) == 2
    before, after = [load_checkpoint(path, simulation=simulation, compiled=simulation.compile())
                     for path in result.checkpoints]
    assert before["fine_bounds"] != after["fine_bounds"]
    assert len(result.plotfiles) == result.coarse_steps + 1
    for step, plotfile in enumerate(result.plotfiles):
        assert plotfile.name == f"plt{step:05d}"
        header = (plotfile / "Header").read_text().splitlines()
        assert header[0] == "HyperCLaw-V1.1"
        # After the variable names, geometry and domains comes the per-level
        # step count. The coarse count must describe the data before commit.
        variables = int(header[1])
        assert list(map(int, header[variables + 9].split())) == [step, 2 * step]
    for first, second in zip(result.diagnostics[::2], result.diagnostics[1::2]):
        assert first["coarse_step"] == second["coarse_step"]
        assert first["values"] == second["values"]
        assert first["values"]["relative_mass_error"] < 1.e-13


def test_restart_skips_initial_condition_and_tagging_callbacks(tmp_path: Path) -> None:
    allow_init = [True]
    simulation = make_simulation(tmp_path / "run", steering=True)
    field, orig_init = simulation._initial_conditions[0]
    orig_tag = simulation._refinement_policy

    def guarded_init(ctx):
        if not allow_init[0]:
            raise AssertionError("initial condition must not run on restart")
        orig_init(ctx)

    def guarded_tag(ctx):
        if not allow_init[0]:
            raise AssertionError("refinement policy must not run on restart")
        orig_tag(ctx)

    simulation._initial_conditions[0] = (field, guarded_init)
    simulation._refinement_policy = guarded_tag

    first = simulation.run(stop_time=0.06)
    checkpoint = first.checkpoints[0]
    manifest = json.loads((checkpoint / "SoftwareManifest.json").read_text(encoding="utf-8"))
    assert "pyamrex_version" not in manifest

    allow_init[0] = False
    simulation.output_directory = tmp_path / "restarted"
    restarted = simulation.run(stop_time=0.1, restart=checkpoint)
    assert restarted.final_time == pytest.approx(0.1)
    assert restarted.coarse_steps > first.coarse_steps


def test_runtime_does_not_import_pyamrex(tmp_path: Path) -> None:
    import subprocess
    import sys

    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from tests.helpers import make_simulation\n"
        f"result = make_simulation(Path({str(tmp_path)!r})).run(stop_time=0.02)\n"
        "assert result.coarse_steps >= 1\n"
        "assert 'amrex' not in sys.modules, sorted(m for m in sys.modules if 'amrex' in m)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_tag_mask_shape_mismatch_aborts(tmp_path: Path) -> None:
    from .test_fatal_errors import run_failure_case

    run_failure_case(
        tmp_path, "bad_tag_shape", "refinement block mask has an invalid shape"
    )


def test_coordinate_only_tagging_array_access_aborts(tmp_path: Path) -> None:
    from .test_fatal_errors import run_failure_case

    run_failure_case(
        tmp_path,
        "coordinate_tag_reads_array",
        "block.array is unavailable unless refinement_policy binds a field",
    )


def test_dynamic_regrid_restart_equivalence_and_mesh_epoch(tmp_path: Path) -> None:
    from dataclasses import replace
    from pyquokka.simulation import ComponentHandle

    def build_case(output_dir: Path, *, checkpoint_step: int | None):
        simulation = make_simulation(output_dir, max_level=0)
        simulation.amr = replace(simulation.amr, max_level=1, regrid_interval=1)
        advection = ComponentHandle(simulation._component_specs[0])
        simulation.add_diagnostic("org.pyquokka.diagnostic:conserved_mass",
                                  field=advection.scalar, every=1)
        region = [0.125, 0.375]

        @simulation.refinement_policy
        def moving_region(ctx):
            for block in ctx.blocks():
                x = block.cell_centers("x")
                block.tag_where((x >= region[0]) & (x < region[1]))

        @simulation.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def move_region(status):
            if status.coarse_step >= 2:
                region[:] = [0.625, 0.875]
            if checkpoint_step is not None and status.coarse_step == checkpoint_step:
                return [qk.RequestCheckpoint()]
            return []

        return simulation, region

    continuous_sim, _ = build_case(tmp_path / "continuous", checkpoint_step=2)
    continuous = continuous_sim.run(stop_time=0.08)
    checkpoint = continuous.checkpoints[0]
    header = json.loads((checkpoint / "Header.json").read_text(encoding="utf-8"))
    assert header["mesh_epoch"] >= 1

    restarted_dir = tmp_path / "restarted"
    restarted_dir.mkdir()
    # Seed a stale diagnostics.jsonl to verify restart rewrites cleanly.
    (restarted_dir / "diagnostics.jsonl").write_text('{"stale":true}\n', encoding="utf-8")
    restarted_sim, region = build_case(restarted_dir, checkpoint_step=None)
    region[:] = [0.625, 0.875]
    restarted = restarted_sim.run(stop_time=0.08, restart=checkpoint)

    assert restarted.final_time == pytest.approx(continuous.final_time)
    assert restarted.coarse_steps == continuous.coarse_steps
    assert restarted.state == continuous.state
    assert restarted.diagnostics == continuous.diagnostics
    log_lines = [
        json.loads(line)
        for line in (restarted_dir / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert log_lines == restarted.diagnostics


def test_initial_condition_plotfile_behavior(tmp_path: Path) -> None:
    import math
    import numpy as np
    from pyquokka import _testing_1d

    # When plotfiles are enabled, plt00000 is always written at t=0 even if
    # the run finishes before plot_interval steps.
    enabled_dir = tmp_path / "enabled"
    simulation = make_simulation(enabled_dir, cells=32, max_level=0)
    simulation.plot_interval = 100
    result = simulation.run(stop_time=0.05)
    assert 0 < result.coarse_steps < 100
    assert [path.name for path in result.plotfiles] == ["plt00000"]
    header = (result.plotfiles[0] / "Header").read_text().splitlines()
    variables = int(header[1])
    assert float(header[variables + 3]) == 0.0
    assert list(map(int, header[variables + 9].split())) == [0]
    plot_data = _testing_1d.read_plotfile(str(result.plotfiles[0]))
    x = (np.arange(32) + 0.5) / 32.0
    expected_ic = 1.0 + 0.1 * np.sin(2.0 * math.pi * x)
    np.testing.assert_allclose(
        plot_data["org.pyquokka.test.advected_scalar.cell_average@1"][0],
        expected_ic,
        rtol=0.0,
        atol=1e-14,
    )

    # When plotfile output is off, no initial plotfile is written.
    disabled_dir = tmp_path / "disabled"
    disabled = make_simulation(disabled_dir, cells=32, max_level=0)
    disabled_result = disabled.run(stop_time=0.05)
    assert disabled_result.plotfiles == []
    assert not (disabled_dir / "plt00000").exists()

    # On restart, do not write an initial-condition plotfile or duplicate the checkpoint step.
    first_dir = tmp_path / "restart_first"
    first_sim = make_simulation(first_dir, cells=32, max_level=0)
    first_sim.plot_interval = 2

    @first_sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
    def checkpoint_at_two(status):
        if status.coarse_step == 2:
            return [qk.RequestCheckpoint(), qk.RequestStop()]
        return []

    first_res = first_sim.run(stop_time=0.15)
    assert [path.name for path in first_res.plotfiles] == ["plt00000", "plt00002"]

    restarted_dir = tmp_path / "restart_second"
    restarted_sim = make_simulation(restarted_dir, cells=32, max_level=0)
    restarted_sim.plot_interval = 2
    restarted_res = restarted_sim.run(stop_time=0.15, restart=first_res.checkpoints[0])
    assert restarted_res.coarse_steps >= 4
    assert all(path.name not in ("plt00000", "plt00002") for path in restarted_res.plotfiles)
    assert restarted_res.plotfiles[0].name == "plt00004"
    assert not (restarted_dir / "plt00000").exists()
