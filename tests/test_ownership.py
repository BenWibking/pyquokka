# ABOUTME: Tests that the execution plan natively pins loaded plugin DSOs and
# ABOUTME: that RunSession keeps its execution plan alive.
from __future__ import annotations

import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .helpers import make_simulation


class _SessionFixture:
    """Mirror the ExecutionRuntime setup with direct object references."""

    def __init__(self, tmp_path: Path, *, max_level: int = 0) -> None:
        from pyquokka import _native
        from pyquokka.amr_driver import make_amr_core
        from pyquokka.checkpoint import checkpoint_identity

        self._native = _native
        self.simulation = make_simulation(tmp_path, max_level=max_level)
        self.compiled = self.simulation.compile()
        self.plan = self.compiled.execution_plan
        manifest_json, plan_json = checkpoint_identity(self.simulation, self.compiled)
        self.environment = _native.RuntimeEnvironment(
            self.compiled.execution_plan.mesh.max_grid_size
        )
        self.core = make_amr_core(self.compiled)
        self.core.init_from_scratch(0.0)
        # A detached components mapping proves the session does not need the
        # compiled simulation or the plugin manager to stay alive.
        self.components = {
            instance_id: SimpleNamespace(parameters=dict(instance.parameters))
            for instance_id, instance in self.compiled.components.items()
        }
        self.session = _native.RunSession(
            plan=self.plan,
            amr_core=self.core,
            components=self.components,
            steering_handlers=self.compiled.steering_handlers,
            output_directory=str(tmp_path / "out"),
            software_manifest_json=manifest_json,
            simulation_plan_json=plan_json,
            plan_hash=self.compiled.plan_hash,
        )

    def run(self, stop_time: float) -> dict:
        self.session.initialize()
        return self.session.run(stop_time, 0, 0.0)

    def drop_simulation_references(self) -> None:
        self.compiled = None
        self.simulation = None
        self.components = None
        gc.collect()

    def shutdown(self) -> None:
        self.session = None
        if self.core is not None:
            self.core.clear()
            self.core = None
        if self.environment is not None:
            self.environment.close()
            self.environment = None


def test_run_session_keeps_execution_plan_alive(tmp_path: Path) -> None:
    fixture = _SessionFixture(tmp_path / "run")
    try:
        before = sys.getrefcount(fixture.plan)
        # The session above was already constructed; construct a second one to
        # observe the ownership effect free of construction-time temporaries.
        second = fixture._native.RunSession(
            plan=fixture.plan,
            amr_core=fixture.core,
            components=fixture.components,
            steering_handlers=(),
            output_directory=str(tmp_path / "out2"),
            software_manifest_json="{}",
            simulation_plan_json="{}",
            plan_hash="hash",
        )
        after = sys.getrefcount(fixture.plan)
        del second
        assert after > before
    finally:
        fixture.shutdown()


def test_execution_plan_pins_loaded_plugin_dsos(tmp_path: Path) -> None:
    fixture = _SessionFixture(tmp_path / "run", max_level=1)
    try:
        # Dropping the compiled simulation releases the Python plugin
        # manager; only the execution plan's native pins may keep the plugin
        # DSOs mapped for the API addresses inside the plan's bound nodes.
        fixture.drop_simulation_references()
        outcome = fixture.run(0.02)
        assert outcome["final_time"] == pytest.approx(0.02)
        masses = [record["values"]["mass"] for record in outcome["diagnostics"]]
        assert abs(masses[-1] - masses[0]) / abs(masses[0]) < 1.0e-14
    finally:
        fixture.shutdown()
