# ABOUTME: Adapts Python case objects and callbacks to the native RunSession.
# ABOUTME: Python constructs user-facing result dataclasses but owns no runtime policy.
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .checkpoint import checkpoint_identity

if TYPE_CHECKING:
    from .graph.compiler import CompiledSimulation, ResolvedComponentInstance
    from .simulation import FieldRef, Simulation


@dataclass
class LevelStateSummary:
    cells: int
    local_cells: int
    fingerprint: str


@dataclass
class AMRState:
    levels: tuple[LevelStateSummary, ...]
    fine_coarse_bounds: tuple[int, int] | None

    @property
    def coarse(self) -> LevelStateSummary:
        return self.levels[0]

    @property
    def fine(self) -> LevelStateSummary | None:
        return self.levels[1] if len(self.levels) > 1 else None


@dataclass
class RunResult:
    final_time: float
    coarse_steps: int
    is_io_processor: bool
    state: AMRState
    diagnostics: list[dict[str, Any]]
    dt_history: list[float]
    steering_log: list[dict[str, Any]]
    checkpoints: list[Path]
    plotfiles: list[Path]
    wall_time_seconds: float = 0.0
    cell_updates: int = 0
    stopped_by_steering: bool = False
    # Amount of each Field that has left through each side since the start of the
    # run, with shape (components, dimension, 2); the last axis is (lower, upper).
    # Negative amounts have entered.
    boundary_outflow: dict["FieldRef", np.ndarray] = field(default_factory=dict)


class ExecutionRuntime:
    def __init__(self, simulation: "Simulation", compiled: "CompiledSimulation") -> None:
        self.simulation = simulation
        self.compiled = compiled
        self.components = compiled.components
        self._amr_core = None
        self._session = None
        self._environment = None

    def _start_amrex(self, *, enable_profiler: bool = False) -> None:
        self._environment = self.compiled.backend.RuntimeEnvironment(
            self.compiled.execution_plan.mesh.max_grid_size,
            enable_profiler=enable_profiler,
            # Single-rank runs raise FatalRuntimeError; larger jobs abort.
            raise_fatal_errors=True,
        )

    def _create_amrex_hierarchy(self, *, initialize: bool) -> None:
        from .amr_driver import make_amr_core

        self._amr_core = make_amr_core(self.compiled)
        if initialize:
            self._amr_core.init_from_scratch(0.0)

    def _case_label(self) -> str:
        explicit = getattr(self.simulation, "_case_label", None)
        if explicit:
            return str(explicit)
        script_path = self.simulation._script_path
        if script_path is None:
            return ""
        try:
            return str(script_path.relative_to(Path.cwd()))
        except ValueError:
            return str(script_path)

    def _integrator_id(self) -> str:
        for spec in self.simulation._component_specs:
            if spec.role == "integrator":
                return spec.component_id
        return ""

    def _make_session(
        self,
        *,
        log_level: str = "normal",
        log_interval: int | None = None,
        enable_profile: bool = False,
    ):
        manifest, plan = checkpoint_identity(
            self.simulation, self.compiled
        )
        return self.compiled.backend.RunSession(
            plan=self.compiled.execution_plan,
            amr_core=self._amr_core,
            components=self.components,
            steering_handlers=self.compiled.steering_handlers,
            output_directory=str(self.simulation.output_directory),
            software_manifest=manifest,
            simulation_plan=plan,
            plan_hash=self.compiled.plan_hash,
            plot_interval=(self.simulation.plot_interval or -1),
            log_level=log_level,
            log_interval=(log_interval or 0),
            case_label=self._case_label(),
            integrator_id=self._integrator_id(),
            enable_profile=enable_profile,
        )

    @staticmethod
    def _state_from_native(state: dict[str, Any]) -> AMRState:
        def level(value: dict[str, Any]) -> LevelStateSummary:
            return LevelStateSummary(
                cells=int(value["cells"]),
                local_cells=int(value["local_cells"]),
                fingerprint=str(value["fingerprint"]),
            )

        bounds = state["fine_coarse_bounds"]
        return AMRState(
            levels=tuple(level(item) for item in state["levels"]),
            fine_coarse_bounds=(tuple(int(item) for item in bounds) if bounds else None),
        )

    def _result_from_native(self, outcome: dict[str, Any]) -> RunResult:
        return RunResult(
            final_time=float(outcome["final_time"]),
            coarse_steps=int(outcome["coarse_steps"]),
            is_io_processor=bool(outcome["is_io_processor"]),
            state=self._state_from_native(outcome["state"]),
            diagnostics=list(outcome["diagnostics"]),
            dt_history=[float(value) for value in outcome["dt_history"]],
            steering_log=list(outcome["steering_log"]),
            checkpoints=[Path(path) for path in outcome["checkpoints"]],
            plotfiles=[Path(path) for path in outcome["plotfiles"]],
            wall_time_seconds=float(outcome["wall_time_seconds"]),
            cell_updates=int(outcome["cell_updates"]),
            stopped_by_steering=bool(outcome["stopped_by_steering"]),
            boundary_outflow=self._outflow_from_native(outcome["boundary_outflow"]),
        )

    def _outflow_from_native(self, totals: list[float]) -> dict["FieldRef", np.ndarray]:
        from .simulation import FieldRef

        by_component = np.array(totals, dtype=np.float64).reshape(
            -1, self.simulation.dimension, 2
        )
        by_type = {
            item.semantic_type_id: by_component[
                item.component_offset : item.component_offset + item.components
            ]
            for item in self.compiled.execution_plan.storage
            if item.bundle == "cell_state"
        }
        return {
            FieldRef(instance_id, name): by_type[semantic_type_id].copy()
            for instance_id, instance in self.components.items()
            for name, semantic_type_id in instance.contract.exposed_fields.items()
            if semantic_type_id in by_type
        }

    def _shutdown_amrex(self) -> None:
        self._session = None
        if self._amr_core is not None:
            self._amr_core.clear()
            self._amr_core = None
        if self._environment is not None:
            self._environment.close()
            self._environment = None

    def run(
        self,
        *,
        stop_time: float,
        restart: str | Path | None = None,
        log_level: str = "normal",
        log_interval: int | None = None,
        profile: bool = False,
    ) -> RunResult:
        self._start_amrex(enable_profiler=profile)
        try:
            self._create_amrex_hierarchy(initialize=(restart is None))
            self._session = self._make_session(
                log_level=log_level,
                log_interval=log_interval,
                enable_profile=profile,
            )
            if restart is None:
                self._session.initialize()
                start_step, start_time = 0, 0.0
            else:
                start_step, start_time = self._session.restore(str(restart))
            outcome = self._session.run(stop_time, start_step, start_time)
            return self._result_from_native(outcome)
        finally:
            self._shutdown_amrex()
