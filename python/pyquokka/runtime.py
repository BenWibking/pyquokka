# ABOUTME: Adapts Python case objects and callbacks to the native RunSession.
# ABOUTME: Python constructs user-facing result dataclasses but owns no runtime policy.
from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .checkpoint import checkpoint_identity
from .errors import CheckpointMismatchError, ContractError

if TYPE_CHECKING:
    from .graph.compiler import CompiledSimulation, ResolvedComponentInstance
    from .simulation import Simulation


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


class ExecutionRuntime:
    def __init__(self, simulation: "Simulation", compiled: "CompiledSimulation") -> None:
        self.simulation = simulation
        self.compiled = compiled
        self.components = compiled.components
        self._amr_core = None
        self._session = None
        self._environment = None

    def _start_amrex(self) -> None:
        from . import _native

        importlib.import_module(
            f"amrex.space{self.compiled.execution_plan.mesh.dimension}d"
        )

        self._environment = _native.RuntimeEnvironment(
            self.compiled.execution_plan.mesh.max_grid_size
        )

    def _create_amrex_hierarchy(self) -> None:
        from .amr_driver import make_amr_core

        self._amr_core = make_amr_core(self.compiled)
        self._amr_core.init_from_scratch(0.0)

    def _make_session(self):
        from . import _native

        manifest, plan = checkpoint_identity(
            self.simulation, self.compiled
        )
        return _native.RunSession(
            plan=self.compiled.execution_plan,
            amr_core=self._amr_core,
            components=self.components,
            steering_handlers=self.compiled.steering_handlers,
            output_directory=str(self.simulation.output_directory),
            software_manifest=manifest,
            simulation_plan=plan,
            plan_hash=self.compiled.plan_hash,
            plot_interval=(self.simulation.plot_interval or -1),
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
        )

    def _shutdown_amrex(self) -> None:
        self._session = None
        if self._amr_core is not None:
            self._amr_core.clear()
            self._amr_core = None
        if self._environment is not None:
            self._environment.close()
            self._environment = None

    def run(self, *, stop_time: float, restart: str | Path | None = None) -> RunResult:
        from . import _native

        self._start_amrex()
        try:
            self._create_amrex_hierarchy()
            self._session = self._make_session()
            if restart is None:
                self._session.initialize()
                start_step, start_time = 0, 0.0
            else:
                try:
                    start_step, start_time = self._session.restore(str(restart))
                except _native.NativeCheckpointMismatchError as exc:
                    raise CheckpointMismatchError(str(exc)) from exc
            try:
                outcome = self._session.run(stop_time, start_step, start_time)
            except _native.NativeContractError as exc:
                raise ContractError(str(exc)) from exc
            return self._result_from_native(outcome)
        finally:
            self._shutdown_amrex()
