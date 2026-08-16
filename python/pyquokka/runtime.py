# ABOUTME: Adapts Python case objects and callbacks to the native RunSession.
# ABOUTME: Python constructs user-facing result dataclasses but owns no runtime policy.
from __future__ import annotations

from dataclasses import dataclass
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
    coarse: LevelStateSummary
    fine: LevelStateSummary | None
    fine_coarse_bounds: tuple[int, int] | None


@dataclass
class RunResult:
    final_time: float
    coarse_steps: int
    state: AMRState
    diagnostics: list[dict[str, Any]]
    dt_history: list[float]
    steering_log: list[dict[str, Any]]
    checkpoints: list[Path]
    reference_l1_error: float


class ExecutionRuntime:
    def __init__(self, simulation: "Simulation", compiled: "CompiledSimulation") -> None:
        self.simulation = simulation
        self.compiled = compiled
        self.components = compiled.components
        self.operator = self._one_component("operator")
        self.integrator = self._one_component("integrator")
        self.diagnostic = self._one_component("diagnostic")
        self._amr_core = None
        self._session = None
        self._environment = None

    def _one_component(self, role: str) -> "ResolvedComponentInstance":
        candidates = [item for item in self.components.values() if item.role == role]
        if len(candidates) != 1:
            raise ContractError(f"runtime requires exactly one {role}")
        return candidates[0]

    def _start_amrex(self) -> None:
        import amrex.space1d as amr
        from . import _native

        self._environment = _native.RuntimeEnvironment(
            self.simulation.amr.max_grid_size
        )

    def _create_amrex_hierarchy(self) -> None:
        from .amr_driver import make_amr_core

        self._amr_core = make_amr_core(self.simulation, self.compiled)
        self._amr_core.init_from_scratch(0.0)

    def _make_session(self):
        from . import _native

        manifest_json, plan_json = checkpoint_identity(
            self.simulation, self.compiled
        )
        return _native.RunSession(
            plan=self.compiled.execution_plan,
            amr_core=self._amr_core,
            operator_api=self.operator.native.api_pointer,
            diagnostic_api=self.diagnostic.native.api_pointer,
            operator_instance=self.operator,
            diagnostic_instance=self.diagnostic,
            components=self.components,
            steering_handlers=self.compiled.steering_handlers,
            output_directory=str(self.simulation.output_directory),
            software_manifest_json=manifest_json,
            simulation_plan_json=plan_json,
            plan_hash=self.compiled.plan_hash,
        )

    @staticmethod
    def _state_from_native(state: dict[str, Any]) -> AMRState:
        def level(value: dict[str, Any]) -> LevelStateSummary:
            return LevelStateSummary(
                cells=int(value["cells"]),
                local_cells=int(value["local_cells"]),
                fingerprint=str(value["fingerprint"]),
            )

        fine = state["fine"]
        bounds = state["fine_coarse_bounds"]
        return AMRState(
            coarse=level(state["coarse"]),
            fine=level(fine) if fine is not None else None,
            fine_coarse_bounds=(tuple(int(item) for item in bounds) if bounds else None),
        )

    def _result_from_native(self, outcome: dict[str, Any]) -> RunResult:
        return RunResult(
            final_time=float(outcome["final_time"]),
            coarse_steps=int(outcome["coarse_steps"]),
            state=self._state_from_native(outcome["state"]),
            diagnostics=list(outcome["diagnostics"]),
            dt_history=[float(value) for value in outcome["dt_history"]],
            steering_log=list(outcome["steering_log"]),
            checkpoints=[Path(path) for path in outcome["checkpoints"]],
            reference_l1_error=float(outcome["reference_l1_error"]),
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
                initial_mass = float(self._session.initialize())
                start_step, start_time = 0, 0.0
            else:
                try:
                    start_step, start_time, initial_mass = self._session.restore(
                        str(restart)
                    )
                except _native.NativeCheckpointMismatchError as exc:
                    raise CheckpointMismatchError(str(exc)) from exc
            try:
                outcome = self._session.run(
                    stop_time, start_step, start_time, initial_mass
                )
            except _native.NativeContractError as exc:
                raise ContractError(str(exc)) from exc
            return self._result_from_native(outcome)
        finally:
            self._shutdown_amrex()
