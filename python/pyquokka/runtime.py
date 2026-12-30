# ABOUTME: Adapts Python case objects and callbacks to the native RunSession.
# ABOUTME: Python constructs user-facing result dataclasses but owns no runtime policy.
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .amr_driver import AxisName
from .checkpoint import checkpoint_identity

SideName = Literal["lower", "upper"]
_AXIS_NAMES: tuple[AxisName, ...] = ("x", "y", "z")
_SIDE_NAMES: tuple[SideName, ...] = ("lower", "upper")


@dataclass(frozen=True)
class AxisBoundaryOutflow:
    """Read-only lower and upper boundary outflow along one named axis."""

    lower: float | np.ndarray
    upper: float | np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AxisBoundaryOutflow):
            return NotImplemented
        return np.array_equal(self.lower, other.lower) and np.array_equal(
            self.upper, other.upper
        )


@dataclass(frozen=True)
class FieldBoundaryOutflow:
    """Read-only time-integrated outward flux of one Field across domain sides."""

    _values: np.ndarray
    member_names: tuple[str, ...] = ()
    _member_components: int = 1
    _axis_names: tuple[AxisName, ...] = ("x",)

    def __post_init__(self) -> None:
        arr = np.array(self._values, dtype=np.float64, copy=True)
        if arr.ndim != 3 or arr.shape[1:] != (len(self._axis_names), 2):
            raise ValueError(
                f"boundary outflow array must have shape (components, "
                f"{len(self._axis_names)}, 2), got {arr.shape}"
            )
        if self.member_names:
            if (
                self._member_components <= 0
                or len(self.member_names) * self._member_components != arr.shape[0]
            ):
                raise ValueError(
                    f"family boundary outflow has {arr.shape[0]} components for "
                    f"{len(self.member_names)} members of width {self._member_components}"
                )
        arr.flags.writeable = False
        object.__setattr__(self, "_values", arr)

    def _axis_index(self, axis: AxisName) -> int:
        if axis not in self._axis_names:
            choices = " or ".join(f'"{name}"' for name in self._axis_names)
            message = f"axis must be {choices}, not {axis!r}"
            if isinstance(axis, str):
                raise ValueError(message)
            raise TypeError(message)
        return self._axis_names.index(axis)

    @staticmethod
    def _side_index(side: SideName) -> int:
        if side not in _SIDE_NAMES:
            message = f'side must be "lower" or "upper", not {side!r}'
            if isinstance(side, str):
                raise ValueError(message)
            raise TypeError(message)
        return _SIDE_NAMES.index(side)

    @property
    def _is_scalar(self) -> bool:
        return not self.member_names and self._values.shape[0] == 1

    @property
    def array(self) -> np.ndarray:
        """Low-level read-only array of shape (components, dimension, 2).

        Prefer named access via ``side()``, ``axis()``, ``total``, and
        ``member()`` in user code (ADR 0008).
        """
        view = self._values.view()
        view.flags.writeable = False
        return view

    @property
    def total(self) -> float | np.ndarray:
        """Net amount that left across all sides."""
        summed = self._values.sum(axis=(1, 2))
        if self._is_scalar:
            return float(summed[0])
        out = np.array(summed, dtype=np.float64, copy=True)
        out.flags.writeable = False
        return out

    def side(self, axis: AxisName, side: SideName) -> float | np.ndarray:
        """Amount that left through one named side, e.g. side('x', 'upper')."""
        ax = self._axis_index(axis)
        sd = self._side_index(side)
        sliced = self._values[:, ax, sd]
        if self._is_scalar:
            return float(sliced[0])
        out = np.array(sliced, dtype=np.float64, copy=True)
        out.flags.writeable = False
        return out

    def axis(self, axis: AxisName) -> AxisBoundaryOutflow:
        """Named lower and upper amounts along one named axis."""
        return AxisBoundaryOutflow(
            lower=self.side(axis, "lower"),
            upper=self.side(axis, "upper"),
        )

    def member(self, name: str) -> "FieldBoundaryOutflow":
        """Boundary outflow of one named Field Family member."""
        if not self.member_names:
            raise ValueError("member() is only available for family fields")
        if not isinstance(name, str) or name not in self.member_names:
            raise KeyError(name)
        index = self.member_names.index(name)
        start = index * self._member_components
        stop = start + self._member_components
        return FieldBoundaryOutflow(
            self._values[start:stop],
            member_names=(),
            _member_components=self._member_components,
            _axis_names=self._axis_names,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FieldBoundaryOutflow):
            return NotImplemented
        return (
            self.member_names == other.member_names
            and self._member_components == other._member_components
            and self._axis_names == other._axis_names
            and np.array_equal(self._values, other._values)
        )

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
    # Amount of each Field that has left through each domain side since the
    # start of the run, accessed by named axis/side and family member name.
    boundary_outflow: dict["FieldRef", FieldBoundaryOutflow] = field(
        default_factory=dict
    )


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

    def _outflow_from_native(
        self, totals: list[float]
    ) -> dict["FieldRef", FieldBoundaryOutflow]:
        from .simulation import FieldRef

        axis_names = _AXIS_NAMES[: self.simulation.dimension]
        by_component = np.array(totals, dtype=np.float64).reshape(
            -1, self.simulation.dimension, 2
        )
        by_type: dict[str, FieldBoundaryOutflow] = {}
        for item in self.compiled.execution_plan.storage:
            if item.bundle != "cell_state":
                continue
            stop = item.component_offset + item.components
            if item.component_offset < 0 or item.components < 0 or stop > by_component.shape[0]:
                raise ValueError(
                    f"boundary outflow slice [{item.component_offset}:{stop}] for "
                    f"{item.semantic_type_id} exceeds ledger length {by_component.shape[0]}"
                )
            by_type[item.semantic_type_id] = FieldBoundaryOutflow(
                by_component[item.component_offset : stop],
                member_names=tuple(item.member_names),
                _member_components=(
                    item.member_components if item.member_names else item.components
                ),
                _axis_names=axis_names,
            )
        return {
            FieldRef(instance_id, name): by_type[semantic_type_id]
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
