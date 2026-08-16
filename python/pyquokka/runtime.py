# ABOUTME: Implements the Python-side execution runtime: steering, diagnostics, checkpoints.
# ABOUTME: Builds the typed RunResult, including the reference solution error, after each run.
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .checkpoint import write_checkpoint
from .errors import ContractError, GraphValidationError
from .steering import (
    RequestCheckpoint,
    RequestStop,
    SafePoint,
    SetDiagnosticInterval,
    SetParameter,
    Status,
)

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
        self.steering_log: list[dict[str, Any]] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.dt_history: list[float] = []
        self.checkpoints: list[Path] = []
        self._host: Any = None
        self._comm = self._communicator()
        self._amr_module = None
        self._amr_core = None
        self._owns_amrex = False
        self._fine_coarse_bounds: tuple[int, int] | None = None
        self._face_flux: dict[int, Any] = {}
        self._flux_register: Any = None
        self._verify_rank_plan_hashes()

    def _communicator(self):
        try:
            from mpi4py import MPI

            return MPI.COMM_WORLD
        except (ImportError, RuntimeError):
            return None

    @property
    def rank(self) -> int:
        return int(self._comm.rank) if self._comm is not None else 0

    def _verify_rank_plan_hashes(self) -> None:
        if self._comm is None:
            return
        hashes = self._comm.allgather(self.compiled.plan_hash)
        if len(set(hashes)) != 1:
            raise GraphValidationError(
                f"MPI ranks constructed different plan hashes: {hashes}"
            )

    def _one_component(self, role: str) -> "ResolvedComponentInstance":
        candidates = [item for item in self.components.values() if item.role == role]
        if len(candidates) != 1:
            raise ContractError(f"runtime requires exactly one {role}")
        return candidates[0]

    def _start_amrex(self) -> None:
        import amrex.space1d as amr

        self._amr_module = amr
        self._owns_amrex = not amr.initialized()
        if self._owns_amrex:
            amr.initialize(
                [
                    "amrex.verbose=0",
                    "tiny_profiler.enabled=0",
                    "amrex.throw_exception=1",
                    "amrex.signal_handling=0",
                    f"amr.max_grid_size={self.simulation.amr.max_grid_size}",
                    "amr.blocking_factor=1",
                    "amr.n_error_buf=0",
                ]
            )

    def _create_amrex_hierarchy(self) -> None:
        from .amr_driver import make_amr_core
        from . import _native

        self._amr_core = make_amr_core(self.simulation, self.compiled)
        self._amr_core.init_from_scratch(0.0)

        self._face_flux = {
            level: _native.make_face_flux_1d(multifab)
            for level, multifab in self._amr_core.state_old.items()
        }
        if self.simulation.amr.max_level:
            fine_state = self._amr_core.state_old[1]
            fine_box = fine_state.box_array().minimal_box()
            ratio = self.simulation.amr.refinement_ratio
            fine_lo = int(fine_box.small_end[0])
            fine_hi = int(fine_box.big_end[0]) + 1
            if fine_lo % ratio or fine_hi % ratio:
                raise RuntimeError("the fine region is not aligned to coarse cells")
            self._fine_coarse_bounds = (fine_lo // ratio, fine_hi // ratio)
            self._flux_register = _native.FluxRegister1D(fine_state, ratio)
        else:
            self._fine_coarse_bounds = None
            self._flux_register = None

    def _level_summary(self, level: int, multifab: Any) -> LevelStateSummary:
        from . import _native

        local = tuple(
            int(value)
            for value in _native.local_multifab_fingerprint_1d(multifab, level)
        )
        records = self._comm.allgather(local) if self._comm is not None else [local]
        mask = (1 << 64) - 1
        checksum_sum = sum(record[0] for record in records) & mask
        checksum_xor = 0
        for record in records:
            checksum_xor ^= record[1]
        cells = sum(record[2] for record in records)
        return LevelStateSummary(
            cells=cells,
            local_cells=local[2],
            fingerprint=f"{checksum_sum:016x}{checksum_xor:016x}",
        )

    def _state_summary(self, coarse_state: Any | None = None) -> AMRState:
        coarse = (
            self._amr_core.state_old[0]
            if coarse_state is None
            else coarse_state
        )
        fine = (
            self._level_summary(1, self._amr_core.state_old[1])
            if self.simulation.amr.max_level
            else None
        )
        return AMRState(
            coarse=self._level_summary(0, coarse),
            fine=fine,
            fine_coarse_bounds=self._fine_coarse_bounds,
        )

    def _initialize_state(self) -> None:
        self._create_amrex_hierarchy()

    def _shutdown_amrex(self) -> None:
        if self._amr_core is not None:
            for level in sorted(list(self._amr_core.state_old), reverse=True):
                self._amr_core.clear_level(level)
            self._amr_core = None
        self._face_flux = {}
        self._flux_register = None
        if (
            self._owns_amrex
            and self._amr_module is not None
            and self._amr_module.initialized()
        ):
            self._amr_module.finalize()
        self._owns_amrex = False

    def _mass(self, coarse_state: Any | None = None) -> float:
        length = self.simulation.domain.upper[0] - self.simulation.domain.lower[0]
        dxc = length / self.simulation.domain.cells_tuple(1)[0]
        coarse = (
            self._amr_core.state_old[0]
            if coarse_state is None
            else coarse_state
        )
        if self.simulation.amr.max_level == 0:
            return self.diagnostic.native.composite_mass_multifab(coarse, dxc)
        return self.diagnostic.native.composite_mass_two_levels(
            coarse,
            self._amr_core.state_old[1],
            self._amr_core.geom(0),
            self.simulation.amr.refinement_ratio,
            dxc,
        )

    def _record_diagnostic(
        self,
        *,
        step: int,
        time: float,
        initial_mass: float,
        coarse_state: Any | None = None,
    ) -> None:
        mass = self._mass(coarse_state)
        relative = abs(mass - initial_mass) / abs(initial_mass) if initial_mass else 0.0
        record = {
            "coarse_step": step,
            "time": time,
            "mass": mass,
            "relative_mass_error": relative,
        }
        self.diagnostics.append(record)
        if self.rank == 0:
            self.simulation.output_directory.mkdir(parents=True, exist_ok=True)
            path = self.simulation.output_directory / "conserved_mass.jsonl"
            mode = "w" if len(self.diagnostics) == 1 else "a"
            with path.open(mode, encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _commands(self, status: Status) -> list[Any]:
        commands: list[Any] | None = [] if self.rank == 0 else None
        if self.rank == 0:
            for registration in self.compiled.steering_handlers:
                if registration.safe_point is status.safe_point:
                    returned = registration.callback(status)
                    if returned:
                        commands.extend(returned)
        if self._comm is not None:
            commands = self._comm.bcast(commands, root=0)
        return commands or []

    def _event_base(self, status: Status) -> dict[str, Any]:
        return {
            "coarse_step": status.coarse_step,
            "time": status.time,
            "safe_point": status.safe_point.value,
        }

    def _apply_command(self, command: Any, status: Status, *, record: bool = True) -> None:
        event = self._event_base(status)
        if isinstance(command, SetParameter):
            instance_id = command.component.instance_id
            if instance_id not in self.components:
                raise ContractError(f"steering target {instance_id} is not in this simulation")
            instance = self.components[instance_id]
            try:
                policy = instance.contract.parameters[command.name]
            except KeyError as exc:
                raise ContractError(
                    f"{instance_id} has no parameter {command.name!r}"
                ) from exc
            if policy.mutable_at != status.safe_point.value:
                raise ContractError(
                    f"{instance_id}.{command.name} is immutable at {status.safe_point.value}"
                )
            old = instance.parameters[command.name]
            instance.parameters[command.name] = command.value
            event.update(
                {
                    "command": "SetParameter",
                    "component": instance_id,
                    "parameter": command.name,
                    "old": old,
                    "new": command.value,
                }
            )
        elif isinstance(command, SetDiagnosticInterval):
            instance_id = command.diagnostic.instance_id
            instance = self.components.get(instance_id)
            if instance is None or instance.role != "diagnostic":
                raise ContractError(f"{instance_id} is not a diagnostic")
            if command.every <= 0:
                raise ContractError("diagnostic interval must be positive")
            old = instance.parameters["every"]
            instance.parameters["every"] = int(command.every)
            event.update(
                {
                    "command": "SetDiagnosticInterval",
                    "component": instance_id,
                    "old": old,
                    "new": int(command.every),
                }
            )
        elif isinstance(command, RequestCheckpoint):
            self._host.checkpoint_requested = True
            event.update({"command": "RequestCheckpoint"})
        elif isinstance(command, RequestStop):
            self._host.stop_requested = True
            event.update({"command": "RequestStop"})
        else:
            raise ContractError(f"unsupported steering command {command!r}")
        if record:
            self.steering_log.append(event)

    def _replay_steering(self) -> None:
        for event in self.steering_log:
            command = event["command"]
            if command == "SetParameter":
                self.components[event["component"]].parameters[event["parameter"]] = event[
                    "new"
                ]
            elif command == "SetDiagnosticInterval":
                self.components[event["component"]].parameters["every"] = event["new"]

    def _checkpoint(
        self,
        step: int,
        time: float,
        initial_mass: float,
        coarse_state: Any | None = None,
    ) -> None:
        destination = self.simulation.output_directory / f"chk{step:05d}"
        if self.rank == 0:
            path = write_checkpoint(
                destination,
                simulation=self.simulation,
                compiled=self.compiled,
                coarse_step=step,
                time=time,
                initial_mass=initial_mass,
                fine_coarse_bounds=self._fine_coarse_bounds,
                diagnostics=self.diagnostics,
                steering_log=self.steering_log,
            )
        else:
            path = destination
        if self._comm is not None:
            self._comm.barrier()
        if self._amr_core is not None:
            checkpoint_state = dict(self._amr_core.state_old)
            if coarse_state is not None:
                checkpoint_state[0] = coarse_state
            for level, multifab in sorted(checkpoint_state.items()):
                self._amr_module.VisMF.Write(
                    multifab, str(destination / f"Level_{level}" / "CellState_old")
                )
        if self._comm is not None:
            self._comm.barrier()
        self.checkpoints.append(path)
        self._host.checkpoint_requested = False

    def _restore_restart(self, restart: str | Path) -> tuple[int, float, float]:
        from .checkpoint import load_checkpoint

        restored = load_checkpoint(
            restart, simulation=self.simulation, compiled=self.compiled
        )
        header = restored["header"]
        self.steering_log = list(restored["steering_log"])
        self.diagnostics = list(restored["diagnostics"])
        self._replay_steering()
        self._create_amrex_hierarchy()
        if restored["fine_bounds"] != self._fine_coarse_bounds:
            raise RuntimeError(
                "checkpoint fine hierarchy does not match the compiled hierarchy"
            )
        for level, multifab in sorted(self._amr_core.state_old.items()):
            path = Path(restart) / f"Level_{level}" / "CellState_old"
            self._amr_module.VisMF.Read(str(path), multifab)
            self._amr_core.state_new[level] = multifab.copy()
        return (
            int(header["coarse_step"]),
            float(header["time"]),
            float(header["initial_mass"]),
        )

    def _make_host(self) -> Any:
        from . import _native

        core = self._amr_core
        levels = self.simulation.amr.max_level + 1
        domain = self.simulation.domain
        length = domain.upper[0] - domain.lower[0]
        return _native.ExecutionHost(
            plan=self.compiled.execution_plan,
            state_old=core.state_old,
            state_new=core.state_new,
            face_flux=self._face_flux,
            flux_register=self._flux_register,
            geometries=[core.geom(level) for level in range(levels)],
            periodicities=[
                core.geom(level).periodicity() for level in range(levels)
            ],
            coarse_dx=length / domain.cells_tuple(1)[0],
            ratio=self.simulation.amr.refinement_ratio,
            operator_api=self.operator.native.api_pointer,
            operator_parameters=self.operator.parameters,
            diagnostic_parameters=self.diagnostic.parameters,
            dt_history=self.dt_history,
            record_diagnostic=self._record_diagnostic,
            steering_commands=self._commands,
            apply_command=self._apply_command,
            checkpoint=self._checkpoint,
            state_summary=self._state_summary,
        )

    def _run_impl(self, *, stop_time: float, restart: str | Path | None = None) -> RunResult:
        from . import _native

        if restart is None:
            self._initialize_state()
            initial_mass = self._mass()
            self._record_diagnostic(step=0, time=0.0, initial_mass=initial_mass)
            start_step, start_time = 0, 0.0
        else:
            start_step, start_time, initial_mass = self._restore_restart(restart)

        self._host = self._make_host()
        try:
            outcome = _native.run_execution(
                self._host, stop_time, start_step, start_time, initial_mass
            )
        finally:
            self._host = None

        domain = self.simulation.domain
        lower = domain.lower[0]
        dx = (domain.upper[0] - lower) / domain.cells_tuple(1)[0]
        velocity = self.operator.parameters["velocity"][0]
        reference_l1_error = _native.periodic_sine_l1_error_1d(
            self._amr_core.state_old[0], lower, dx, outcome["final_time"], velocity
        )
        return RunResult(
            final_time=outcome["final_time"],
            coarse_steps=outcome["coarse_steps"],
            state=outcome["state"],
            diagnostics=self.diagnostics,
            dt_history=self.dt_history,
            steering_log=self.steering_log,
            checkpoints=self.checkpoints,
            reference_l1_error=reference_l1_error,
        )

    def run(self, *, stop_time: float, restart: str | Path | None = None) -> RunResult:
        self._start_amrex()
        try:
            return self._run_impl(stop_time=stop_time, restart=restart)
        finally:
            self._shutdown_amrex()
