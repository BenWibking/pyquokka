from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .checkpoint import load_checkpoint, write_checkpoint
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
        self._checkpoint_requested = False
        self._stop_requested = False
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

    def _coarse_step(self, dt: float) -> Any:
        from . import _native

        cells = self.simulation.domain.cells_tuple(1)[0]
        length = self.simulation.domain.upper[0] - self.simulation.domain.lower[0]
        dxc = length / cells
        velocity = float(self.operator.parameters["velocity"][0])
        coarse_old = self._amr_core.state_old[0]
        coarse_new = self._amr_core.state_new[0]
        ratio = self.simulation.amr.refinement_ratio
        dxf = dxc / ratio
        fine_time = 0.0
        for node in self.compiled.execution_plan.nodes:
            if node.kind == "ZeroFluxRegister":
                self._flux_register.reset()
            elif node.kind == "FillGhosts" and node.level == 0:
                coarse_old.fill_boundary(self._amr_core.geom(0).periodicity())
            elif node.kind == "Advance" and node.level == 0:
                self.operator.native.advance_multifab(
                    coarse_old,
                    coarse_new,
                    self._face_flux[0],
                    dxc,
                    dt,
                    velocity,
                )
                if self._flux_register is not None:
                    self._flux_register.add_coarse(self._face_flux[0], dt)
            elif node.kind == "FillPatch" and node.level == 1:
                fine_old = self._amr_core.state_old[1]
                fill_time = 0.5 * dt if node.time == "t+dt/2" else 0.0
                _native.fill_patch_two_levels_1d(
                    fine_old,
                    fill_time,
                    coarse_old,
                    0.0,
                    coarse_new,
                    dt,
                    fine_time,
                    self._amr_core.geom(0),
                    self._amr_core.geom(1),
                    ratio,
                )
            elif node.kind == "Advance" and node.level == 1:
                fine_old = self._amr_core.state_old[1]
                fine_new = self._amr_core.state_new[1]
                fine_dt = dt / ratio if node.dt == "dt/2" else dt
                self.operator.native.advance_multifab(
                    fine_old,
                    fine_new,
                    self._face_flux[1],
                    dxf,
                    fine_dt,
                    velocity,
                )
                self._flux_register.add_fine(self._face_flux[1], fine_dt)
            elif node.kind == "CommitFineSubstep":
                self._amr_core.state_old[1], self._amr_core.state_new[1] = (
                    self._amr_core.state_new[1],
                    self._amr_core.state_old[1],
                )
                fine_time = 0.5 * dt if node.time == "t+dt/2" else dt
            elif node.kind == "Reflux":
                self._flux_register.reflux(coarse_new, self._amr_core.geom(0))
            elif node.kind == "AverageDown":
                _native.average_down_1d(
                    self._amr_core.state_old[1],
                    coarse_new,
                    self._amr_core.geom(1),
                    self._amr_core.geom(0),
                    ratio,
                )
        return coarse_new

    def _commit_coarse_step(self) -> None:
        self._amr_core.state_old[0], self._amr_core.state_new[0] = (
            self._amr_core.state_new[0],
            self._amr_core.state_old[0],
        )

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
            self._checkpoint_requested = True
            event.update({"command": "RequestCheckpoint"})
        elif isinstance(command, RequestStop):
            self._stop_requested = True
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
        self._checkpoint_requested = False

    def _run_impl(self, *, stop_time: float, restart: str | Path | None = None) -> RunResult:
        if stop_time <= 0.0:
            raise ValueError("stop_time must be positive")
        if restart is None:
            self._initialize_state()
            step = 0
            time = 0.0
            initial_mass = self._mass()
            self._record_diagnostic(
                step=step, time=time, initial_mass=initial_mass
            )
        else:
            restored = load_checkpoint(
                restart, simulation=self.simulation, compiled=self.compiled
            )
            step = int(restored["header"]["coarse_step"])
            time = float(restored["header"]["time"])
            initial_mass = float(restored["header"]["initial_mass"])
            self.steering_log = list(restored["steering_log"])
            self.diagnostics = list(restored["diagnostics"])
            self._replay_steering()
            self._create_amrex_hierarchy()
            if restored["fine_bounds"] != self._fine_coarse_bounds:
                raise GraphValidationError(
                    "checkpoint fine hierarchy does not match the compiled hierarchy"
                )
            for level in self._amr_core.state_old:
                self._amr_module.VisMF.Read(
                    str(Path(restart) / f"Level_{level}" / "CellState_old"),
                    self._amr_core.state_old[level],
                )
                self._amr_core.state_new[level] = self._amr_core.state_old[
                    level
                ].copy()

        length = self.simulation.domain.upper[0] - self.simulation.domain.lower[0]
        dxc = length / self.simulation.domain.cells_tuple(1)[0]
        epsilon = 16.0 * sys.float_info.epsilon * max(1.0, stop_time)
        while time < stop_time - epsilon and not self._stop_requested:
            velocity = float(self.operator.parameters["velocity"][0])
            cfl = float(self.operator.parameters["cfl"])
            dt = self.operator.native.dt_constraint(dxc, velocity, cfl)
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError(f"operator produced invalid timestep {dt}")
            dt = min(dt, stop_time - time)
            self.dt_history.append(dt)
            coarse_pending = self._coarse_step(dt)
            time += dt
            step += 1
            for node in self.compiled.execution_plan.nodes:
                if node.kind == "Diagnostics":
                    interval = int(self.diagnostic.parameters["every"])
                    if step % interval == 0:
                        self._record_diagnostic(
                            step=step,
                            time=time,
                            initial_mass=initial_mass,
                            coarse_state=coarse_pending,
                        )
                elif node.kind == "SteeringSafePoint":
                    safe_point = SafePoint(node.metadata["safe_point"])
                    status = Status(step, time, safe_point)
                    for command in self._commands(status):
                        self._apply_command(command, status)
                elif node.kind == "OptionalCheckpoint" and self._checkpoint_requested:
                    self._checkpoint(
                        step, time, initial_mass, coarse_state=coarse_pending
                    )
                elif node.kind == "CommitCoarseStep":
                    self._commit_coarse_step()
        state = self._state_summary()
        from . import _native

        reference_l1_error = float(
            _native.periodic_sine_l1_error_1d(
                self._amr_core.state_old[0],
                self.simulation.domain.lower[0],
                dxc,
                time,
                float(self.operator.parameters["velocity"][0]),
            )
        )
        return RunResult(
            final_time=time,
            coarse_steps=step,
            state=state,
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
