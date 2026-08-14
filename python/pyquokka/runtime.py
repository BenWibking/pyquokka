from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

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
class AMRState:
    coarse: np.ndarray
    fine: np.ndarray | None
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

        self._amr_core = make_amr_core(self.simulation, self.compiled)
        self._amr_core.init_from_scratch(0.0)

    def _extract_multifab(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        multifab = self._amr_core.state_old[level]
        cells = self.simulation.domain.cells_tuple(1)[0] * (2**level)
        local_values = np.zeros(cells, dtype=np.float64)
        local_count = np.zeros(cells, dtype=np.int32)
        for iterator in multifab:
            valid = iterator.tilebox()
            fab = iterator.fabbox()
            valid_lo = int(valid.small_end[0])
            valid_hi = int(valid.big_end[0])
            fab_lo = int(fab.small_end[0])
            start = valid_lo - fab_lo
            stop = start + valid_hi - valid_lo + 1
            raw = multifab.array(iterator).to_numpy(copy=False)
            local_values[valid_lo : valid_hi + 1] = raw[start:stop, 0, 0, 0]
            local_count[valid_lo : valid_hi + 1] = 1
        if self._comm is None or self._comm.size == 1:
            return local_values, local_count
        values = np.zeros_like(local_values)
        count = np.zeros_like(local_count)
        self._comm.Allreduce(local_values, values)
        self._comm.Allreduce(local_count, count)
        return values, count

    def _initialize_state(self) -> AMRState:
        self._create_amrex_hierarchy()
        coarse, coarse_count = self._extract_multifab(0)
        if not np.all(coarse_count == 1):
            raise RuntimeError("pyAMReX level 0 does not cover the full domain exactly once")
        if self.simulation.amr.max_level == 0:
            return AMRState(coarse=coarse, fine=None, fine_coarse_bounds=None)
        fine_global, fine_count = self._extract_multifab(1)
        active = np.flatnonzero(fine_count)
        if active.size == 0 or not np.all(fine_count[active[0] : active[-1] + 1] == 1):
            raise RuntimeError("the MVP requires one contiguous pyAMReX fine region")
        ratio = self.simulation.amr.refinement_ratio
        if active[0] % ratio or (active[-1] + 1) % ratio:
            raise RuntimeError("the fine region is not aligned to coarse cells")
        bounds = (int(active[0] // ratio), int((active[-1] + 1) // ratio))
        return AMRState(
            coarse=coarse,
            fine=fine_global[active[0] : active[-1] + 1].copy(),
            fine_coarse_bounds=bounds,
        )

    def _sync_state_to_amrex(self, state: AMRState) -> None:
        if self._amr_core is None:
            return
        for level, values in ((0, state.coarse), (1, state.fine)):
            if values is None or level not in self._amr_core.state_old:
                continue
            multifab = self._amr_core.state_old[level]
            global_offset = (
                0
                if level == 0
                else state.fine_coarse_bounds[0]
                * self.simulation.amr.refinement_ratio
            )
            for iterator in multifab:
                valid = iterator.tilebox()
                fab = iterator.fabbox()
                valid_lo = int(valid.small_end[0])
                valid_hi = int(valid.big_end[0])
                fab_lo = int(fab.small_end[0])
                start = valid_lo - fab_lo
                stop = start + valid_hi - valid_lo + 1
                raw = multifab.array(iterator).to_numpy(copy=False)
                raw[start:stop, 0, 0, 0] = values[
                    valid_lo - global_offset : valid_hi + 1 - global_offset
                ]
            multifab.fill_boundary(self._amr_core.geom(level).periodicity())

    def _shutdown_amrex(self) -> None:
        if self._amr_core is not None:
            for level in sorted(list(self._amr_core.state_old), reverse=True):
                self._amr_core.clear_level(level)
            self._amr_core = None
        if (
            self._owns_amrex
            and self._amr_module is not None
            and self._amr_module.initialized()
        ):
            self._amr_module.finalize()
        self._owns_amrex = False

    def _advance_level_periodic(
        self, values: np.ndarray, dx: float, dt: float, velocity: float
    ) -> tuple[np.ndarray, np.ndarray]:
        old = np.empty(values.size + 2, dtype=np.float64)
        old[1:-1] = values
        old[0] = values[-1]
        old[-1] = values[0]
        return self.operator.native.advance(old, dx, dt, velocity)

    def _advance_fine(
        self,
        fine: np.ndarray,
        coarse_at_time: np.ndarray,
        bounds: tuple[int, int],
        dxf: float,
        dt: float,
        velocity: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        left, right = bounds
        old = np.empty(fine.size + 2, dtype=np.float64)
        old[1:-1] = fine
        old[0] = coarse_at_time[(left - 1) % coarse_at_time.size]
        old[-1] = coarse_at_time[right % coarse_at_time.size]
        return self.operator.native.advance(old, dxf, dt, velocity)

    def _coarse_step(self, state: AMRState, dt: float) -> AMRState:
        cells = state.coarse.size
        length = self.simulation.domain.upper[0] - self.simulation.domain.lower[0]
        dxc = length / cells
        velocity = float(self.operator.parameters["velocity"][0])
        coarse_old = state.coarse
        coarse_new: np.ndarray | None = None
        coarse_flux: np.ndarray | None = None
        fine = state.fine
        fine_fill_state: np.ndarray | None = None
        fine_integrated_left = 0.0
        fine_integrated_right = 0.0
        ratio = self.simulation.amr.refinement_ratio
        dxf = dxc / ratio
        bounds = state.fine_coarse_bounds
        for node in self.compiled.execution_plan.nodes:
            if node.kind == "Advance" and node.level == 0:
                coarse_new, coarse_flux = self._advance_level_periodic(
                    coarse_old, dxc, dt, velocity
                )
            elif node.kind == "FillPatch" and node.level == 1:
                if fine is None or bounds is None or coarse_new is None:
                    raise GraphValidationError("fine FillPatch has no materialized state")
                alpha = 0.5 if node.time == "t+dt/2" else 0.0
                fine_fill_state = (1.0 - alpha) * coarse_old + alpha * coarse_new
            elif node.kind == "Advance" and node.level == 1:
                if fine is None or bounds is None or fine_fill_state is None:
                    raise GraphValidationError("fine advance has no valid FillPatch certificate")
                fine_dt = dt / ratio if node.dt == "dt/2" else dt
                fine, fine_flux = self._advance_fine(
                    fine,
                    fine_fill_state,
                    bounds,
                    dxf,
                    fine_dt,
                    velocity,
                )
                fine_integrated_left += fine_dt * fine_flux[0]
                fine_integrated_right += fine_dt * fine_flux[-1]
                fine_fill_state = None
            elif node.kind == "Reflux":
                if coarse_new is None or coarse_flux is None or bounds is None:
                    raise GraphValidationError("reflux has incomplete flux-register state")
                left, right = bounds
                coarse_integrated_left = dt * coarse_flux[left]
                coarse_integrated_right = dt * coarse_flux[right]
                coarse_new[(left - 1) % cells] -= (
                    fine_integrated_left - coarse_integrated_left
                ) / dxc
                coarse_new[right % cells] += (
                    fine_integrated_right - coarse_integrated_right
                ) / dxc
            elif node.kind == "AverageDown":
                if coarse_new is None or fine is None or bounds is None:
                    raise GraphValidationError("average-down has incomplete level state")
                left, right = bounds
                coarse_new[left:right] = fine.reshape(right - left, ratio).mean(axis=1)
        if coarse_new is None:
            raise GraphValidationError("integrator graph did not advance level 0")
        return AMRState(coarse_new, fine, state.fine_coarse_bounds)

    def _mass(self, state: AMRState) -> float:
        length = self.simulation.domain.upper[0] - self.simulation.domain.lower[0]
        dxc = length / state.coarse.size
        if state.fine is None or state.fine_coarse_bounds is None:
            included = np.ones(state.coarse.shape, dtype=np.uint8)
            return self.diagnostic.native.composite_mass(state.coarse, included, dxc)
        left, right = state.fine_coarse_bounds
        coarse_mask = np.ones(state.coarse.shape, dtype=np.uint8)
        coarse_mask[left:right] = 0
        coarse_mass = self.diagnostic.native.composite_mass(
            state.coarse, coarse_mask, dxc
        )
        fine_mass = self.diagnostic.native.composite_mass(
            state.fine,
            np.ones(state.fine.shape, dtype=np.uint8),
            dxc / self.simulation.amr.refinement_ratio,
        )
        return coarse_mass + fine_mass

    def _record_diagnostic(
        self, *, state: AMRState, step: int, time: float, initial_mass: float
    ) -> None:
        mass = self._mass(state)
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
        state: AMRState,
        step: int,
        time: float,
        initial_mass: float,
    ) -> None:
        destination = self.simulation.output_directory / f"chk{step:05d}"
        if self.rank == 0:
            path = write_checkpoint(
                destination,
                simulation=self.simulation,
                compiled=self.compiled,
                state=state,
                coarse_step=step,
                time=time,
                initial_mass=initial_mass,
                diagnostics=self.diagnostics,
                steering_log=self.steering_log,
            )
        else:
            path = destination
        if self._comm is not None:
            self._comm.barrier()
        if self._amr_core is not None:
            for level, multifab in sorted(self._amr_core.state_old.items()):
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
            state = self._initialize_state()
            step = 0
            time = 0.0
            initial_mass = self._mass(state)
            self._record_diagnostic(
                state=state, step=step, time=time, initial_mass=initial_mass
            )
        else:
            restored = load_checkpoint(
                restart, simulation=self.simulation, compiled=self.compiled
            )
            state = AMRState(
                coarse=restored["coarse"],
                fine=restored["fine"],
                fine_coarse_bounds=restored["fine_bounds"],
            )
            step = int(restored["header"]["coarse_step"])
            time = float(restored["header"]["time"])
            initial_mass = float(restored["header"]["initial_mass"])
            self.steering_log = list(restored["steering_log"])
            self.diagnostics = list(restored["diagnostics"])
            self._replay_steering()
            self._create_amrex_hierarchy()
            self._sync_state_to_amrex(state)

        length = self.simulation.domain.upper[0] - self.simulation.domain.lower[0]
        dxc = length / state.coarse.size
        epsilon = 16.0 * np.finfo(np.float64).eps * max(1.0, stop_time)
        while time < stop_time - epsilon and not self._stop_requested:
            velocity = float(self.operator.parameters["velocity"][0])
            cfl = float(self.operator.parameters["cfl"])
            dt = self.operator.native.dt_constraint(dxc, velocity, cfl)
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError(f"operator produced invalid timestep {dt}")
            dt = min(dt, stop_time - time)
            self.dt_history.append(dt)
            state = self._coarse_step(state, dt)
            self._sync_state_to_amrex(state)
            time += dt
            step += 1
            for node in self.compiled.execution_plan.nodes:
                if node.kind == "Diagnostics":
                    interval = int(self.diagnostic.parameters["every"])
                    if step % interval == 0:
                        self._record_diagnostic(
                            state=state,
                            step=step,
                            time=time,
                            initial_mass=initial_mass,
                        )
                elif node.kind == "SteeringSafePoint":
                    safe_point = SafePoint(node.metadata["safe_point"])
                    status = Status(step, time, safe_point)
                    for command in self._commands(status):
                        self._apply_command(command, status)
                elif node.kind == "OptionalCheckpoint" and self._checkpoint_requested:
                    self._checkpoint(state, step, time, initial_mass)
        return RunResult(
            final_time=time,
            coarse_steps=step,
            state=state,
            diagnostics=self.diagnostics,
            dt_history=self.dt_history,
            steering_log=self.steering_log,
            checkpoints=self.checkpoints,
        )

    def run(self, *, stop_time: float, restart: str | Path | None = None) -> RunResult:
        self._start_amrex()
        try:
            return self._run_impl(stop_time=stop_time, restart=restart)
        finally:
            self._shutdown_amrex()
