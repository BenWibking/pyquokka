"""Live and saved steering cases exercised in isolated serial/MPI processes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mpi4py import MPI

import pyquokka as qk

from helpers import make_simulation


def invalid_command(case, advection, diagnostic):
    if case == "parameter_type":
        return qk.SetParameter(advection, "cfl", "invalid")
    if case == "immutable":
        return qk.SetParameter(advection, "velocity", (2.0,))
    if case == "missing_parameter":
        return qk.SetParameter(advection, "missing", 0.5)
    if case == "interval_zero":
        return qk.SetDiagnosticInterval(diagnostic, 0)
    if case == "interval_type":
        return qk.SetDiagnosticInterval(diagnostic, 2.0)
    if case == "interval_target":
        return qk.SetDiagnosticInterval(advection, 2)
    if case == "interval_parameter":
        return qk.SetParameter(diagnostic, "every", 0)
    raise ValueError(case)


def handles(simulation):
    # Reuse the public command interface with the handles already in the case.
    from pyquokka.simulation import ComponentHandle

    return (ComponentHandle(simulation._component_specs[0]),
            ComponentHandle(simulation._component_specs[2]))


def mutate_history(case, events, advection, diagnostic):
    if case in {
        "parameter_type", "immutable", "missing_parameter", "interval_zero",
        "interval_type", "interval_target", "interval_parameter",
    }:
        command = invalid_command(case, advection, diagnostic)
        event = events[1] if case.startswith("interval") else events[0]
        if isinstance(command, qk.SetParameter):
            event.update(command="SetParameter", component=command.component.instance_id,
                         parameter=command.name, new=command.value)
        else:
            event.update(command="SetDiagnosticInterval", component=command.diagnostic.instance_id,
                         new=command.every)
    elif case == "safe_point":
        events[0]["safe_point"] = "BEFORE_COARSE_STEP"
    elif case == "request_safe_point":
        events[-1]["safe_point"] = "BEFORE_COARSE_STEP"
    elif case == "old_value":
        events[0]["old"] = 0.7
    elif case == "broken_chain":
        events.insert(1, dict(events[0], new=0.2))
    elif case == "order":
        events[0], events[1] = events[1], events[0]
    elif case == "same_step_time":
        events[1]["coarse_step"] = events[0]["coarse_step"]
    elif case == "future":
        events[0]["coarse_step"] = 9999
    else:
        raise ValueError(case)


def restart_equivalence(root):
    def simulation(path, stop):
        sim = make_simulation(path)
        advection, diagnostic = handles(sim)

        @sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def steer(status):
            if status.coarse_step != 2:
                return []
            commands = [qk.SetParameter(advection, "cfl", 0.4),
                        qk.SetParameter(advection, "cfl", 0.2),
                        qk.SetDiagnosticInterval(diagnostic, 2),
                        qk.RequestCheckpoint()]
            if stop:
                commands.append(qk.RequestStop())
            return commands
        return sim

    reference = simulation(root / "reference", False).run(stop_time=0.1)
    stopped = simulation(root / "stopped", True).run(stop_time=0.1)
    assert stopped.coarse_steps == 2
    restarted_simulation = simulation(root / "restarted", True)
    restarted = restarted_simulation.run(stop_time=0.1, restart=stopped.checkpoints[0])
    assert restarted.final_time == reference.final_time
    assert restarted.state == reference.state
    assert restarted.diagnostics == reference.diagnostics
    assert restarted.steering_log == stopped.steering_log
    assert restarted.checkpoints == []
    assert restarted.dt_history == reference.dt_history[2:]
    advection, diagnostic = handles(restarted_simulation)
    compiled = restarted_simulation.compile()
    assert compiled.components[advection.instance_id].parameters["cfl"] == 0.2
    assert compiled.components[diagnostic.instance_id].parameters["every"] == 2
    if MPI.COMM_WORLD.rank == 0:
        print("steering restart equivalence passed", flush=True)


def main():
    mode, case = sys.argv[1:]
    root = Path.cwd()
    if mode == "success":
        restart_equivalence(root)
        return
    sim = make_simulation(root / "run", steering=mode == "replay")
    advection, diagnostic = handles(sim)
    if mode == "live":
        @sim.on_safe_point(qk.SafePoint.AFTER_COARSE_STEP)
        def steer(status):
            return [invalid_command(case, advection, diagnostic)]
        sim.run(stop_time=0.1)
    else:
        checkpoint = sim.run(stop_time=0.06).checkpoints[0]
        if MPI.COMM_WORLD.rank == 0:
            path = checkpoint / "SteeringLog.jsonl"
            events = [json.loads(line) for line in path.read_text().splitlines()]
            mutate_history(case, events, advection, diagnostic)
            path.write_text("\n".join(json.dumps(event) for event in events))
            # Metadata inspection does not read these files. If restoration
            # starts before rejecting the history, VisMF encounters this poison.
            for header in checkpoint.glob("Level_*/CellState_old_H"):
                header.write_text("FIELD_DATA_MUST_NOT_BE_READ\n")
        MPI.COMM_WORLD.barrier()
        make_simulation(root / "restart", steering=True).run(
            stop_time=0.1, restart=checkpoint
        )
    print("FATAL_CASE_RETURNED", flush=True)


if __name__ == "__main__":
    main()
