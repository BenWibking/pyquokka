from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any

from .checkpoint import verify_checkpoint
from .graph.inspect import inspect_compiled
from .components import ComponentCatalog, build_identity
from .simulation import Simulation


def _load_case(path: str | Path) -> Simulation:
    case = Path(path).resolve()
    previous = os.environ.get("PYQUOKKA_LOADING_CASE")
    os.environ["PYQUOKKA_LOADING_CASE"] = "1"
    try:
        namespace = runpy.run_path(str(case), run_name="__pyquokka_case__")
    finally:
        if previous is None:
            os.environ.pop("PYQUOKKA_LOADING_CASE", None)
        else:
            os.environ["PYQUOKKA_LOADING_CASE"] = previous
    simulations = [value for value in namespace.values() if isinstance(value, Simulation)]
    unique = {id(value): value for value in simulations}
    if len(unique) != 1:
        raise RuntimeError(f"{case} must define exactly one Simulation")
    simulation = next(iter(unique.values()))
    simulation._script_path = case
    return simulation


def _component_rows(dimension: int | None) -> list[dict[str, Any]]:
    catalog = ComponentCatalog(dimension)
    return [
        {
            "component_id": component_id,
            "kind": component.contract.kind,
        }
        for component_id, component in sorted(catalog.components().items())
    ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pyquokka")
    subcommands = parser.add_subparsers(dest="command", required=True)

    run = subcommands.add_parser("run")
    run.add_argument("case")
    run.add_argument("--stop-time", type=float)
    run.add_argument("--restart")

    inspect = subcommands.add_parser("inspect")
    inspect.add_argument("case")
    inspect.add_argument(
        "--stage", choices=("semantic", "resolved", "execution", "memory"), required=True
    )

    components = subcommands.add_parser("components")
    component_commands = components.add_subparsers(
        dest="component_command", required=True
    )
    component_list = component_commands.add_parser("list")
    component_inspect = component_commands.add_parser("inspect")
    component_inspect.add_argument("component_id")
    for command in (component_list, component_inspect):
        command.add_argument("--dimension", type=int, choices=(1, 2))

    checkpoint = subcommands.add_parser("checkpoint")
    checkpoint_commands = checkpoint.add_subparsers(
        dest="checkpoint_command", required=True
    )
    verify = checkpoint_commands.add_parser("verify")
    verify.add_argument("checkpoint")
    verify.add_argument("--case")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        simulation = _load_case(args.case)
        requested = simulation._requested_run
        stop_time = args.stop_time or (requested[0] if requested else None)
        restart = args.restart or (requested[1] if requested else None)
        if stop_time is None:
            raise RuntimeError("no stop_time was provided by the case or CLI")
        result = simulation.run(stop_time=stop_time, restart=restart)
        if (
            result is not None
            and result.is_io_processor
            and getattr(result, "coarse_steps", None) is not None
        ):
            print(
                json.dumps(
                    {
                        "coarse_steps": result.coarse_steps,
                        "final_time": result.final_time,
                        "plan_sha256": simulation.compile().plan_hash,
                    },
                    sort_keys=True,
                )
            )
        return 0
    if args.command == "inspect":
        simulation = _load_case(args.case)
        print(inspect_compiled(simulation.compile(), args.stage))
        return 0
    if args.command == "components":
        if args.component_command == "list":
            print(json.dumps(_component_rows(args.dimension), indent=2, sort_keys=True))
            return 0
        if args.component_command == "inspect":
            matches = [
                row
                for row in _component_rows(args.dimension)
                if row["component_id"] == args.component_id
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"expected one compiled component matching "
                    f"{args.component_id!r}; found {len(matches)}"
                )
            record = matches[0]
            record["build"] = build_identity(args.dimension)
            print(json.dumps(record, indent=2, sort_keys=True))
            return 0
    if args.command == "checkpoint" and args.checkpoint_command == "verify":
        if args.case:
            simulation = _load_case(args.case)
            manifest = verify_checkpoint(
                args.checkpoint,
                simulation=simulation,
                compiled=simulation.compile(),
            )
        else:
            manifest = verify_checkpoint(args.checkpoint)
        print(json.dumps({"valid": True, "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
