from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

from .checkpoint import verify_checkpoint
from .components import ComponentCatalog, build_identity
from .graph.flowchart import render_flowchart
from .graph.inspect import inspect_compiled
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
    simulation._case_label = str(path)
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
    run.add_argument(
        "--json",
        action="store_true",
        help="Emit a single machine-readable JSON summary line instead of human-readable logs.",
    )
    verbosity = run.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress human-readable runtime logs.",
    )
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log every coarse step, timestep limiter, diagnostic records, and state fingerprints.",
    )
    run.add_argument(
        "--log-interval",
        type=int,
        help="Log progress every N coarse steps instead of using automatic time-based throttling.",
    )
    run.add_argument(
        "--profile",
        action="store_true",
        help="Print a phase timing breakdown at the end of the run (and enable AMReX tiny_profiler when compiled in).",
    )

    inspect = subcommands.add_parser("inspect")
    inspect.add_argument("case")
    inspect.add_argument(
        "--stage", choices=("semantic", "resolved", "execution", "memory"), required=True
    )

    flowchart = subcommands.add_parser(
        "flowchart", help="Create and open an interactive HTML Execution Plan."
    )
    flowchart.add_argument("case", help="Python case to compile without running it.")
    flowchart.add_argument(
        "-o",
        "--output",
        type=Path,
        help="HTML file to write (default: a temporary .html file).",
    )
    flowchart.add_argument(
        "--no-open", action="store_true", help="Write the file without opening a browser."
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
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.log_interval is not None and args.log_interval <= 0:
            parser.error("--log-interval must be a positive integer")
        simulation = _load_case(args.case)
        requested = simulation._requested_run or {}
        stop_time = (
            args.stop_time
            if args.stop_time is not None
            else requested.get("stop_time")
        )
        restart = args.restart if args.restart is not None else requested.get("restart")
        if stop_time is None:
            raise RuntimeError("no stop_time was provided by the case or CLI")
        if args.json or args.quiet:
            log_level = "quiet"
        elif args.verbose:
            log_level = "verbose"
        else:
            log_level = requested.get("log_level", "normal")
        log_interval = (
            args.log_interval
            if args.log_interval is not None
            else requested.get("log_interval")
        )
        profile = bool((args.profile or requested.get("profile", False)) and not args.json)
        result = simulation.run(
            stop_time=stop_time,
            restart=restart,
            log_level=log_level,
            log_interval=log_interval,
            profile=profile,
        )
        if (
            args.json
            and result is not None
            and result.is_io_processor
            and getattr(result, "coarse_steps", None) is not None
        ):
            print(
                json.dumps(
                    {
                        "cell_updates": result.cell_updates,
                        "checkpoints": [str(path) for path in result.checkpoints],
                        "coarse_steps": result.coarse_steps,
                        "final_time": result.final_time,
                        "plan_sha256": simulation.compile().plan_hash,
                        "plotfiles": [str(path) for path in result.plotfiles],
                        "stopped_by_steering": result.stopped_by_steering,
                        "wall_time_seconds": result.wall_time_seconds,
                    },
                    sort_keys=True,
                )
            )
        return 0
    if args.command == "inspect":
        simulation = _load_case(args.case)
        print(inspect_compiled(simulation.compile(), args.stage))
        return 0
    if args.command == "flowchart":
        output = args.output
        if output is not None and output.exists() and output.samefile(args.case):
            parser.error("the flowchart output must not overwrite the case file")
        plan = _load_case(args.case).compile().execution_plan.canonical()
        page = render_flowchart(plan, args.case)
        try:
            if output is None:
                # The browser may not read the file until after this process exits.
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", prefix="pyquokka-", suffix=".html", delete=False
                ) as stream:
                    stream.write(page)
                    output = Path(stream.name)
            else:
                output.write_text(page, encoding="utf-8")
        except OSError as exc:
            parser.error(f"could not write flowchart: {exc}")
        output = output.resolve()
        print(f"Wrote {output}")
        if not args.no_open and not webbrowser.open(output.as_uri()):
            print("Could not open a browser. Open the HTML file manually.", file=sys.stderr)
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
