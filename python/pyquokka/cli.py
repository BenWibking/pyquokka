from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any

from .canonical import canonical_json
from .checkpoint import verify_checkpoint
from .graph.inspect import inspect_compiled
from .plugins import (
    PluginManager,
    discover_plugin_distributions,
    load_plugin,
    read_embedded_manifest,
    sdk_identity,
)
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


def _plugin_rows(load: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for distribution in discover_plugin_distributions():
        if load:
            plugin = load_plugin(distribution)
            rows.append(
                {
                    "distribution": distribution.distribution_name,
                    "library": str(distribution.library),
                    "manifest": plugin.manifest,
                    "dso_sha256": plugin.dso_sha256,
                    "sdk_identity_match": True,
                    "loadable": True,
                    "components": sorted(plugin.components),
                }
            )
        else:
            manifest = read_embedded_manifest(distribution.library)
            rows.append(
                {
                    "distribution": distribution.distribution_name,
                    "plugin_id": manifest["plugin_id"],
                    "library": str(distribution.library),
                }
            )
    return rows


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

    plugins = subcommands.add_parser("plugins")
    plugin_commands = plugins.add_subparsers(dest="plugin_command", required=True)
    plugin_commands.add_parser("list")
    plugin_inspect = plugin_commands.add_parser("inspect")
    plugin_inspect.add_argument("plugin_id")
    plugin_commands.add_parser("doctor")
    plugin_commands.add_parser("freeze")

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
        if result is not None and (getattr(result, "coarse_steps", None) is not None):
            print(
                json.dumps(
                    {
                        "coarse_steps": result.coarse_steps,
                        "final_time": result.final_time,
                        "final_mass": result.diagnostics[-1]["mass"],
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
    if args.command == "plugins":
        if args.plugin_command == "list":
            print(json.dumps(_plugin_rows(load=False), indent=2, sort_keys=True))
            return 0
        if args.plugin_command == "doctor":
            print(json.dumps(_plugin_rows(load=True), indent=2, sort_keys=True))
            return 0
        if args.plugin_command == "inspect":
            matches = [
                row
                for row in _plugin_rows(load=True)
                if row["manifest"]["plugin_id"] == args.plugin_id
                or args.plugin_id in row["components"]
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"expected one installed plugin matching {args.plugin_id!r}; found {len(matches)}"
                )
            print(json.dumps(matches[0], indent=2, sort_keys=True))
            return 0
        if args.plugin_command == "freeze":
            print(
                canonical_json(
                    {
                        "sdk": sdk_identity(),
                        "plugins": PluginManager().software_records(),
                    }
                )
            )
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

