#!/usr/bin/env python3
"""Run the 2D PyQuokka vortex beside AMReX Advection_AmrCore."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pyquokka as qk


def make_simulation(output: Path) -> qk.Simulation:
    simulation = qk.Simulation(
        dimension=2,
        domain=qk.Domain(
            cells=(64, 64),
            lower=(0.0, 0.0),
            upper=(1.0, 1.0),
            periodic=(True, True),
        ),
        amr=qk.AMR(
            max_level=2,
            refinement_ratio=2,
            subcycling=True,
            max_grid_size=16,
            regrid_interval=2,
        ),
        output_directory=output,
        plot_interval=1,
    )
    advection = simulation.add(
        "org.pyquokka.advection:vortex_godunov", cfl=0.7
    )
    simulation.set_integrator(
        "org.pyquokka.integrator:subcycled_forward_euler"
    )
    simulation.add_diagnostic(
        "org.pyquokka.diagnostic:conserved_mass",
        field=advection.scalar,
        every=1,
    )

    @simulation.initial_condition(advection.scalar)
    def initialize(ctx):
        for block in ctx.blocks():
            x = block.cell_centers(0)
            y = block.cell_centers(1)
            block.array[...] = 1.0 + ctx.xp.exp(
                -((x - 0.5) ** 2 + (y - 0.75) ** 2) / 0.01
            )

    @simulation.refinement_policy(field=advection.scalar)
    def refine(ctx):
        thresholds = (1.01, 1.1, 1.5)
        for block in ctx.blocks():
            block.tag_where(block.array > thresholds[ctx.level])

    return simulation


def rename_single_plot_variable(plotfile: Path, name: str) -> None:
    header = plotfile / "Header"
    lines = header.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or lines[1] != "1":
        raise RuntimeError("reference harness expects one plotfile variable")
    lines[2] = name
    header.write_text("\n".join(lines) + "\n", encoding="utf-8")


def first_parenthesized(value: str) -> str:
    depth = 0
    for index, character in enumerate(value):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return value[: index + 1]
    raise RuntimeError("plotfile domain record is malformed")


def extract_coarse_plotfile(source: Path, destination: Path) -> None:
    lines = (source / "Header").read_text(encoding="utf-8").splitlines()
    finest_level = int(lines[5])
    level_count = finest_level + 1
    domain_line = 9
    step_line = domain_line + 1
    dx_line = step_line + 1
    coordinate_line = dx_line + level_count
    boundary_line = coordinate_line + 1
    level_header = boundary_line + 1
    grid_count = int(lines[level_header].split()[1])
    level_end = level_header + 2 + 2 * grid_count + 1
    coarse_header = [
        *lines[:5],
        "0",
        lines[6],
        lines[7],
        "",
        first_parenthesized(lines[domain_line]),
        lines[step_line].split()[0],
        lines[dx_line],
        lines[coordinate_line],
        lines[boundary_line],
        *lines[level_header:level_end],
    ]
    destination.mkdir()
    (destination / "Header").write_text(
        "\n".join(coarse_header) + "\n", encoding="utf-8"
    )
    shutil.copytree(source / "Level_0", destination / "Level_0")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream_executable", type=Path)
    parser.add_argument("upstream_inputs", type=Path)
    parser.add_argument("fcompare", type=Path)
    parser.add_argument("--stop-time", type=float, default=0.1)
    parser.add_argument("--relative-tolerance", type=float, default=2.0e-3)
    parser.add_argument("--absolute-tolerance", type=float, default=5.0e-3)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="pyquokka-vortex-reference-") as raw:
        root = Path(raw)
        result = make_simulation(root / "pyquokka").run(
            stop_time=args.stop_time
        )
        if not result.plotfiles:
            raise RuntimeError("PyQuokka did not write its final plotfile")
        pyquokka_plot = result.plotfiles[-1]
        rename_single_plot_variable(pyquokka_plot, "phi")

        prefix = root / "amrex-plt"
        completed = subprocess.run(
            [
                str(args.upstream_executable.resolve()),
                str(args.upstream_inputs.resolve()),
                f"stop_time={args.stop_time}",
                "max_step=1000",
                f"amr.plot_file={prefix}",
                "amr.plot_int=1000",
                "amr.chk_int=-1",
            ],
            cwd=args.upstream_inputs.resolve().parent,
            check=True,
            capture_output=True,
            text=True,
        )
        matches = re.findall(r"Sum\(Phi\) = ([0-9.eE+-]+)", completed.stdout)
        if not matches:
            raise RuntimeError("upstream run did not report its conserved sum")
        upstream_sum = float(matches[-1])
        pyquokka_mass = result.diagnostics[-1]["values"]["mass"]
        relative_mass_difference = abs(pyquokka_mass * 4096 - upstream_sum) / abs(
            upstream_sum
        )
        if relative_mass_difference > 5.0e-6:
            raise RuntimeError(
                "PyQuokka and upstream conserved sums differ by "
                f"{relative_mass_difference:.3e}"
            )

        upstream_plot = Path(f"{prefix}{result.coarse_steps:05d}")
        upstream_coarse = root / "amrex-coarse"
        pyquokka_coarse = root / "pyquokka-coarse"
        extract_coarse_plotfile(upstream_plot, upstream_coarse)
        extract_coarse_plotfile(pyquokka_plot, pyquokka_coarse)
        comparison = subprocess.run(
            [
                str(args.fcompare.resolve()),
                "--rel_tol",
                str(args.relative_tolerance),
                "--abs_tol",
                str(args.absolute_tolerance),
                str(upstream_coarse),
                str(pyquokka_coarse),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        print(comparison.stdout, end="")
        if comparison.stderr:
            print(comparison.stderr, end="")
        if comparison.returncode != 0:
            raise RuntimeError("fcompare rejected the vortex plotfiles")
        print(f"relative conserved-sum difference: {relative_mass_difference:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
