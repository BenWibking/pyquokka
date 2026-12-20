#!/usr/bin/env python3
"""Verify that reads outside a declared Stencil fail to compile.

Compiles tests/cpp/stencil_offset_cases.cpp once with no case selected (the
positive control, which must compile) and once per case, each of which must be
rejected with the expected diagnostic. A case that fails for an unrelated
reason, such as a syntax error, does not count as a pass.
"""

from __future__ import annotations

import subprocess
import sys

OFFSET = "read offset is outside the Stencil declared for this CellReadView"
FACE_OFFSET = (
    "face-relative read offset is outside the Stencil declared for this "
    "CellReadView"
)

# case macro -> substring the compiler diagnostic must contain
CASES = {
    "CASE_CELL_X_BELOW": OFFSET,
    "CASE_CELL_X_ABOVE": OFFSET,
    "CASE_CELL_TRANSVERSE": OFFSET,
    "CASE_CELL_Z": OFFSET,
    "CASE_FACE_BELOW": FACE_OFFSET,
    "CASE_FACE_ABOVE": FACE_OFFSET,
    "CASE_FACE_OTHER_AXIS": FACE_OFFSET,
    "CASE_ZERO_STENCIL_CELL": OFFSET,
    "CASE_ZERO_STENCIL_FACE": FACE_OFFSET,
    "CASE_RAW_INTEGER_INDEX": "no matching member function for call to 'at'",
    "CASE_BINDING_STENCIL_MISMATCH": "CellReadView",
}


def main(argv: list[str]) -> int:
    if len(argv) < 5:
        print(
            "usage: check_stencil_offsets.py <cxx> <source.cpp> <spacedim> "
            "<include_dir> [<include_dir> ...]",
            file=sys.stderr,
        )
        return 2

    cxx, source, spacedim = argv[1], argv[2], argv[3]
    include_dirs = [
        part.strip()
        for raw in argv[4:]
        for part in raw.split(";")
        if part.strip()
    ]
    base = [
        cxx,
        "-std=c++20",
        "-fsyntax-only",
        f"-DAMREX_SPACEDIM={spacedim}",
        *[f"-I{inc}" for inc in include_dirs],
    ]

    control = subprocess.run([*base, source], capture_output=True, text=True)
    if control.returncode != 0:
        print("positive control failed to compile:", file=sys.stderr)
        print(control.stderr, file=sys.stderr)
        return 1

    failures = 0
    for case, expected in CASES.items():
        result = subprocess.run(
            [*base, f"-D{case}", source], capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"[{case}] compiled, but must be rejected", file=sys.stderr)
            failures += 1
        elif expected not in result.stderr:
            print(
                f"[{case}] rejected without the expected diagnostic "
                f"({expected!r}):",
                file=sys.stderr,
            )
            print(result.stderr, file=sys.stderr)
            failures += 1
        else:
            print(f"[{case}] rejected as expected ({spacedim}D)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
