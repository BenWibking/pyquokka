#!/usr/bin/env python3
"""Verify that reads outside a declared Stencil or scratch extent fail to compile.

Compiles tests/cpp/stencil_offset_cases.cpp once with no case selected (the
positive control, which must compile) and once per case, each of which must be
rejected with the expected diagnostic. A case that fails for an unrelated
reason, such as a syntax error, does not count as a pass.

Nearly all of the time goes into parsing the AMReX headers, so they are
precompiled once and shared by every case.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

OFFSET = "read offset is outside the Stencil declared for this CellReadView"
FACE_OFFSET = (
    "face-relative read offset is outside the Stencil declared for this "
    "CellReadView"
)
GROWN_OFFSET = (
    "read offset plus the GrownCell extent is outside the Stencil declared "
    "for this CellReadView"
)
DERIVE_RESULT = (
    "derive_cells kernel must return amrex::GpuTuple of the scratch "
    "quantities, in order"
)
SCRATCH_VIEW = "CellScratch::view<Q> needs a quantity stored in this scratch"
REPEATED_QUANTITY = "CellScratch quantities must have distinct types"
FAMILY_OFFSET = (
    "read offset is outside the Stencil declared for this FamilyReadView"
)
FAMILY_GROWN_OFFSET = (
    "read offset plus the GrownCell extent is outside the Stencil declared "
    "for this FamilyReadView"
)
FAMILY_FACE_OFFSET = (
    "face-relative read offset is outside the Stencil declared for this "
    "FamilyReadView"
)
FAMILY_ALONG_AXIS = "FamilyReadView::along<A, offset> needs a simulated axis"
FAMILY_TAG_INVALID = (
    "Family tag must define a non-null, non-empty static constexpr char const* name"
)
FAMILY_SCRATCH_VIEW = (
    "FamilyCellScratch::view<Q> needs a quantity stored in this scratch"
)
FAMILY_SCRATCH_REPEATED = "FamilyCellScratch quantities must have distinct types"
DERIVE_FAMILY_RESULT = (
    "derive_family_cells kernel must return amrex::GpuTuple of the scratch "
    "quantities, in order"
)
FILL_RESULT = "fill_family_flux kernel must return FluxOf the member quantity"
NO_MATCHING_INDEX = (
    "no viable overloaded operator[]",
    "no viable conversion",
    "no match for",
    "could not convert",
)
DELETED_DIAGNOSTICS = (
    "deleted function",
    "explicitly deleted",
    "use of deleted",
)
INVALID_STENCIL = (
    "CellReadView Stencil must contain 0 on every active axis and be zero "
    "on inactive axes"
)
INVALID_SCRATCH_STENCIL = (
    "Stencil must contain 0 on every active axis and be zero on inactive axes"
)
HLLC_AXIS = "hllc_flux needs a normal along a simulated axis"
PHYSICAL_FLUX_AXIS = "physical_flux needs a normal in {x, y, z}"
COMPONENT_ALONG_AXIS = "component_along<A> needs an axis in {x, y, z}"
ALONG_AXIS = "CellReadView::along<A, offset> needs a simulated axis"
CONVERSION_DIAGNOSTICS = (
    "no viable conversion",
    "cannot initialize",
    "cannot convert",
    "could not convert",
)
PRIVATE_CTOR_DIAGNOSTICS = (
    "private constructor",
    "is private",
)
NO_MATCHING_STORE_DIAGNOSTICS = (
    "no matching member function",
    "no matching function",
    "too many arguments",
)
NO_MEMBER_DIAGNOSTICS = (
    "no member named",
    "has no member named",
)

# case macro -> tuple of (all_required_substrings, any_of_substrings)
# When any_of_substrings is empty, only all_required_substrings are checked.
CASES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "CASE_CELL_X_BELOW": ((OFFSET,), ()),
    "CASE_CELL_X_ABOVE": ((OFFSET,), ()),
    "CASE_CELL_TRANSVERSE": ((OFFSET,), ()),
    "CASE_CELL_Z": ((OFFSET,), ()),
    "CASE_ALONG_ABOVE": ((OFFSET,), ()),
    "CASE_ALONG_OTHER_AXIS": ((), (OFFSET, ALONG_AXIS)),
    "CASE_ALONG_INACTIVE_AXIS": ((ALONG_AXIS,), ()),
    "CASE_ALONG_NEGATIVE_AXIS": ((ALONG_AXIS,), ()),
    "CASE_GROWN_ALONG_NEGATIVE_AXIS": ((ALONG_AXIS,), ()),
    "CASE_INVALID_AXIS_STENCIL": ((INVALID_STENCIL,), ()),
    "CASE_FACE_BELOW": ((FACE_OFFSET,), ()),
    "CASE_FACE_ABOVE": ((FACE_OFFSET,), ()),
    "CASE_FACE_OTHER_AXIS": ((FACE_OFFSET,), ()),
    "CASE_ZERO_STENCIL_CELL": ((OFFSET,), ()),
    "CASE_ZERO_STENCIL_FACE": ((FACE_OFFSET,), ()),
    "CASE_INVALID_STENCIL_RANGE": ((INVALID_STENCIL,), ()),
    "CASE_INACTIVE_AXIS_STENCIL": ((INVALID_STENCIL,), ()),
    "CASE_BINDING_STENCIL_MISMATCH": (
        ("CellReadView",),
        CONVERSION_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_LOOP_CELL": (
        ("LoopCell",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_LOOP_FACE": (
        ("LoopFace",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_RAW_INT_STORE_FLUX": (
        ("store",),
        NO_MATCHING_STORE_DIAGNOSTICS,
    ),
    "CASE_RAW_INT_STORE_RATE": (
        ("store",),
        NO_MATCHING_STORE_DIAGNOSTICS,
    ),
    "CASE_GROWN_CELL_OVERREACH": ((GROWN_OFFSET,), ()),
    "CASE_GROWN_ALONG_OVERREACH": ((GROWN_OFFSET,), ()),
    "CASE_GROWN_CELL_EXTENT": ((GROWN_OFFSET,), ()),
    "CASE_GROWN_CELL_TRANSVERSE": ((GROWN_OFFSET,), ()),
    "CASE_GROWN_CELL_STORE_RATE": (
        ("LoopCell",),
        CONVERSION_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_GROWN_CELL": (
        ("GrownCell",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_CELL_READ_VIEW": (
        ("CellReadView",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_FACE_FLUX_VIEW": (
        ("FaceFluxView",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_CELL_RATE_VIEW": (
        ("CellRateView",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_DIAGNOSTIC_CELL": (
        ("DiagnosticCell",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_DIAGNOSTIC_SCALAR_VIEW": (
        ("DiagnosticScalarView",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_DIAGNOSTIC_LEVEL_BY_POSITION": (
        ("level",),
        NO_MEMBER_DIAGNOSTICS,
    ),
    "CASE_DIAGNOSTIC_INCLUDED_RAW": (
        ("included",),
        NO_MEMBER_DIAGNOSTICS,
    ),
    "CASE_INVALID_SCRATCH_RANGE": ((INVALID_SCRATCH_STENCIL,), ()),
    "CASE_INACTIVE_AXIS_SCRATCH": ((INVALID_SCRATCH_STENCIL,), ()),
    "CASE_HLLC_INACTIVE_AXIS": ((HLLC_AXIS,), ()),
    "CASE_HLLC_NEGATIVE_AXIS": ((HLLC_AXIS,), ()),
    "CASE_PHYSICAL_FLUX_INVALID_AXIS": ((PHYSICAL_FLUX_AXIS,), ()),
    "CASE_COMPONENT_ALONG_INVALID_AXIS": ((COMPONENT_ALONG_AXIS,), ()),
    "CASE_CONSTRUCT_CELL_SCRATCH": (
        ("CellScratch",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_SCRATCH_VIEW_FROM_TEMPORARY": (
        ("view",),
        DELETED_DIAGNOSTICS,
    ),
    "CASE_SCRATCH_VIEW_MISSING": ((SCRATCH_VIEW,), ()),
    "CASE_SCRATCH_REPEATED_QUANTITY": ((REPEATED_QUANTITY,), ()),
    "CASE_SCRATCH_VIEW_BY_POSITION": (
        ("view",),
        NO_MATCHING_STORE_DIAGNOSTICS,
    ),
    "CASE_PER_AXIS_BY_POSITION": (
        (),
        ("does not provide a subscript operator", "operator[]"),
    ),
    "CASE_PER_AXIS_BEYOND_LAST": (
        ("PerAxis::along<A> needs an axis that has a value",),
        (),
    ),
    "CASE_PER_AXIS_TOO_MANY": (
        ("PerAxis holds at most one value per coordinate axis (x, y, z)",),
        (),
    ),
    "CASE_SCRATCH_FACE_ABOVE": ((FACE_OFFSET,), ()),
    "CASE_DERIVE_WRONG_RESULT": ((DERIVE_RESULT,), ()),
    "CASE_FAMILY_OFFSET": ((FAMILY_OFFSET,), ()),
    "CASE_FAMILY_FACE_OFFSET": ((FAMILY_FACE_OFFSET,), ()),
    "CASE_FAMILY_RAW_INDEX": (("at",), NO_MATCHING_STORE_DIAGNOSTICS),
    "CASE_FAMILY_OTHER_INDEX": (("at",), NO_MATCHING_STORE_DIAGNOSTICS),
    "CASE_FAMILY_PARAMETER_RAW_INDEX": (("FamilyIndex",), NO_MATCHING_INDEX),
    "CASE_CONSTRUCT_FAMILY_INDEX": (("FamilyIndex",), PRIVATE_CTOR_DIAGNOSTICS),
    "CASE_CONSTRUCT_FAMILY": (("Family",), PRIVATE_CTOR_DIAGNOSTICS),
    "CASE_CONSTRUCT_FAMILY_READ_VIEW": (
        ("FamilyReadView",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_FAMILY_FLUX_VIEW": (
        ("FamilyFaceFluxView",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_FAMILY_DIRECTIONAL_FLUX_VIEW": (
        ("FamilyDirectionalFluxView",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_FAMILY_VALUES": (
        ("FamilyValues",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_CONSTRUCT_FAMILY_CELL_SCRATCH": (
        ("FamilyCellScratch",),
        PRIVATE_CTOR_DIAGNOSTICS,
    ),
    "CASE_FAMILY_SCRATCH_VIEW_FROM_TEMPORARY": (
        ("view",),
        DELETED_DIAGNOSTICS,
    ),
    "CASE_FAMILY_SCRATCH_VIEW_MISSING": ((FAMILY_SCRATCH_VIEW,), ()),
    "CASE_FAMILY_SCRATCH_REPEATED_QUANTITY": ((FAMILY_SCRATCH_REPEATED,), ()),
    "CASE_FAMILY_GROWN_OVERREACH": ((FAMILY_GROWN_OFFSET,), ()),
    "CASE_DERIVE_FAMILY_WRONG_RESULT": ((DERIVE_FAMILY_RESULT,), ()),
    "CASE_FAMILY_TAG_NULL": ((FAMILY_TAG_INVALID,), ()),
    "CASE_FAMILY_TAG_EMPTY": ((FAMILY_TAG_INVALID,), ()),
    "CASE_FAMILY_PARAMETER_MUTABLE_AT": (
        ("mutable_at",),
        DELETED_DIAGNOSTICS,
    ),
    "CASE_FAMILY_ALONG_INACTIVE_AXIS": ((FAMILY_ALONG_AXIS,), ()),
    "CASE_FAMILY_STORE": (("store",), ("no member named", "has no member")),
    "CASE_FILL_WRONG_RESULT": ((FILL_RESULT,), ()),
}


def diagnostic_matches(
    stderr: str,
    required: tuple[str, ...],
    any_of: tuple[str, ...],
) -> bool:
    if not all(token in stderr for token in required):
        return False
    if any_of and not any(token in stderr for token in any_of):
        return False
    return True


def precompile_headers(
    base: list[str], source: str, directory: Path
) -> tuple[list[str], str]:
    """Precompile unconditional top-level headers ``source`` includes.

    Both GCC and Clang replace ``-include prefix.hpp`` by ``prefix.hpp.gch``
    when it exists beside the header and matches the command line. Headers
    inside ``#if`` blocks are left to each case's own compile.
    """
    includes: list[str] = []
    depth = 0
    for line in Path(source).read_text().splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("#if", "#ifdef", "#ifndef")):
            depth += 1
        elif stripped.startswith("#endif"):
            depth = max(0, depth - 1)
        elif depth == 0 and stripped.startswith("#include"):
            includes.append(line)
    prefix = directory / "prefix.hpp"
    prefix.write_text("#pragma once\n" + "\n".join(includes) + "\n")
    compiler, *flags = base
    result = subprocess.run(
        [compiler, *flags, "-x", "c++-header", str(prefix), "-o", f"{prefix}.gch"],
        capture_output=True,
        text=True,
    )
    return ["-include", str(prefix)] if result.returncode == 0 else [], result.stderr


def compile_case(
    base: list[str], source: str, macro: str | None
) -> subprocess.CompletedProcess[str]:
    define = [] if macro is None else ["-DSTENCIL_NEGATIVE_CASE", f"-D{macro}"]
    cmd = [*base, "-fsyntax-only", *define, source]
    return subprocess.run(cmd, capture_output=True, text=True)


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
        f"-DAMREX_SPACEDIM={spacedim}",
        *[f"-I{inc}" for inc in include_dirs],
    ]

    jobs: list[str | None] = [None, *CASES.keys()]
    max_workers = min(len(jobs), max(1, os.cpu_count() or 1), 4)
    with (
        tempfile.TemporaryDirectory() as directory,
        ThreadPoolExecutor(max_workers=max_workers) as pool,
    ):
        use_headers, errors = precompile_headers(base, source, Path(directory))
        if not use_headers:
            print("headers failed to precompile:", file=sys.stderr)
            print(errors, file=sys.stderr)
            return 1
        cases = [*base, *use_headers]
        results = list(
            pool.map(lambda macro: compile_case(cases, source, macro), jobs)
        )

    control = results[0]
    if control.returncode != 0:
        print("positive control failed to compile:", file=sys.stderr)
        print(control.stderr, file=sys.stderr)
        return 1

    failures = 0
    for (case, (required, any_of)), result in zip(CASES.items(), results[1:]):
        if result.returncode == 0:
            print(f"[{case}] compiled, but must be rejected", file=sys.stderr)
            failures += 1
        elif not diagnostic_matches(result.stderr, required, any_of):
            expected = list(required)
            if any_of:
                expected.append(f"one of {any_of!r}")
            print(
                f"[{case}] rejected without the expected diagnostic "
                f"({', '.join(expected)}):",
                file=sys.stderr,
            )
            print(result.stderr, file=sys.stderr)
            failures += 1
        else:
            print(f"[{case}] rejected as expected ({spacedim}D)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
