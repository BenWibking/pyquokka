#!/usr/bin/env python3
"""Verify nominal Quantity wrappers compile with zero call overhead."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_function_instructions(asm_text: str, symbol: str) -> list[str]:
    """Extract normalized machine instructions for an extern "C" symbol."""
    # Match both ELF (`symbol:`) and Mach-O (`_symbol: ; @symbol`) function labels.
    start_re = re.compile(rf"^_?{re.escape(symbol)}:(?:\s|$)")
    lines = asm_text.splitlines()
    in_fn = False
    instructions: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not in_fn:
            if start_re.match(line):
                in_fn = True
            continue
        # Strip trailing comments before inspecting labels/instructions.
        code = re.split(r"\s*(?://|;|#)", line, maxsplit=1)[0].strip()
        if not code:
            continue
        # Stop at next non-local label or explicit function end directive.
        if code.startswith(".cfi_endproc") or code.startswith(".size"):
            break
        if (
            code.endswith(":")
            and not code.startswith(".")
            and not code.startswith("L")
        ):
            break
        if code.startswith(".") or code.endswith(":"):
            continue
        instructions.append(code)
    return instructions


def main(argv: list[str]) -> int:
    if len(argv) < 5:
        print(
            "usage: check_zero_overhead.py <cxx> <source.cpp> <spacedim> <include_dir> [<include_dir> ...]",
            file=sys.stderr,
        )
        return 2

    cxx = argv[1]
    source = argv[2]
    spacedim = argv[3]
    include_dirs: list[str] = []
    for raw in argv[4:]:
        for part in raw.split(";"):
            part = part.strip()
            if part:
                include_dirs.append(part)

    with tempfile.TemporaryDirectory(prefix="pyquokka-zero-overhead-") as tmp:
        asm_path = Path(tmp) / "kernel.s"
        cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-S",
            f"-DAMREX_SPACEDIM={spacedim}",
            f"-DPYQUOKKA_SPACEDIM={spacedim}",
            *[f"-I{inc}" for inc in include_dirs],
            source,
            "-o",
            str(asm_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("Failed to compile zero-overhead kernel:", file=sys.stderr)
            print(result.stderr, file=sys.stderr)
            return result.returncode
        asm_text = asm_path.read_text(encoding="utf-8")

    pairs = [
        ("hydro_pressure", "raw_hydro_pressure_kernel", "typed_hydro_pressure_kernel"),
        ("flux_view", "raw_flux_view_kernel", "typed_flux_view_kernel"),
        ("scratch", "raw_scratch_kernel", "typed_scratch_kernel"),
    ]
    for label, raw_sym, typed_sym in pairs:
        raw_insns = extract_function_instructions(asm_text, raw_sym)
        typed_insns = extract_function_instructions(asm_text, typed_sym)

        if not raw_insns or not typed_insns:
            print(
                f"[{label}] Could not extract instructions "
                f"(raw={len(raw_insns)}, typed={len(typed_insns)})",
                file=sys.stderr,
            )
            return 1

        wrapper_calls = [
            insn for insn in typed_insns if "pyquokka" in insn or "Quantity" in insn
        ]
        if wrapper_calls:
            print(
                f"[{label}] Found un-inlined wrapper references: {wrapper_calls}",
                file=sys.stderr,
            )
            return 1

        # Typed version must match raw instruction count within tiny scheduling slack.
        allowed = max(len(raw_insns) + 4, int(len(raw_insns) * 1.10) + 1)
        if len(typed_insns) > allowed:
            print(
                f"[{label}] Typed kernel has excessive instruction overhead: "
                f"typed={len(typed_insns)} vs raw={len(raw_insns)} (allowed <= {allowed})",
                file=sys.stderr,
            )
            return 1

        print(
            f"zero-overhead check [{label}] passed ({spacedim}D): "
            f"raw={len(raw_insns)} insns, typed={len(typed_insns)} insns, 0 wrapper calls"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
