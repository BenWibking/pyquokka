#!/usr/bin/env python3
"""Verify nominal Quantity wrappers compile with zero call overhead."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_function_items(asm_text: str, symbol: str) -> list[tuple[str, str]]:
    """Return ("label" | "insn", text) items for an extern "C" symbol."""
    # Match both ELF (`symbol:`) and Mach-O (`_symbol: ; @symbol`) function labels.
    start_re = re.compile(rf"^_?{re.escape(symbol)}:(?:\s|$)")
    in_fn = False
    items: list[tuple[str, str]] = []
    for raw in asm_text.splitlines():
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
        if code.endswith(":"):
            if not code.startswith((".", "L")):
                break
            items.append(("label", code[:-1]))
        elif not code.startswith("."):
            items.append(("insn", code))
    return items


def extract_function_instructions(asm_text: str, symbol: str) -> list[str]:
    """Extract normalized machine instructions for an extern "C" symbol."""
    items = extract_function_items(asm_text, symbol)
    return [text for kind, text in items if kind == "insn"]


def innermost_loop_sizes(items: list[tuple[str, str]]) -> list[int]:
    """Instruction count of every innermost CFG loop.

    Builds the intra-function control-flow graph so backward branches to a
    shared epilogue (which return without reaching the branch again) are not
    misclassified as loops.
    """
    n = len(items)
    position = {text: i for i, (kind, text) in enumerate(items) if kind == "label"}
    succ: list[list[int]] = [[] for _ in range(n)]
    pred: list[list[int]] = [[] for _ in range(n)]
    backedges: list[tuple[int, int]] = []

    def add_edge(src: int, dst: int) -> None:
        succ[src].append(dst)
        pred[dst].append(src)

    for i, (kind, text) in enumerate(items):
        if kind == "label":
            if i + 1 < n:
                add_edge(i, i + 1)
            continue
        if re.match(r"(?:rep\s+)?ret\w*(?:\s|$)", text):
            continue
        is_call = bool(re.match(r"(?:callq?|blr?)\s", text))
        is_uncond = bool(re.match(r"(?:jmpq?|br?)\s", text))
        # x86 jumps start with j; Arm branches with b, cb or tb.
        is_branch = not is_call and bool(re.match(r"(?:j|b|cb|tb)", text))
        if is_branch:
            target = position.get(re.split(r"[\s,]+", text)[-1])
            if target is not None:
                add_edge(i, target)
                if target < i:
                    backedges.append((target, i))
        if not is_uncond and i + 1 < n:
            add_edge(i, i + 1)

    def reachable(
        start: int, adj: list[list[int]], stop: int | None = None
    ) -> set[int]:
        seen = {start}
        stack = [start]
        while stack:
            node = stack.pop()
            if node == stop:
                continue
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    by_head: dict[int, set[int]] = {}
    for head, tail in backedges:
        fwd = reachable(head, succ)
        if tail not in fwd:
            continue
        bwd = reachable(tail, pred, stop=head)
        by_head.setdefault(head, set()).update(fwd & bwd)

    loop_bodies = [frozenset(body) for body in by_head.values()]
    innermost = [
        body
        for body in loop_bodies
        if not any(other < body for other in loop_bodies)
    ]
    return sorted(
        sum(items[idx][0] == "insn" for idx in body)
        for body in innermost
    )


def count_calls(instructions: list[str]) -> int:
    return sum(bool(re.match(r"(?:callq?|blr?)\s", insn)) for insn in instructions)


def check_per_cell_overhead(asm_text: str, label: str, spacedim: str) -> bool:
    """Compare what a kernel pair does per cell, ignoring once-per-box setup.

    For a pair that allocates storage, total instruction count is dominated by
    straight-line setup that differs between compilers and runs once per box.
    The loops are what must cost nothing extra. Their number must match too: a
    per-cell branch can stop vectorization, which leaves fewer, smaller loops.
    One instruction of slack per loop covers scheduling.
    """
    raw = extract_function_items(asm_text, f"raw_{label}_kernel")
    typed = extract_function_items(asm_text, f"typed_{label}_kernel")
    raw_loops, typed_loops = innermost_loop_sizes(raw), innermost_loop_sizes(typed)
    if not raw_loops or not typed_loops:
        print(f"[{label}] Could not find the kernel loops", file=sys.stderr)
        return False
    raw_insns = [text for kind, text in raw if kind == "insn"]
    typed_insns = [text for kind, text in typed if kind == "insn"]
    wrapper_calls = [
        insn for insn in typed_insns if "pyquokka" in insn or "Quantity" in insn
    ]
    if wrapper_calls:
        print(
            f"[{label}] Found un-inlined wrapper references: {wrapper_calls}",
            file=sys.stderr,
        )
        return False
    raw_calls = count_calls(raw_insns)
    typed_calls = count_calls(typed_insns)
    same_loops = len(typed_loops) == len(raw_loops) and all(
        typed_size <= raw_size + 1
        for raw_size, typed_size in zip(raw_loops, typed_loops)
    )
    if not same_loops or typed_calls > raw_calls:
        print(
            f"[{label}] Typed kernel adds per-cell work or calls: loop sizes "
            f"typed={typed_loops} vs raw={raw_loops}, calls typed={typed_calls} "
            f"vs raw={raw_calls}",
            file=sys.stderr,
        )
        return False
    print(
        f"zero-overhead check [{label}] passed ({spacedim}D): loop sizes "
        f"raw={raw_loops}, typed={typed_loops}, calls raw={raw_calls}, "
        f"typed={typed_calls}"
    )
    return True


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
    passed = [
        check_per_cell_overhead(asm_text, label, spacedim)
        for label in ("scratch", "family", "family_scratch")
    ]
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
