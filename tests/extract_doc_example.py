#!/usr/bin/env python3
"""Extract the Quokka translation example from docs/plugin-authoring.md.

Writes each C++ block of the section to its own file so that
tests/cpp/test_doc_example.cpp compiles exactly the code the page shows. Each
file starts with a #line directive, so compiler errors point at the page.
"""

from __future__ import annotations

from pathlib import Path
import sys

SECTION = "## Translating a Quokka `ParallelFor` kernel"
# One name per C++ block, in page order.
BLOCKS = ("minmod", "quokka_kernel", "views", "pyquokka_kernel", "registration")


def extract(page: Path) -> list[str]:
    blocks: list[str] = []
    current: list[str] | None = None
    in_section = False
    for number, line in enumerate(page.read_text().splitlines(), start=1):
        if current is not None:
            if line == "```":
                blocks.append("\n".join(current) + "\n")
                current = None
            else:
                current.append(line)
        elif line.startswith("## "):
            in_section = line == SECTION
        elif in_section and line == "```cpp":
            current = [f'#line {number + 1} "{page.as_posix()}"']
    if len(blocks) != len(BLOCKS):
        raise SystemExit(
            f"{page}: expected {len(BLOCKS)} C++ blocks under {SECTION!r}, found "
            f"{len(blocks)}; update tests/extract_doc_example.py and "
            "tests/cpp/test_doc_example.cpp together with the page"
        )
    return blocks


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: extract_doc_example.py <page.md> <output_dir>", file=sys.stderr)
        return 2
    output = Path(argv[2])
    output.mkdir(parents=True, exist_ok=True)
    for name, code in zip(BLOCKS, extract(Path(argv[1]))):
        (output / f"{name}.inc").write_text(code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
