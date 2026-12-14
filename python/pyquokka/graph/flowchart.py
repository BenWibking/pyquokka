"""Render a canonical Execution Plan as a self-contained HTML document."""

from datetime import datetime
from html import escape
import json
from pathlib import Path
from typing import Any


def render_flowchart(plan: dict[str, Any], case: str | None = None) -> str:
    # Case mode renders immediately after compilation. Piped JSON has no compile time.
    now = datetime.now().astimezone()
    label = "Compiled" if case else "Rendered"
    timestamp = (
        f'{label} <time datetime="{now.isoformat(timespec="seconds")}">'
        f'{now:%Y-%m-%d %H:%M:%S %z}</time>'
    )
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    # A literal </script> in a parameter must not close the JSON data block.
    data = json.dumps(plan, allow_nan=False, sort_keys=True).replace("<", r"\u003c")
    title = heading = "Execution Plan"
    if case:
        case = escape(case)
        title = f"Execution Plan for {case}"
        heading = f"Execution Plan for <code>{case}</code>"
    # Replace in reverse document order so case and plan text stay literal.
    page = page.replace("__PLAN__", data).replace("__TIMESTAMP__", timestamp, 1)
    page = page.replace("__HEADING__", heading, 1)
    return page.replace("__TITLE__", title, 1)
