r"""Render a Python case or piped Execution Plan JSON as offline HTML.

    python3 scripts/execution_flowchart.py --case examples/advection_amr.py --open plan.html

    pyquokka inspect examples/advection_amr.py --stage execution | \
        python3 scripts/execution_flowchart.py --open plan.html
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import webbrowser

# Keep the JSON pipe usable with a standalone Python, without installing PyQuokka.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/pyquokka/graph"))
from flowchart import render_flowchart


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="HTML file to write")
    parser.add_argument("--case", help="inspect this Python case instead of reading JSON from stdin")
    parser.add_argument("--open", action="store_true", help="open in the default browser")
    args = parser.parse_args()
    try:
        if args.case:
            command = ["pyquokka", "inspect", args.case, "--stage", "execution"]
            plan = json.loads(subprocess.check_output(command))
        else:
            plan = json.load(sys.stdin)
    except FileNotFoundError:
        parser.error("could not find pyquokka on PATH")
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode)
    except json.JSONDecodeError as exc:
        parser.error(f"expected JSON from pyquokka inspect --stage execution: {exc}")
    if not isinstance(plan, dict) or not plan.get("bound_nodes"):
        parser.error("expected bound_nodes from pyquokka inspect --stage execution")

    args.output.write_text(render_flowchart(plan, args.case), encoding="utf-8")
    if args.open:
        webbrowser.open(args.output.resolve().as_uri())


if __name__ == "__main__":
    main()
