"""Exercise the offline Execution Plan viewer without launching a desktop browser."""

from datetime import datetime
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from pyquokka import cli
from pyquokka._backend import native_backend
from pyquokka.graph import flowchart
from pyquokka.graph.flowchart import render_flowchart


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = {1: "advection_amr.py", 2: "hydro_richtmeyer_meshkov.py"}
    source = Path(__file__).resolve().parents[1] / "examples" / name[native_backend().spacedim]
    path = Path("test case.py")
    path.write_bytes(source.read_bytes())
    return path


def test_flowchart_opens_compiled_plan(case, monkeypatch, capsys, tmp_path):
    temp_dir = tmp_path / "temporary files"
    temp_dir.mkdir()
    monkeypatch.setattr(cli.tempfile, "tempdir", str(temp_dir))
    browser = Mock(return_value=True)
    monkeypatch.setattr(cli.webbrowser, "open", browser)
    assert cli.main(["flowchart", str(case)]) == 0
    (output,) = temp_dir.glob("*.html")
    assert not list(tmp_path.glob("*.html"))
    browser.assert_called_once_with(output.as_uri())
    assert str(output) in capsys.readouterr().out
    page = output.read_text(encoding="utf-8")
    assert "<h1>Execution Plan for <code>test case.py</code></h1>" in page
    data = page.split('<script type="application/json" id="plan">')[1].split("</script>")[0]
    assert cli.main(["inspect", str(case), "--stage", "execution"]) == 0
    assert json.loads(data) == json.loads(capsys.readouterr().out)


def test_flowchart_no_open_and_unavailable_browser(case, monkeypatch, capsys):
    instant = datetime(2026, 12, 14, 12, 34, 56).astimezone()
    clock = Mock()
    clock.now.return_value = instant
    monkeypatch.setattr(flowchart, "datetime", clock)
    browser = Mock(return_value=False)
    monkeypatch.setattr(cli.webbrowser, "open", browser)
    args = ["flowchart", str(case), "-o", "custom.html"]
    assert cli.main([*args, "--no-open"]) == 0
    browser.assert_not_called()
    saved = Path("custom.html").read_bytes()
    assert f'Compiled <time datetime="{instant.isoformat()}">{instant:%Y-%m-%d %H:%M:%S %z}</time>' in saved.decode()
    assert cli.main(args) == 0
    browser.assert_called_once()
    assert "Open the HTML file manually" in capsys.readouterr().err
    assert Path("custom.html").read_bytes() == saved


def test_flowchart_rejects_overwriting_case(case):
    original = case.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        cli.main(["flowchart", str(case), "--output", str(case), "--no-open"])
    assert case.read_bytes() == original


def test_flowchart_escapes_case_and_plan_text():
    page = render_flowchart({"name": "</script><b>"}, "example & <test>.py")
    assert "<code>example &amp; &lt;test&gt;.py</code>" in page
    assert "</script><b>" not in page
    assert r"\u003c/script>\u003cb>" in page


def test_piped_plan_does_not_claim_a_compilation_time():
    page = render_flowchart({})
    assert "Rendered <time" in page
    assert "Compiled <time" not in page
