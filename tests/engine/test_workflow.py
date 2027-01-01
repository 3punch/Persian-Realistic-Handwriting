from __future__ import annotations

from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "render.yml"


def test_workflow_is_present_and_cpu_only():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "runs-on: ubuntu-24.04" in text
    assert "libraqm0" in text and "fonts-noto-core" in text
    assert "python -m pip install -r requirements.txt" in text
    assert "python -m pytest tests/test_styles.py tests/engine -q" in text
    assert "python -m handwriting_engine" in text
    assert "actions/upload-artifact@v4" in text
    assert "output/*.png" in text
    for style in ("classic", "compact", "wide", "soft", "exam-paper"):
        assert style in text
    assert "workflow_dispatch" in text
