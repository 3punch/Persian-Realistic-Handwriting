"""Stage 3 baseline style test + Stage 4 distinction checks."""

from handwriting_engine.styles import STYLES


def test_five_themes():
    assert len(STYLES) == 5
    assert {"classic", "compact", "wide", "soft", "exam-paper"} == set(STYLES)


def test_themes_are_visually_distinct():
    assert len({s.font_size for s in STYLES.values()}) == 5
    assert len({s.line_gap for s in STYLES.values()}) == 5
    assert len({(s.left, s.right, s.top) for s in STYLES.values()}) == 5
    assert len({s.heading_style for s in STYLES.values()}) == 5
    assert len({s.paper for s in STYLES.values()}) == 5
    for style in STYLES.values():
        assert "DIGITALLY RENDERED" in style.disclosure_text
