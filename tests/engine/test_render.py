from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import pytest
from PIL import Image

from handwriting_engine import __version__, render_pages
from handwriting_engine.cli import main as cli_main
from handwriting_engine.math import MathRenderWarning
from handwriting_engine.renderer import PAGE_H, PAGE_W, RenderOptions
from handwriting_engine.styles import STYLES

PERSIAN = """# یادداشت فارسی

الگوریتم دایکسترا کوتاه‌ترین مسیر را در گرافی با وزن‌های نامنفی پیدا می‌کند.
عدد ۱۲۳ و نقطهٔ اعشار ۳٫۱۴ با علائم،؛؟ و «نقل قول» به‌درستی نمایش داده می‌شوند.

نکته: برای گراف دارای یال منفی، این الگوریتم مناسب نیست.
"""

ENGLISH = """# Algorithm Notes

Dijkstra's algorithm finds the shortest path from a source vertex in a graph
with non-negative edge weights. Complexity: O((V + E) log V).

```python
def dijkstra(graph, source):
    return {source: 0}
```
"""

MIXED = """# یادداشت ترکیبی

الگوریتم Dijkstra در گرافی با وزن‌های (non-negative weights) کار می‌کند و پیچیدگی آن O((V + E) log V) است.
This English sentence stays LTR inside a mixed document with فارسی و اعداد ۴۲.

نتیجه: $E = mc^2$ و $\\sqrt{x^2 + y^2}$.
"""

FORMULAS = r"""# فرمول‌ها

Inline: $x^2 + y_i = \alpha$, $\frac{a}{b}$, $\sqrt{x+1}$, $\sum_{i=1}^{n} i$, $\int_0^\infty e^{-x} dx$.

$$\sum_{i=1}^{n} i = \frac{n(n+1)}{2}$$

$$E = \int_{0}^{\infty} \alpha \, e^{-\beta x} dx$$
"""


def assert_valid_png(path: Path, paper: tuple[int, int, int]) -> None:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        assert im.format == "PNG"
        assert im.mode == "RGB"
        assert im.size == (PAGE_W, PAGE_H)
        # Verify there is actual rendered ink on the page.
        colors = im.getcolors(maxcolors=1_000_000)
        assert colors is not None and len(colors) > 2
        assert any(count > 1000 and color == paper for count, color in colors)
        # Disclosure label must be visible near the bottom-right.
        crop = im.crop((PAGE_W - 460, PAGE_H - 55, PAGE_W - 10, PAGE_H - 20))
        assert crop.getextrema()[0][0] < 200


def test_persian_only_text(tmp_path: Path):
    out = tmp_path / "persian.png"
    paths = render_pages(PERSIAN, str(out), style="classic")
    assert paths == [str(out)]
    assert_valid_png(out, STYLES["classic"].paper)


def test_english_only_text(tmp_path: Path):
    out = tmp_path / "english.png"
    paths = render_pages(ENGLISH, str(out), style="compact")
    assert paths == [str(out)]
    assert_valid_png(out, STYLES["compact"].paper)


def test_mixed_rtl_ltr_paragraph(tmp_path: Path):
    out = tmp_path / "mixed.png"
    render_pages(MIXED, str(out), style="wide")
    assert_valid_png(out, STYLES["wide"].paper)


def test_inline_and_display_formulas(tmp_path: Path):
    out = tmp_path / "formulas.png"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_pages(FORMULAS, str(out), style="exam-paper")
    assert not [w for w in caught if issubclass(w.category, MathRenderWarning)]
    assert_valid_png(out, STYLES["exam-paper"].paper)


def test_long_multipage_document_and_page_numbers(tmp_path: Path):
    text = "# یادداشت‌های بلند\n\n" + "\n\n".join(
        f"بند شماره {i}: «الگوریتم Dijkstra» با پیچیدگی $O(n \\log n)$ و مقدار $\\frac{{{i}}}{{i+1}}$ بررسی می‌شود. "
        + "این متن برای ایجاد چندین صفحه تکرار شده است و باید بدون برش پاراگراف و بدون خطا صفحه‌بندی شود."
        for i in range(1, 90)
    )
    out = tmp_path / "long.png"
    paths = render_pages(text, str(out), style="classic", options=RenderOptions(total_pages=True))
    assert len(paths) > 2
    assert len(paths) <= 500
    for idx, p in enumerate(paths, 1):
        expected = out if len(paths) == 1 else out.with_name(f"long-{idx:02d}.png")
        assert Path(p) == expected
        assert_valid_png(Path(p), STYLES["classic"].paper)


def test_empty_input(tmp_path: Path):
    out = tmp_path / "empty.png"
    paths = render_pages("", str(out))
    assert len(paths) == 1
    assert_valid_png(out, STYLES["classic"].paper)


def test_unsupported_formula_syntax(tmp_path: Path):
    text = r"فرمول نادرست: $\frac{1}{$ و $$ \unknowncmd{x} $$" + "\n\nمتن عادی پس از فرمول."
    out = tmp_path / "invalid.png"
    with pytest.warns(MathRenderWarning):
        render_pages(text, str(out), style="soft")
    assert_valid_png(out, STYLES["soft"].paper)

    with pytest.raises(ValueError):
        render_pages(r"$\frac{1}{$", str(tmp_path / "strict.png"), strict_math=True)


def test_special_characters_and_punctuation(tmp_path: Path):
    text = (
        "علائم: !؟،؛: «» () [] {} % & # @ * / \\ ~ ^ | "
        "English (LTR), 123, ۴۵٫۶, A+B=C, price $5 and $10, `inline_code`\n\n"
        "---\n\n# heading with $x_1$ and `code`"
    )
    out = tmp_path / "special.png"
    render_pages(text, str(out), style="classic")
    assert_valid_png(out, STYLES["classic"].paper)


@pytest.mark.parametrize("style_name", sorted(STYLES))
def test_all_five_styles_render_and_differ(tmp_path: Path, style_name: str):
    out = tmp_path / f"{style_name}.png"
    render_pages(MIXED + "\n" + FORMULAS, str(out), style=style_name)
    assert_valid_png(out, STYLES[style_name].paper)

    with Image.open(out) as im:
        pixels = im.resize((64, 64)).tobytes()
    other = "exam-paper" if style_name != "exam-paper" else "classic"
    other_out = tmp_path / f"{other}-compare.png"
    render_pages(MIXED + "\n" + FORMULAS, str(other_out), style=other)
    with Image.open(other_out) as im:
        other_pixels = im.resize((64, 64)).tobytes()
    assert pixels != other_pixels


def test_configurable_margins_spacing_and_page_numbers(tmp_path: Path):
    out1 = tmp_path / "default.png"
    out2 = tmp_path / "custom.png"
    render_pages(MIXED, str(out1), style="classic")
    render_pages(
        MIXED,
        str(out2),
        style="classic",
        margin_left=180,
        margin_right=140,
        margin_top=160,
        margin_bottom=120,
        line_spacing=1.6,
        page_numbers=False,
    )
    assert_valid_png(out2, STYLES["classic"].paper)
    assert out1.read_bytes() != out2.read_bytes()


def test_render_pages_rejects_unknown_style_and_options(tmp_path: Path):
    with pytest.raises(ValueError):
        render_pages("hello", str(tmp_path / "x.png"), style_name="unknown")
    with pytest.raises(TypeError):
        render_pages("hello", str(tmp_path / "x.png"), nonexistent_option=1)
    with pytest.raises(ValueError):
        render_pages("hello", str(tmp_path / "x.png"), line_spacing=0)


def test_cli_end_to_end(tmp_path: Path):
    src = tmp_path / "input.txt"
    out = tmp_path / "cli" / "notes.png"
    src.write_text(MIXED + "\n" + FORMULAS, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "handwriting_engine", "--input", str(src), "--output", str(out), "--style", "soft",
         "--line-spacing", "1.2", "--show-total-pages"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Created:" in result.stdout
    assert_valid_png(out, STYLES["soft"].paper)


def test_cli_list_styles_and_version(capsys):
    cli_main(["--input", "-", "--list-styles"])
    out = capsys.readouterr().out
    assert all(name in out for name in STYLES)
    assert __version__ == "0.4.0"
