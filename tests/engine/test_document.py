from __future__ import annotations

from handwriting_engine.document import parse_document, parse_inline, plain_text


def test_parse_inline_math_and_code():
    tokens = parse_inline("متغیر $x^2$ و `code` و $5 + $10")
    kinds = [t.kind for t in tokens]
    assert kinds.count("math") == 1
    assert kinds.count("code") == 1
    assert [t.value for t in tokens if t.kind == "math"] == ["x^2"]
    assert [t.value for t in tokens if t.kind == "code"] == ["code"]


def test_escaped_and_unmatched_dollars_are_literal():
    tokens = parse_inline(r"قیمت \$5 و $unmatched")
    assert all(t.kind == "text" for t in tokens)
    assert "".join(t.value for t in tokens) == "قیمت $5 و $unmatched"


def test_headings_math_code_lists_and_rules():
    text = """# عنوان اصلی

## عنوان فرعی

پاراگراف فارسی با $a/b$.

$$\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$$

- گزینه اول
- گزینه دوم

```python
x = 1
```

---

English paragraph.
"""
    blocks = parse_document(text)
    kinds = [b.kind for b in blocks]
    assert kinds.count("heading") == 2
    assert "display_math" in kinds
    assert "code" in kinds
    assert kinds.count("list_item") == 2
    assert "rule" in kinds
    math_block = next(b for b in blocks if b.kind == "display_math")
    assert r"\sum" in math_block.text and r"\frac" in math_block.text
    code_block = next(b for b in blocks if b.kind == "code")
    assert code_block.lines == ("x = 1",)
    assert blocks[0].level == 1 and blocks[2].level == 2


def test_empty_document():
    assert parse_document("") == []
    assert parse_document("\n\n   \n") == []
