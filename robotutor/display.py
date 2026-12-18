"""Prepare model text for Markdown display.

Streamlit renders `$` and `$$` math. Models often emit `\\(`, `\\[`, or a
doubled backslash in front of a LaTeX command. Those are display issues, not
part of the mathematics.
"""

from __future__ import annotations

import re


def prepare_math_markdown(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2009", " ")
    cleaned = cleaned.replace("\\[", "$$").replace("\\]", "$$")
    cleaned = cleaned.replace("\\(", "$").replace("\\)", "$")
    cleaned = re.sub(r"\\\\([A-Za-z])", r"\\\1", cleaned)
    return cleaned
