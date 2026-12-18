"""Paragraph-aware chunking.

Chunk identifiers include the path, page, index, and text, so the same inputs
always produce the same id. Mathematical spans wrapped in $$ are kept intact
when they fit in a chunk.
"""

from __future__ import annotations

import hashlib
import re


def chunk_id(relative_path: str, page_number: int, index: int, text: str) -> str:
    digest = hashlib.sha256()
    digest.update(relative_path.encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(page_number).encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(index).encode("utf-8"))
    digest.update(b"\0")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _split_long(paragraph: str, size: int) -> list[str]:
    if len(paragraph) <= size:
        return [paragraph]
    spans = [(match.start(), match.end()) for match in re.finditer(r"\$\$.*?\$\$", paragraph, re.DOTALL)]
    if not spans:
        return [paragraph[start : start + size] for start in range(0, len(paragraph), size)]
    pieces = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            pieces.extend(_split_long(paragraph[cursor:start], size))
        block = paragraph[start:end]
        if len(block) <= size:
            pieces.append(block)
        else:
            pieces.extend(block[offset : offset + size] for offset in range(0, len(block), size))
        cursor = end
    if cursor < len(paragraph):
        pieces.extend(_split_long(paragraph[cursor:], size))
    return [piece for piece in pieces if piece]


def chunk_text(text: str, size: int = 1200, overlap: int = 160) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and larger than the overlap")
    stripped = text.strip()
    if not stripped:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", stripped) if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        for piece in _split_long(paragraph, size):
            if not current:
                current = piece
                continue
            combined = current + "\n\n" + piece
            if len(combined) <= size:
                current = combined
                continue
            chunks.append(current)
            tail = current[-overlap:].strip()
            current = f"{tail}\n\n{piece}".strip() if tail else piece
    if current:
        chunks.append(current)
    return chunks
