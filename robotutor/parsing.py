"""Parsers for matrices, tool requests, and formulation blocks.

Tool requests are accepted only from an assistant fence labeled `tool` or from
the model's native tool-call field. Arbitrary code is not parsed as a program.
"""

from __future__ import annotations

import json
import re

import numpy as np

_TOOL_FENCE = re.compile(r"```tool\s*(\{.*?\})\s*```", re.DOTALL)
_FORMULATION_FENCE = re.compile(r"```formulation\s*(\{.*?\})\s*```", re.DOTALL)


def parse_numeric_table(text: str) -> np.ndarray:
    raw = text.strip()
    if not raw:
        raise ValueError("matrix text is empty")
    if raw[0] in "[(":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("matrix JSON could not be parsed") from exc
        array = np.asarray(data, dtype=float)
    else:
        if re.search(r"[A-DF-Za-df-z_]", raw):
            raise ValueError("matrix text may contain only numbers")
        pieces = raw.split(";") if ";" in raw else raw.splitlines()
        rows = []
        for piece in pieces:
            if not piece.strip():
                continue
            rows.append([float(item) for item in piece.replace(",", " ").split()])
        if not rows:
            raise ValueError("matrix text is empty")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("matrix rows have different lengths")
        array = np.asarray(rows, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("matrix must be finite and non-empty")
    return array


def parse_tool_fences(text: str) -> list[dict]:
    calls = []
    for match in _TOOL_FENCE.finditer(text or ""):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            calls.append({"tool": None, "arguments": {}, "error": "tool block is not valid JSON"})
            continue
        if not isinstance(payload, dict) or "tool" not in payload:
            calls.append({"tool": None, "arguments": {}, "error": "tool block must contain a tool name"})
            continue
        arguments = payload.get("arguments") or {}
        if not isinstance(arguments, dict):
            calls.append({"tool": str(payload.get("tool")), "arguments": {}, "error": "arguments must be an object"})
            continue
        calls.append({"tool": str(payload["tool"]), "arguments": arguments, "error": None})
    return calls


def parse_formulation_block(text: str) -> dict | None:
    match = _FORMULATION_FENCE.search(text or "")
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise ValueError("formulation block is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("formulation block must be an object")
    return payload
