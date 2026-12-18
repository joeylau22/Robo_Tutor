"""Local environment report. This does not change system settings or download models."""

from __future__ import annotations

import importlib
import platform
import shutil
import sqlite3

from robotutor.config import Settings
from robotutor.math.registry import REGISTRY
from robotutor.memory import estimate_kv_cache_bytes, format_bytes, memory_report
from robotutor.ollama_client import OllamaClient, OllamaError


def doctor_report(settings: Settings, client: OllamaClient | None = None) -> dict:
    memory = memory_report()
    modules = {}
    for name in ("numpy", "scipy", "sympy", "pymupdf", "streamlit", "pytesseract"):
        try:
            module = importlib.import_module(name)
            modules[name] = getattr(module, "__version__", "available")
        except Exception as exc:
            modules[name] = f"missing ({exc.__class__.__name__})"
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "memory": {key: format_bytes(value) if isinstance(value, int) else value for key, value in memory.items()},
        "mem_available_bytes": memory.get("mem_available"),
        "swap_used_bytes": memory.get("swap_used"),
        "kv_cache_estimate": {
            str(length): format_bytes(estimate_kv_cache_bytes(length)) for length in (2048, 4096, 8192)
        },
        "tesseract": shutil.which("tesseract"),
        "fts5": bool(sqlite3.Connection(":memory:").execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]),
        "modules": modules,
        "configured_model": settings.model,
        "embedding_model": settings.embedding_model,
        "tools": len(REGISTRY),
        "bind_host": settings.host,
        "ollama": None,
        "warnings": [],
    }
    available = memory.get("mem_available") or 0
    report["warnings"].append(
        "MemAvailable is the relevant free-memory figure. MemFree excludes reclaimable cache and is not treated as exhaustion."
    )
    report["warnings"].append(
        "The installed GPT-OSS weights are about 12 GB. Loading the chat model on this laptop can use swap even when MemAvailable looks moderate. Do not keep the embedding model resident at the same time."
    )
    report["warnings"].append(
        "An 8192-token context adds an estimated "
        + format_bytes(estimate_kv_cache_bytes(8192))
        + " of KV cache for this architecture. The weight file, not the KV cache, is the main memory cost."
    )
    if available and available < 4 * 1024**3:
        report["warnings"].append("MemAvailable is under 4 GiB. A 20B model load is likely to be unusable until other programs are closed.")
    try:
        client = client or OllamaClient(settings.base_url, timeout=min(settings.timeout_seconds, 10))
        report["ollama"] = {
            "version": client.version(),
            "models": [item.get("name") for item in client.list_models()],
            "running": [item.get("name") for item in client.running_models()],
        }
        names = report["ollama"]["models"]
        if settings.model not in names:
            report["warnings"].append(
                f"Configured model {settings.model} is not installed. Installed models: {names or 'none'}. No model will be downloaded automatically."
            )
        else:
            shown = client.show(settings.model)
            report["ollama"]["capabilities"] = shown.get("capabilities")
            report["ollama"]["thinking"] = shown.get("thinking")
        running = report["ollama"]["running"]
        if settings.model in running and settings.embedding_model in running:
            report["warnings"].append("The chat model and the embedding model are both resident. Unload the embedding model before a tutoring session.")
    except OllamaError as exc:
        report["ollama"] = {"error": str(exc)}
        report["warnings"].append(str(exc))
    if not report["tesseract"]:
        report["warnings"].append("Tesseract is not installed. OCR fallback is unavailable; native PDF text can still be indexed.")
    return report


def format_doctor(report: dict) -> str:
    lines = [
        f"Python {report['python']} on {report['platform']}",
        f"Memory available: {report['memory'].get('mem_available')} (free {report['memory'].get('mem_free')}, cache {report['memory'].get('cached')})",
        f"Swap used: {report['memory'].get('swap_used')} of {report['memory'].get('swap_total')}",
        f"KV cache estimate: {report['kv_cache_estimate']}",
        f"Tesseract: {report['tesseract'] or 'not found'}",
        f"SQLite FTS5: {report['fts5']}",
        f"Python packages: {report['modules']}",
        f"Configured chat model: {report['configured_model']}",
        f"Embedding model: {report['embedding_model']}",
        f"Registered math tools: {report['tools']}",
        f"UI bind: {report['bind_host']}",
        f"Ollama: {report['ollama']}",
    ]
    if report["warnings"]:
        lines.append("Warnings:")
        lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines)
