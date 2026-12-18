"""Linux memory snapshots.

MemAvailable is the quantity that matters. MemFree excludes reclaimable cache
and is not treated as an out-of-memory signal.
"""

from __future__ import annotations

from pathlib import Path


def read_meminfo(path: str | Path = "/proc/meminfo") -> dict[str, int]:
    info: dict[str, int] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        info[key] = int(parts[0]) * 1024
    return info


def memory_report(path: str | Path = "/proc/meminfo") -> dict[str, int | None]:
    info = read_meminfo(path)
    swap_total = info.get("SwapTotal")
    swap_free = info.get("SwapFree")
    swap_used = None
    if swap_total is not None and swap_free is not None:
        swap_used = swap_total - swap_free
    return {
        "mem_total": info.get("MemTotal"),
        "mem_available": info.get("MemAvailable"),
        "mem_free": info.get("MemFree"),
        "cached": info.get("Cached"),
        "swap_total": swap_total,
        "swap_free": swap_free,
        "swap_used": swap_used,
    }


def format_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    gib = value / (1024**3)
    if gib >= 1:
        return f"{gib:.2f} GiB"
    return f"{value / (1024**2):.0f} MiB"


def estimate_kv_cache_bytes(context_length: int) -> int:
    """Approximate KV cache for the installed GPT-OSS 20B architecture.

    Architecture read from the local model card: 24 layers, 8 KV heads,
    head dimension 45. This is an estimate, not a measurement of RSS.
    """

    layers = 24
    kv_heads = 8
    head_dim = 45
    bytes_per = 2
    return 2 * layers * kv_heads * head_dim * bytes_per * int(context_length)
