"""Central configuration.

Environment variables override config.toml. The Ollama URL and the UI bind
address must stay on the loopback interface.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


class ConfigError(ValueError):
    pass


ROOT = Path(__file__).resolve().parents[1]
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
CONTEXT_CHOICES = {2048, 4096, 8192}
REASONING_CHOICES = {"low", "medium", "high"}
RETRIEVAL_MODES = {"keyword", "semantic", "hybrid"}
TUTOR_MODES = {"interpret", "hint", "concept", "verify", "derive", "solve"}
PROFILES = ("low_memory", "normal", "deep")


@dataclass(frozen=True)
class Settings:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "hf.co/unsloth/gpt-oss-20b-GGUF:UD-Q6_K_XL"
    embedding_model: str = "nomic-embed-text"
    timeout_seconds: float = 300
    keep_alive: str = "10m"
    reasoning_effort: str = "low"
    context_length: int = 8192
    max_output_tokens: int = 2048
    retrieval_enabled: bool = True
    retrieval_mode: str = "keyword"
    top_k: int = 4
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 160
    semantic_weight: float = 0.65
    keyword_weight: float = 0.35
    data_directory: str = "data"
    storage_directory: str = "storage"
    enable_ocr: bool = True
    ocr_language: str = "eng"
    tools_enabled: bool = True
    max_calls_per_turn: int = 3
    confirm_complex_formulations: bool = True
    host: str = "127.0.0.1"
    port: int = 8501
    profile: str = "normal"
    mode: str = "interpret"

    def resolved_data_dir(self, root: Path | None = None) -> Path:
        return _resolve_dir(self.data_directory, root)

    def resolved_storage_dir(self, root: Path | None = None) -> Path:
        return _resolve_dir(self.storage_directory, root)


def _resolve_dir(value: str, root: Path | None) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (root or ROOT) / path
    return path


def _host_of(url: str) -> str:
    from urllib.parse import urlparse

    parsed = urlparse(url)
    return (parsed.hostname or "").lower()


def validate_settings(settings: Settings) -> Settings:
    errors: list[str] = []
    if _host_of(settings.base_url) not in LOOPBACK_HOSTS:
        errors.append("ollama base_url must use a loopback host")
    if settings.host not in LOOPBACK_HOSTS:
        errors.append("server host must be loopback, not a public interface")
    if settings.context_length not in CONTEXT_CHOICES:
        errors.append(f"context_length must be one of {sorted(CONTEXT_CHOICES)}")
    if settings.reasoning_effort not in REASONING_CHOICES:
        errors.append("reasoning_effort must be low, medium, or high")
    if settings.retrieval_mode not in RETRIEVAL_MODES:
        errors.append("retrieval mode must be keyword, semantic, or hybrid")
    if settings.mode not in TUTOR_MODES:
        errors.append(f"mode must be one of {sorted(TUTOR_MODES)}")
    if settings.profile not in PROFILES:
        errors.append(f"profile must be one of {PROFILES}")
    if not (1 <= settings.port <= 65535):
        errors.append("port is out of range")
    if settings.timeout_seconds <= 0:
        errors.append("timeout_seconds must be positive")
    if not (1 <= settings.top_k <= 20):
        errors.append("top_k must be between 1 and 20")
    if settings.chunk_size_chars < 200 or settings.chunk_overlap_chars < 0:
        errors.append("invalid chunk size")
    if settings.chunk_overlap_chars >= settings.chunk_size_chars:
        errors.append("chunk overlap must be smaller than chunk size")
    if settings.semantic_weight < 0 or settings.keyword_weight < 0:
        errors.append("retrieval weights must be non-negative")
    if settings.semantic_weight + settings.keyword_weight <= 0:
        errors.append("retrieval weights must have a positive sum")
    if not (1 <= settings.max_calls_per_turn <= 10):
        errors.append("max_calls_per_turn must be between 1 and 10")
    if not (32 <= settings.max_output_tokens <= 4096):
        errors.append("max_output_tokens must be between 32 and 4096")
    if errors:
        raise ConfigError("; ".join(errors))
    return settings


def _bool(value: str) -> bool:
    if value.lower() in {"1", "true", "yes", "on"}:
        return True
    if value.lower() in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"cannot interpret boolean {value!r}")


def apply_profile(settings: Settings, profile: str) -> Settings:
    if profile not in PROFILES:
        raise ConfigError(f"unknown profile {profile}")
    if profile == "low_memory":
        updated = replace(
            settings,
            profile=profile,
            context_length=2048,
            retrieval_mode="keyword",
            reasoning_effort="low",
            max_output_tokens=min(settings.max_output_tokens, 512),
            top_k=min(settings.top_k, 2),
        )
    elif profile == "deep":
        updated = replace(
            settings,
            profile=profile,
            context_length=8192 if settings.context_length < 8192 else settings.context_length,
            reasoning_effort="medium" if settings.reasoning_effort == "low" else settings.reasoning_effort,
            max_output_tokens=max(settings.max_output_tokens, 2048),
            top_k=max(settings.top_k, 4),
        )
    else:
        updated = replace(
            settings,
            profile="normal",
            context_length=8192,
            retrieval_mode="keyword" if settings.retrieval_mode == "keyword" else settings.retrieval_mode,
            reasoning_effort="low",
            max_output_tokens=2048,
        )
    return validate_settings(updated)


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name) or {}
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table")
    return value


def settings_from_mapping(data: dict[str, Any]) -> Settings:
    ollama = _section(data, "ollama")
    generation = _section(data, "generation")
    retrieval = _section(data, "retrieval")
    documents = _section(data, "documents")
    tools = _section(data, "tools")
    server = _section(data, "server")
    settings = Settings(
        base_url=str(ollama.get("base_url", Settings.base_url)),
        model=str(ollama.get("model", Settings.model)),
        embedding_model=str(ollama.get("embedding_model", Settings.embedding_model)),
        timeout_seconds=float(ollama.get("timeout_seconds", Settings.timeout_seconds)),
        keep_alive=str(ollama.get("keep_alive", Settings.keep_alive)),
        reasoning_effort=str(generation.get("reasoning_effort", Settings.reasoning_effort)),
        context_length=int(generation.get("context_length", Settings.context_length)),
        max_output_tokens=int(generation.get("max_output_tokens", Settings.max_output_tokens)),
        retrieval_enabled=bool(retrieval.get("enabled", Settings.retrieval_enabled)),
        retrieval_mode=str(retrieval.get("mode", Settings.retrieval_mode)),
        top_k=int(retrieval.get("top_k", Settings.top_k)),
        chunk_size_chars=int(retrieval.get("chunk_size_chars", Settings.chunk_size_chars)),
        chunk_overlap_chars=int(retrieval.get("chunk_overlap_chars", Settings.chunk_overlap_chars)),
        semantic_weight=float(retrieval.get("semantic_weight", Settings.semantic_weight)),
        keyword_weight=float(retrieval.get("keyword_weight", Settings.keyword_weight)),
        data_directory=str(documents.get("data_directory", Settings.data_directory)),
        storage_directory=str(documents.get("storage_directory", Settings.storage_directory)),
        enable_ocr=bool(documents.get("enable_ocr", Settings.enable_ocr)),
        ocr_language=str(documents.get("ocr_language", Settings.ocr_language)),
        tools_enabled=bool(tools.get("enabled", Settings.tools_enabled)),
        max_calls_per_turn=int(tools.get("max_calls_per_turn", Settings.max_calls_per_turn)),
        confirm_complex_formulations=bool(
            tools.get("confirm_complex_formulations", Settings.confirm_complex_formulations)
        ),
        host=str(server.get("host", Settings.host)),
        port=int(server.get("port", Settings.port)),
        profile=str(server.get("profile", Settings.profile)),
    )
    return validate_settings(settings)


def apply_env(settings: Settings, env: dict[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    updates: dict[str, Any] = {}
    mapping = {
        "ROBOTUTOR_MODEL": ("model", str),
        "ROBOTUTOR_BASE_URL": ("base_url", str),
        "ROBOTUTOR_EMBEDDING_MODEL": ("embedding_model", str),
        "ROBOTUTOR_REASONING": ("reasoning_effort", str),
        "ROBOTUTOR_CONTEXT": ("context_length", int),
        "ROBOTUTOR_RETRIEVAL_MODE": ("retrieval_mode", str),
        "ROBOTUTOR_DATA_DIR": ("data_directory", str),
        "ROBOTUTOR_STORAGE_DIR": ("storage_directory", str),
        "ROBOTUTOR_MAX_OUTPUT_TOKENS": ("max_output_tokens", int),
        "ROBOTUTOR_TOOLS": ("tools_enabled", _bool),
        "ROBOTUTOR_PROFILE": ("profile", str),
        "ROBOTUTOR_HOST": ("host", str),
        "ROBOTUTOR_PORT": ("port", int),
    }
    for key, (field, caster) in mapping.items():
        if key in env and env[key] != "":
            updates[field] = caster(env[key])
    if not updates:
        return settings
    return validate_settings(replace(settings, **updates))


def load_settings(path: Path | None = None, env: dict[str, str] | None = None) -> Settings:
    config_path = path or ROOT / "config.toml"
    if config_path.exists():
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
        settings = settings_from_mapping(data)
    else:
        settings = validate_settings(Settings())
    settings = apply_env(settings, env)
    if settings.profile != "normal":
        settings = apply_profile(settings, settings.profile)
        settings = apply_env(settings, env)
    return settings
