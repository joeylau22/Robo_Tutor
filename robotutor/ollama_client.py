"""Loopback Ollama client.

Thinking text is stored separately from the answer. Proxy variables are not
used. The client refuses a base URL that is not on the local machine.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator
from urllib.parse import urlparse


class OllamaError(Exception):
    pass


class OllamaConnectionError(OllamaError):
    pass


class OllamaTimeoutError(OllamaError):
    pass


class OllamaResponseError(OllamaError):
    pass


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class GenerationMetrics:
    load_seconds: float | None = None
    prompt_eval_seconds: float | None = None
    prompt_eval_tokens: int | None = None
    generation_seconds: float | None = None
    generation_tokens: int | None = None
    tokens_per_second: float | None = None
    total_seconds: float | None = None
    done_reason: str | None = None

    def as_dict(self) -> dict:
        return {
            "load_seconds": self.load_seconds,
            "prompt_eval_seconds": self.prompt_eval_seconds,
            "prompt_eval_tokens": self.prompt_eval_tokens,
            "generation_seconds": self.generation_seconds,
            "generation_tokens": self.generation_tokens,
            "tokens_per_second": self.tokens_per_second,
            "total_seconds": self.total_seconds,
            "done_reason": self.done_reason,
        }


@dataclass
class ChatResult:
    content: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    metrics: GenerationMetrics = field(default_factory=GenerationMetrics)
    status: str = "completed"
    warning: str | None = None
    model: str | None = None


def assert_loopback(url: str) -> None:
    host = (urlparse(url).hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise OllamaError(f"Refusing non-loopback Ollama URL: {url}")


def _seconds(nanoseconds) -> float | None:
    if nanoseconds is None:
        return None
    return float(nanoseconds) / 1e9


def metrics_from_payload(payload: dict) -> GenerationMetrics:
    generated = payload.get("eval_count")
    generation_seconds = _seconds(payload.get("eval_duration"))
    tokens_per_second = None
    if generated is not None and generation_seconds and generation_seconds > 0:
        tokens_per_second = float(generated) / generation_seconds
    return GenerationMetrics(
        load_seconds=_seconds(payload.get("load_duration")),
        prompt_eval_seconds=_seconds(payload.get("prompt_eval_duration")),
        prompt_eval_tokens=payload.get("prompt_eval_count"),
        generation_seconds=generation_seconds,
        generation_tokens=generated,
        tokens_per_second=tokens_per_second,
        total_seconds=_seconds(payload.get("total_duration")),
        done_reason=payload.get("done_reason"),
    )


def parse_tool_calls(message: dict) -> list[ToolCall]:
    calls = []
    for item in message.get("tool_calls") or []:
        function = item.get("function") or item
        name = function.get("name") or ""
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = {"_unparsed": arguments}
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {"_value": arguments}
        if name:
            calls.append(ToolCall(name=name, arguments=arguments))
    return calls


def consume_chat_lines(
    lines: Iterable[bytes | str],
    cancel_check: Callable[[], bool] | None = None,
    on_content: Callable[[str], None] | None = None,
) -> ChatResult:
    content: list[str] = []
    thinking: list[str] = []
    tool_calls: list[ToolCall] = []
    metrics = GenerationMetrics()
    model = None
    saw_done = False
    for line in lines:
        if cancel_check and cancel_check():
            return ChatResult(
                content="".join(content),
                thinking="".join(thinking),
                tool_calls=tool_calls,
                metrics=metrics,
                status="interrupted",
                warning="Generation was interrupted.",
                model=model,
            )
        text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
        text = text.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError(f"Ollama returned invalid JSON: {text[:180]}") from exc
        if payload.get("error"):
            raise OllamaResponseError(str(payload["error"]))
        model = payload.get("model") or model
        message = payload.get("message") or {}
        piece = message.get("content") or ""
        if piece:
            content.append(piece)
            if on_content:
                on_content(piece)
        thought = message.get("thinking") or ""
        if thought:
            thinking.append(thought)
        parsed = parse_tool_calls(message)
        if parsed:
            tool_calls = parsed
        if payload.get("done"):
            saw_done = True
            metrics = metrics_from_payload(payload)
    answer = "".join(content)
    reasoning = "".join(thinking)
    status = "completed"
    warning = None
    reason = (metrics.done_reason or "").lower()
    if reason == "length":
        status = "truncated"
        if answer.strip():
            warning = (
                "The response hit the generation budget and was truncated. "
                "That budget includes reasoning tokens. Raise the response budget or lower the reasoning effort."
            )
        else:
            warning = (
                "Reasoning used the entire generation budget and no final answer was returned. "
                "Raise the response budget or set reasoning effort to low."
            )
    elif not saw_done:
        status = "error"
        warning = "The Ollama stream ended before a completion message."
    return ChatResult(
        content=answer,
        thinking=reasoning,
        tool_calls=tool_calls,
        metrics=metrics,
        status=status,
        warning=warning,
        model=model,
    )


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 300, opener=None):
        assert_loopback(base_url)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, method: str, path: str, payload: dict | None = None, timeout: float | None = None):
        url = self.base_url + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            return self._opener.open(request, timeout=self.timeout if timeout is None else timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise OllamaResponseError(f"Ollama HTTP {exc.code}: {body}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaTimeoutError(f"Ollama timed out calling {path}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise OllamaTimeoutError(f"Ollama timed out calling {path}") from exc
            raise OllamaConnectionError(f"Cannot reach Ollama at {self.base_url}: {exc.reason}") from exc

    def _json(self, method: str, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        with self._request(method, path, payload, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError("Ollama returned invalid JSON") from exc
        if isinstance(parsed, dict) and parsed.get("error"):
            raise OllamaResponseError(str(parsed["error"]))
        return parsed

    def version(self) -> str:
        payload = self._json("GET", "/api/version", timeout=5)
        return str(payload.get("version", ""))

    def list_models(self) -> list[dict]:
        payload = self._json("GET", "/api/tags", timeout=5)
        return list(payload.get("models") or [])

    def running_models(self) -> list[dict]:
        payload = self._json("GET", "/api/ps", timeout=5)
        return list(payload.get("models") or [])

    def show(self, model: str) -> dict:
        return self._json("POST", "/api/show", {"model": model}, timeout=30)

    def embeddings(self, model: str, texts: list[str]) -> list[list[float]]:
        payload = self._json("POST", "/api/embed", {"model": model, "input": texts})
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list):
            raise OllamaResponseError("Ollama embed response did not contain embeddings")
        return vectors

    def unload(self, model: str) -> None:
        self._json("POST", "/api/generate", {"model": model, "keep_alive": 0}, timeout=60)

    def chat(
        self,
        *,
        model: str,
        messages: list[dict],
        think: str | bool = "low",
        options: dict | None = None,
        tools: list[dict] | None = None,
        keep_alive: str = "10m",
        cancel_event=None,
        on_content: Callable[[str], None] | None = None,
    ) -> ChatResult:
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "keep_alive": keep_alive,
            "options": options or {},
        }
        if tools:
            payload["tools"] = tools
        response = self._request("POST", "/api/chat", payload)

        def lines() -> Iterator[bytes]:
            try:
                while True:
                    line = response.readline()
                    if not line:
                        break
                    yield line
            finally:
                response.close()

        def cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        return consume_chat_lines(lines(), cancel_check=cancelled, on_content=on_content)
