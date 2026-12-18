"""Conversation controller shared by the terminal and the Streamlit UI."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from robotutor.budget import build_prompt_messages
from robotutor.config import Settings, validate_settings
from robotutor.conversation import ConversationStore
from robotutor.formulation import (
    ProblemState,
    apply_user_text,
    render_problem_card,
    should_hold_for_confirmation,
    validate_formulation,
)
from robotutor.indexing import DocumentIndex, build_retrieval_query, format_conflict_note
from robotutor.math.registry import ToolRun, execute, openai_tool_specs
from robotutor.ollama_client import ChatResult, OllamaError
from robotutor.parsing import parse_formulation_block, parse_tool_fences
from robotutor.prompts import (
    BEARING_UPDATE_GUIDANCE,
    CONFIRM_GUIDANCE,
    SYSTEM_PROMPT,
    TOOL_GUIDANCE,
    UNTRUSTED_BANNER,
    mode_instruction,
)
from robotutor.workflow import continuation_prompt, explanation_prompt, missing_deliverables, numerical_bearing_update

_CALCULATION_WORDS = ("calculate", "compute", "jacobian", "covariance", "kalman gain", "numerical", "differentiate")


@dataclass
class TurnResult:
    content: str
    status: str
    warning: str | None = None
    thinking: str = ""
    citations: list[str] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    tool_runs: list[dict] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)
    formulation_errors: list[str] = field(default_factory=list)
    conflict_note: str | None = None
    estimated_prompt_tokens: int | None = None


def tools_wanted(mode: str, text: str, enabled: bool) -> bool:
    if not enabled:
        return False
    if mode in {"derive", "solve", "verify"}:
        return True
    lowered = text.lower()
    return any(word in lowered for word in _CALCULATION_WORDS)


def open_index(settings: Settings, root: Path | None = None) -> DocumentIndex:
    data = settings.resolved_data_dir(root)
    storage = settings.resolved_storage_dir(root)
    return DocumentIndex(
        db_path=storage / "index.sqlite",
        data_dir=data,
        chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars,
        enable_ocr=settings.enable_ocr,
        ocr_language=settings.ocr_language,
    )


class Tutor:
    def __init__(self, settings: Settings, client=None, index: DocumentIndex | None = None, store: ConversationStore | None = None, root: Path | None = None):
        self.settings = validate_settings(settings)
        self.client = client
        self.root = root
        self.index = index
        storage = settings.resolved_storage_dir(root)
        self.store = store or ConversationStore(storage / "conversations.sqlite")
        self.conversation_id: str | None = None
        self.problem = ProblemState()
        self.messages: list[dict] = []
        self.categories: list[str] | None = None
        self.exclude: list[str] = []
        self._last_citations: list[str] = []

    def new_conversation(self) -> str:
        self.conversation_id = self.store.create(self.settings.model, self.settings.mode)
        self.problem = ProblemState()
        self.messages = []
        return self.conversation_id

    def load(self, identifier: str) -> None:
        record = self.store.load(identifier)
        self.conversation_id = identifier
        self.problem = ProblemState.from_dict(record["problem"])
        self.messages = record["messages"]
        if record.get("mode"):
            self.settings = replace(self.settings, mode=record["mode"])

    def reset_problem(self) -> None:
        self.problem = ProblemState()
        self._persist_problem()

    def set_mode(self, mode: str) -> None:
        self.settings = validate_settings(replace(self.settings, mode=mode))
        self._persist_problem()

    def update_problem(self, **fields) -> None:
        for key, value in fields.items():
            if hasattr(self.problem, key):
                setattr(self.problem, key, value)
        self.problem.user_edited = True
        self.problem.confirmed = True
        self.problem.version += 1
        self.problem.stale_results = True
        self._persist_problem()

    def reply(self, text: str, on_content=None, on_status=None, cancel_event=None) -> TurnResult:
        if self.conversation_id is None:
            self.new_conversation()
        previous = ""
        for message in reversed(self.messages):
            if message["role"] == "assistant":
                previous = message["content"]
                break
        self.problem = apply_user_text(self.problem, text, previous)
        self.store.append_message(self.conversation_id, "user", text, {})
        self.messages.append({"role": "user", "content": text, "meta": {}})
        self._persist_problem()
        if on_status:
            on_status("Retrieving course material" if self.settings.retrieval_enabled else "Generating response")
        hits, conflict, retrieval_warning = self._retrieve(text)
        self._last_citations = [hit.citation() for hit in hits]
        hold = should_hold_for_confirmation(self.settings.mode, self.problem, self.settings.confirm_complex_formulations)
        use_tools = tools_wanted(self.settings.mode, text, self.settings.tools_enabled) and not hold
        system = self._system(hold=hold, use_tools=use_tools)
        request_text = _request_text(self.messages)
        if use_tools and numerical_bearing_update(request_text):
            system += "\n\n" + BEARING_UPDATE_GUIDANCE
        retrieval_blocks = []
        if hits:
            retrieval_blocks.append(UNTRUSTED_BANNER)
            retrieval_blocks.extend(_hit_blocks(hits))
            if conflict:
                retrieval_blocks.append(conflict)
        history = _history_for_model(self.messages)
        messages, estimated, trim_warning = build_prompt_messages(
            system,
            render_problem_card(self.problem),
            retrieval_blocks,
            history,
            self.settings.context_length,
            self.settings.max_output_tokens,
        )
        warnings = [item for item in (retrieval_warning, trim_warning) if item]
        if not messages:
            result = TurnResult(
                content=trim_warning or "The prompt does not fit in the context window.",
                status="error",
                warning=trim_warning,
                citations=[hit.citation() for hit in hits],
                retrieved=retrieved_records(hits),
                estimated_prompt_tokens=estimated,
            )
            self._save_assistant(result)
            return result
        if self.client is None:
            result = TurnResult(content="No language-model client is configured.", status="error", warning="Ollama client is missing.", citations=self._last_citations)
            self._save_assistant(result)
            return result
        try:
            self._prepare_generation(on_status)
            if on_status:
                on_status("Generating response")
            first = self._chat(messages, use_tools, on_content, cancel_event)
        except OllamaError as exc:
            result = TurnResult(
                content=str(exc),
                status="error",
                warning=str(exc),
                citations=self._last_citations,
                retrieved=retrieved_records(hits),
                estimated_prompt_tokens=estimated,
            )
            self._save_assistant(result)
            return result
        tool_runs: list[ToolRun] = []
        formulation_errors: list[str] = []
        metrics = [first.metrics.as_dict()]
        visible = first
        if first.status == "interrupted":
            result = self._result(first, hits, conflict, tool_runs, metrics, formulation_errors, warnings, estimated)
            self._save_assistant(result)
            return result
        if use_tools:
            tool_runs, visible, extra_metrics = self._run_tools(
                messages, first, on_content, on_status, cancel_event, request_text
            )
            metrics.extend(extra_metrics)
        formulation_errors, correction = self._formulation_check(visible.content, allow_retry=True)
        if formulation_errors and correction is not None:
            metrics.append(correction.metrics.as_dict())
            visible = correction
            remaining, _ = self._formulation_check(visible.content, allow_retry=False)
            if remaining is not None:
                formulation_errors = remaining
        result = self._result(visible, hits, conflict, tool_runs, metrics, formulation_errors or [], warnings, estimated)
        if visible.status == "truncated":
            result.status = "truncated"
        self._save_assistant(result)
        if on_status:
            on_status(result.status.capitalize())
        return result

    def _system(self, hold: bool, use_tools: bool) -> str:
        parts = [SYSTEM_PROMPT, mode_instruction(self.settings.mode)]
        if use_tools:
            parts.append(TOOL_GUIDANCE)
        if hold:
            parts.append(CONFIRM_GUIDANCE)
        return "\n\n".join(parts)

    def _retrieve(self, text: str):
        if not self.settings.retrieval_enabled:
            return [], None, None
        index = self.index
        if index is None:
            index = open_index(self.settings, self.root)
            self.index = index
        try:
            summary = index.summary()
        except Exception as exc:
            return [], None, f"Retrieval is unavailable: {exc}"
        if summary["documents"] == 0:
            return [], None, "The course index is empty. Run `python -m robotutor index` after adding documents."
        query = build_retrieval_query(self.problem.statement, self.problem.topic, self.problem.state_variables, text)
        try:
            mode = self.settings.retrieval_mode
            if mode == "keyword":
                hits = index.keyword_search(query, self.settings.top_k, self.categories, self.exclude)
            else:
                embedder = lambda texts: self.client.embeddings(self.settings.embedding_model, texts)
                if mode == "semantic":
                    hits = index.semantic_search(query, embedder, self.settings.embedding_model, self.settings.top_k, self.categories, self.exclude)
                else:
                    hits = index.hybrid_search(
                        query,
                        embedder,
                        self.settings.embedding_model,
                        self.settings.top_k,
                        self.categories,
                        self.exclude,
                        self.settings.semantic_weight,
                        self.settings.keyword_weight,
                    )
        except Exception as exc:
            return [], None, f"Retrieval failed: {exc}"
        return hits, format_conflict_note(hits), None

    def _prepare_generation(self, on_status) -> None:
        running = []
        if hasattr(self.client, "running_models"):
            try:
                running = self.client.running_models()
            except OllamaError:
                running = []
        names = {(item.get("name") or item.get("model") or "") for item in running}
        embed = self.settings.embedding_model
        if embed and embed != self.settings.model and any(embed in name for name in names):
            if hasattr(self.client, "unload"):
                self.client.unload(embed)
        if self.settings.model not in names and not any(self.settings.model in name for name in names):
            if on_status:
                on_status("Loading model")

    def _chat(self, messages, use_tools, on_content, cancel_event) -> ChatResult:
        return self.client.chat(
            model=self.settings.model,
            messages=messages,
            think=self.settings.reasoning_effort,
            options={
                "num_ctx": self.settings.context_length,
                "num_predict": self.settings.max_output_tokens,
            },
            tools=openai_tool_specs() if use_tools else None,
            keep_alive=self.settings.keep_alive,
            cancel_event=cancel_event,
            on_content=on_content,
        )

    def _run_tools(self, messages, first: ChatResult, on_content, on_status, cancel_event, request_text: str):
        runs: list[ToolRun] = []
        metrics = []
        current = first
        transcript = list(messages)
        while len(runs) < self.settings.max_calls_per_turn:
            calls = list(current.tool_calls)
            if not calls:
                for fence in parse_tool_fences(current.content):
                    if fence.get("error"):
                        runs.append(ToolRun(fence.get("tool") or "", fence.get("arguments") or {}, None, fence["error"], 0.0, False))
                        continue
                    calls.append(_FenceCall(fence["tool"], fence["arguments"]))
            if not calls:
                break
            transcript.append(_assistant_tool_message(current))
            for call in calls:
                if len(runs) >= self.settings.max_calls_per_turn:
                    break
                if on_status:
                    on_status("Performing mathematical calculation")
                run = execute(call.name, call.arguments)
                runs.append(run)
                transcript.append(
                    {
                        "role": "tool",
                        "tool_name": run.name,
                        "content": json.dumps({"ok": run.ok, "output": run.output, "error": run.error}, default=str),
                    }
                )
            missing = missing_deliverables(request_text, runs)
            at_bound = len(runs) >= self.settings.max_calls_per_turn
            if missing and not at_bound:
                if on_status:
                    on_status("Performing mathematical calculation")
                follow = self._chat(
                    transcript + [{"role": "user", "content": continuation_prompt(request_text, missing)}],
                    True,
                    on_content,
                    cancel_event,
                )
                metrics.append(follow.metrics.as_dict())
                current = follow
                continue
            if on_status:
                on_status("Generating explanation")
            follow = self._chat(
                transcript + [{"role": "user", "content": explanation_prompt(request_text, missing)}],
                False,
                on_content,
                cancel_event,
            )
            metrics.append(follow.metrics.as_dict())
            current = follow
            break
        return runs, current, metrics

    def _formulation_check(self, content: str, allow_retry: bool):
        try:
            payload = parse_formulation_block(content)
        except ValueError as exc:
            return [str(exc)], None
        if payload is None:
            return None, None
        errors = validate_formulation(payload)
        if not errors:
            self.problem.formulation = payload
            self.problem.formulation["source"] = "llm"
            return [], None
        if self.client is None or not allow_retry:
            return errors, None
        correction = self.client.chat(
            model=self.settings.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "The formulation block is inconsistent: "
                    + "; ".join(errors)
                    + ". Explain the inconsistency. Do not continue into a numerical calculation. You may send one corrected formulation block.",
                },
            ],
            think=self.settings.reasoning_effort,
            options={"num_ctx": self.settings.context_length, "num_predict": self.settings.max_output_tokens},
            keep_alive=self.settings.keep_alive,
        )
        return errors, correction

    def _result(self, chat: ChatResult, hits, conflict, runs, metrics, formulation_errors, warnings, estimated) -> TurnResult:
        warning_parts = [part for part in warnings if part]
        if chat.warning:
            warning_parts.append(chat.warning)
        if formulation_errors:
            warning_parts.append("Formulation was not used for calculation: " + "; ".join(formulation_errors))
        status = chat.status
        if status == "completed" and formulation_errors:
            status = "completed"
        return TurnResult(
            content=chat.content or (chat.warning or ""),
            status=status,
            warning=" ".join(warning_parts) or None,
            thinking=chat.thinking,
            citations=[hit.citation() for hit in hits],
            retrieved=retrieved_records(hits),
            cited=cited_in_answer(chat.content or "", hits),
            tool_runs=[run.as_dict() for run in runs],
            metrics=metrics,
            formulation_errors=formulation_errors,
            conflict_note=conflict,
            estimated_prompt_tokens=estimated,
        )

    def _save_assistant(self, result: TurnResult) -> None:
        meta = {
            "status": result.status,
            "warning": result.warning,
            "citations": result.citations,
            "retrieved": result.retrieved,
            "cited": result.cited,
            "tool_runs": result.tool_runs,
            "metrics": result.metrics,
            "formulation_errors": result.formulation_errors,
            "conflict_note": result.conflict_note,
            "estimated_prompt_tokens": result.estimated_prompt_tokens,
        }
        self.store.append_message(self.conversation_id, "assistant", result.content, meta)
        self.messages.append({"role": "assistant", "content": result.content, "meta": meta})
        self._persist_problem()

    def _persist_problem(self) -> None:
        if self.conversation_id:
            self.store.save_problem(self.conversation_id, self.problem.to_dict(), self.settings.model, self.settings.mode)


class _FenceCall:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


def _assistant_tool_message(result: ChatResult) -> dict:
    return {
        "role": "assistant",
        "content": result.content or "",
        "tool_calls": [
            {"type": "function", "function": {"name": call.name, "arguments": call.arguments}}
            for call in result.tool_calls
        ],
    }


def _request_text(messages: list[dict]) -> str:
    return "\n".join(message["content"] for message in messages if message.get("role") == "user")


def _history_for_model(messages: list[dict]) -> list[dict]:
    converted = []
    for message in messages:
        content = message["content"]
        runs = (message.get("meta") or {}).get("tool_runs") or []
        if runs:
            compact = []
            for run in runs:
                if run.get("ok"):
                    compact.append(f"{run['name']} = {json.dumps(run.get('output'), default=str)[:800]}")
                else:
                    compact.append(f"{run['name']} error: {run.get('error')}")
            content += "\n\nDeterministic results already computed:\n" + "\n".join(compact)
        converted.append({"role": message["role"], "content": content})
    return converted


def retrieved_records(hits) -> list[dict]:
    records = []
    for hit in hits:
        records.append(
            {
                "citation": hit.citation(),
                "filename": hit.filename,
                "category": hit.category,
                "score": round(float(hit.score), 3),
                "excerpt": hit.text[:500],
                "verified": hit.verified,
                "ocr": hit.ocr,
            }
        )
    return records


def cited_in_answer(content: str, hits) -> list[str]:
    """Files the answer actually names. Retrieval alone is not a citation."""

    lowered = (content or "").lower()
    named: list[str] = []
    for hit in hits:
        if hit.filename.lower() in lowered or hit.relative_path.lower() in lowered:
            citation = hit.citation()
            if citation not in named:
                named.append(citation)
    return named


def _hit_blocks(hits) -> list[str]:
    blocks = []
    for hit in hits:
        blocks.append(
            f"[source={hit.relative_path} page={hit.page} category={hit.category} extraction={hit.method} ocr={hit.ocr} score={hit.score:.3f}]\n{hit.text}"
        )
    return blocks
