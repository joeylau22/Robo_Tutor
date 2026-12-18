"""Terminal interface.

Commands:
  python -m robotutor doctor
  python -m robotutor index [--rebuild] [--semantic]
  python -m robotutor search QUERY
  python -m robotutor chat [--no-rag] [--mode MODE]
  python -m robotutor benchmark [--check] [--live]
  python -m robotutor smoke
"""

from __future__ import annotations

import argparse
import sys

from robotutor.config import apply_profile, load_settings
from robotutor.conversation import ConversationError
from robotutor.core import Tutor, open_index
from robotutor.doctor import doctor_report, format_doctor
from robotutor.indexing import fts_query
from robotutor.math.registry import execute, list_tools
from robotutor.ollama_client import OllamaClient, OllamaError


def replace_mode(settings, mode):
    from dataclasses import replace

    from robotutor.config import validate_settings

    return validate_settings(replace(settings, mode=mode))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robotutor", description="Offline probabilistic robotics tutor")
    parser.add_argument("command", choices=["doctor", "index", "search", "chat", "benchmark", "smoke", "tools"])
    parser.add_argument("query", nargs="*")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--no-rag", action="store_true")
    parser.add_argument("--mode", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ablation", default="A")
    parser.add_argument("--category", action="append", default=None)
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.profile:
        settings = apply_profile(settings, args.profile)
    if args.mode:
        settings = replace_mode(settings, args.mode)
    if args.no_rag:
        from dataclasses import replace

        settings = replace(settings, retrieval_enabled=False)
    if args.command == "doctor":
        print(format_doctor(doctor_report(settings)))
        return 0
    if args.command == "tools":
        for tool in list_tools():
            print(f"{tool['name']}: {tool['description']}")
        return 0
    if args.command == "index":
        return _index(settings, args)
    if args.command == "search":
        return _search(settings, " ".join(args.query), args.category)
    if args.command == "chat":
        return _chat(settings)
    if args.command == "benchmark":
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from benchmarks.run import run_benchmark

        return run_benchmark(settings, live=args.live, limit=args.limit, ablation=args.ablation)
    if args.command == "smoke":
        return _smoke(settings)
    parser.error("unknown command")
    return 2


def _index(settings, args) -> int:
    index = open_index(settings)
    embedder = None
    if args.semantic:
        client = OllamaClient(settings.base_url, settings.timeout_seconds)

        def embedder(texts):
            return client.embeddings(settings.embedding_model, texts)

        print(
            "Semantic indexing loads the embedding model. If GPT-OSS is resident, this can push the machine into swap. "
            "The chat path unloads the embedding model before generation."
        )
    summary = index.build(
        rebuild=args.rebuild,
        semantic=args.semantic,
        embedder=embedder,
        embedding_model=settings.embedding_model if args.semantic else None,
        progress=lambda path, index_number, total, state: print(f"[{index_number}/{total}] {state}: {path}"),
    )
    _print_summary(summary)
    index.close()
    return 0


def _print_summary(summary: dict) -> None:
    print(
        "\n".join(
            [
                f"Documents: {summary['documents']}",
                f"Pages: {summary['pages']}",
                f"Chunks: {summary['chunks']}",
                f"OCR pages: {summary['ocr_pages']}",
                f"Failed pages: {summary['failed_pages']}",
                f"FTS rows: {summary['fts_rows']} (consistent={summary['consistent']})",
                f"Embeddings: {summary['embedded_chunks']} model={summary['embedding_model']}",
                f"Duplicate chunk groups: {summary['duplicate_chunk_groups']}",
                f"Updated: {summary['updated_at']}",
                f"Index file: {summary['disk_bytes']} bytes",
            ]
        )
    )


def _search(settings, query: str, categories) -> int:
    if not query.strip():
        print("Provide a search query.", file=sys.stderr)
        return 2
    index = open_index(settings)
    print(f"FTS query: {fts_query(query) or '(empty)'}")
    hits = index.keyword_search(query, settings.top_k, categories)
    if not hits:
        print("No matches.")
        return 0
    for hit in hits:
        print(f"\n{hit.citation()}  [{hit.category}, {hit.method}, score={hit.score:.4f}]")
        print(hit.text[:500])
    index.close()
    return 0


def _chat(settings) -> int:
    try:
        client = OllamaClient(settings.base_url, settings.timeout_seconds)
    except OllamaError as exc:
        print(exc, file=sys.stderr)
        return 1
    tutor = Tutor(settings, client=client)
    tutor.new_conversation()
    print("RoboTutor local chat. /help lists commands. Answers stay on this machine.")
    print(f"Model: {settings.model}  mode: {settings.mode}  retrieval: {settings.retrieval_enabled}")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in {"/quit", "/exit"}:
            return 0
        if text == "/help":
            print(
                "/help  /quit  /clear  /reset  /mode NAME  /profile NAME  /sources  /stats\n"
                "/save TITLE  /load ID  /delete ID CONFIRM  /export  /tools"
            )
            continue
        if text == "/clear":
            tutor.new_conversation()
            print("Started a new conversation.")
            continue
        if text == "/reset":
            tutor.reset_problem()
            print("Problem state cleared.")
            continue
        if text.startswith("/mode"):
            mode = text.split(maxsplit=1)[1] if len(text.split()) > 1 else ""
            try:
                tutor.set_mode(mode)
            except Exception as exc:
                print(exc)
            else:
                print(f"Mode is {tutor.settings.mode}.")
            continue
        if text.startswith("/profile"):
            name = text.split(maxsplit=1)[1] if len(text.split()) > 1 else ""
            try:
                tutor.settings = apply_profile(tutor.settings, name)
            except Exception as exc:
                print(exc)
            else:
                print(f"Profile {name}: context {tutor.settings.context_length}, reasoning {tutor.settings.reasoning_effort}.")
            continue
        if text == "/sources":
            print("\n".join(tutor._last_citations) or "No sources for the latest reply.")
            continue
        if text == "/stats":
            if tutor.messages and tutor.messages[-1].get("meta"):
                print(tutor.messages[-1]["meta"].get("metrics"))
                print("Estimated prompt tokens are character-based, not tokenizer counts.")
            else:
                print("No generation yet.")
            continue
        if text.startswith("/save"):
            title = text.split(maxsplit=1)[1] if len(text.split()) > 1 else ""
            try:
                tutor.store.rename(tutor.conversation_id, title)
            except ConversationError as exc:
                print(exc)
            else:
                print(f"Saved as {title!r}. Id: {tutor.conversation_id}")
            continue
        if text.startswith("/load"):
            identifier = text.split(maxsplit=1)[1] if len(text.split()) > 1 else ""
            try:
                tutor.load(identifier.strip())
            except ConversationError as exc:
                print(exc)
            else:
                print(f"Loaded {tutor.conversation_id}.")
            continue
        if text.startswith("/delete"):
            parts = text.split()
            if len(parts) != 3 or parts[2] != "CONFIRM":
                print("Use /delete CONVERSATION_ID CONFIRM")
                continue
            try:
                tutor.store.delete(parts[1], confirm=True)
            except ConversationError as exc:
                print(exc)
            else:
                print("Deleted.")
            continue
        if text == "/export":
            print(tutor.store.export_markdown(tutor.conversation_id))
            continue
        if text == "/tools":
            for tool in list_tools():
                print(f"{tool['name']}: {tool['description']}")
            continue
        if text.startswith("/calc"):
            _manual_calc(text)
            continue
        result = tutor.reply(text, on_content=lambda token: print(token, end="", flush=True), on_status=lambda status: print(f"\n[{status}]", flush=True))
        print()
        if result.tool_runs:
            print("\nDeterministic calculations:")
            for run in result.tool_runs:
                print(f"- {run['name']} ok={run['ok']} seconds={run['seconds']:.4f}")
                print(f"  inputs: {run['arguments']}")
                print(f"  output: {run['output'] if run['ok'] else run['error']}")
        if result.retrieved:
            print("Retrieved:")
            for item in result.retrieved:
                print(f"- {item['citation']} [{item['category']}] score={item['score']}")
        if result.cited:
            print("Named in the answer: " + "; ".join(result.cited))
        elif result.retrieved:
            print("The answer did not name a retrieved file.")
        if result.conflict_note:
            print(result.conflict_note)
        if result.warning:
            print("Warning:", result.warning)
        if result.metrics:
            last = result.metrics[-1]
            if last.get("tokens_per_second") is not None:
                print(
                    f"Generation: {last.get('generation_tokens')} tokens in {last.get('generation_seconds')} s "
                    f"({last.get('tokens_per_second'):.2f} tokens/s), done_reason={last.get('done_reason')}"
                )


def _manual_calc(text: str) -> None:
    """/calc TOOL then a JSON object on the same line after the name."""

    import json

    body = text[len("/calc") :].strip()
    if not body:
        print("Usage: /calc tool_name {\"argument\": 1}")
        return
    name, _, raw = body.partition(" ")
    try:
        arguments = json.loads(raw or "{}")
    except json.JSONDecodeError:
        print("Arguments must be a JSON object.")
        return
    run = execute(name, arguments)
    print(run.as_dict())


def _smoke(settings) -> int:
    client = OllamaClient(settings.base_url, settings.timeout_seconds)
    running = client.running_models()
    for item in running:
        name = item.get("name") or ""
        if settings.embedding_model in name and settings.model not in name:
            print(f"Unloading {name} before the chat-model smoke test.")
            client.unload(name)
    from robotutor.memory import memory_report

    before = memory_report()
    print(f"MemAvailable before load: {before['mem_available']}")
    result = client.chat(
        model=settings.model,
        messages=[{"role": "user", "content": "Reply with exactly one word: ready"}],
        think="low",
        options={"num_ctx": 2048, "num_predict": 128},
        keep_alive=settings.keep_alive,
    )
    after = memory_report()
    print("ANSWER:", result.content)
    print("THINKING_CHARS:", len(result.thinking))
    print("STATUS:", result.status)
    print("WARNING:", result.warning)
    print("METRICS:", result.metrics.as_dict())
    print(f"MemAvailable after: {after['mem_available']}")
    print(f"Swap used before/after: {before['swap_used']} / {after['swap_used']}")
    return 0 if result.content.strip() else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
