"""Local academic interface. It binds through the launch script to 127.0.0.1 and does not load remote UI assets."""

from __future__ import annotations

import json
from dataclasses import replace

import streamlit as st

from robotutor.config import CONTEXT_CHOICES, REASONING_CHOICES, TUTOR_MODES, apply_profile, load_settings, validate_settings
from robotutor.conversation import ConversationError
from robotutor.core import Tutor
from robotutor.display import prepare_math_markdown
from robotutor.doctor import doctor_report
from robotutor.math.registry import execute, list_tools
from robotutor.ollama_client import OllamaClient, OllamaError
from robotutor.parsing import parse_numeric_table

st.set_page_config(page_title="RoboTutor Local", layout="wide")
st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: "Liberation Sans", "DejaVu Sans", sans-serif; }
    .block-container { padding-top: 1.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

VECTOR_ARGUMENTS = {
    "standard_deviations",
    "x",
    "x_pred",
    "u",
    "z",
    "predicted_z",
    "innovation_vector",
    "state",
    "prior",
    "likelihood",
    "weights",
    "values",
}
MATRIX_ARGUMENTS = {
    "correlation_matrix",
    "covariance",
    "P",
    "F",
    "Q",
    "B",
    "H",
    "R",
    "P_pred",
    "new_covariance",
    "cross_covariance",
}
ROUTINE_TOOLS = [
    "covariance_from_correlations",
    "check_covariance",
    "kalman_gain",
    "ekf_update",
    "kalman_predict",
    "bearing_jacobian",
    "range_bearing_jacobian",
    "wrap_angle",
    "bayes_update",
]


def _settings_from_sidebar(base):
    st.sidebar.header("Session")
    # The sidebar probe must stay short. Chat uses the configured timeout,
    # because the first GPT-OSS load returns no bytes for longer than 5 seconds.
    probe = OllamaClient(base.base_url, timeout=5)
    client = OllamaClient(base.base_url, timeout=base.timeout_seconds)
    try:
        models = [item["name"] for item in probe.list_models()]
        running = [item.get("name") for item in probe.running_models()]
        st.sidebar.caption(f"Ollama connected. Resident: {', '.join(running) or 'none'}.")
    except OllamaError as exc:
        models = []
        st.sidebar.error(str(exc))
    model = st.sidebar.selectbox("Model", models or [base.model], index=(models.index(base.model) if base.model in models else 0))
    mode = st.sidebar.selectbox("Tutoring mode", sorted(TUTOR_MODES), index=sorted(TUTOR_MODES).index(base.mode))
    profile = st.sidebar.selectbox("Resource profile", ["normal", "low_memory", "deep"], index=["normal", "low_memory", "deep"].index(base.profile))
    reasoning = st.sidebar.selectbox("Reasoning effort", ["low", "medium", "high"], index=["low", "medium", "high"].index(base.reasoning_effort))
    context = st.sidebar.selectbox("Context length", [2048, 4096, 8192], index=[2048, 4096, 8192].index(base.context_length))
    budget = st.sidebar.select_slider("Response budget", options=[512, 1024, 1536, 2048], value=min(base.max_output_tokens, 2048))
    retrieval = st.sidebar.checkbox("Retrieval", value=base.retrieval_enabled)
    retrieval_mode = st.sidebar.selectbox("Retrieval mode", ["keyword", "semantic", "hybrid"], index=["keyword", "semantic", "hybrid"].index(base.retrieval_mode))
    if retrieval_mode != "keyword":
        st.sidebar.caption("Semantic search loads nomic-embed-text and can evict GPT-OSS. Keyword search does not.")
    categories = st.sidebar.multiselect(
        "Source categories",
        ["templates", "notes", "lectures", "textbooks", "homework", "exams", "solutions"],
        default=[],
    )
    excluded = st.sidebar.text_input("Exclude files (comma-separated names)")
    settings = apply_profile(base, profile)
    settings = validate_settings(
        replace(
            settings,
            model=model,
            mode=mode,
            profile=profile,
            reasoning_effort=reasoning if reasoning in REASONING_CHOICES else settings.reasoning_effort,
            context_length=context if context in CONTEXT_CHOICES else settings.context_length,
            max_output_tokens=int(budget),
            retrieval_enabled=retrieval,
            retrieval_mode=retrieval_mode,
        )
    )
    return settings, client, [item.strip() for item in excluded.split(",") if item.strip()], categories or None


def _show_sources(meta: dict) -> None:
    retrieved = meta.get("retrieved") or []
    cited = meta.get("cited") or []
    if not retrieved and not cited and meta.get("citations"):
        retrieved = [{"citation": item, "score": None, "category": "", "excerpt": ""} for item in meta["citations"]]
    if retrieved:
        with st.expander(f"Retrieved passages ({len(retrieved)})"):
            for item in retrieved:
                score = item.get("score")
                score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"
                st.markdown(f"`{item.get('citation', '')}` · {item.get('category', '')} · score {score_text}")
                excerpt = item.get("excerpt") or ""
                if excerpt:
                    st.text(excerpt[:500])
    if cited:
        st.caption("Named in the answer: " + "; ".join(f"`{item}`" for item in cited))
    elif retrieved:
        st.caption("The answer did not name these files. The list above is what was retrieved.")


def _render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(prepare_math_markdown(message["content"] or "_(empty)_"))
        meta = message.get("meta") or {}
        for run in meta.get("tool_runs") or []:
            with st.expander(f"Deterministic tool: {run['name']} ({'ok' if run['ok'] else 'failed'})"):
                st.write(f"Execution seconds: {run['seconds']:.4f}")
                st.write("Inputs")
                st.json(run["arguments"])
                st.write("Output" if run["ok"] else "Error")
                st.json(run["output"] if run["ok"] else {"error": run["error"]})
                st.caption("This verifies the calculation that was executed. It does not verify the physical model.")
        _show_sources(meta)
        if meta.get("conflict_note"):
            st.info(meta["conflict_note"])
        if meta.get("warning"):
            st.warning(meta["warning"])
        metrics = meta.get("metrics") or []
        if metrics and metrics[-1].get("tokens_per_second") is not None:
            last = metrics[-1]
            st.caption(
                f"{last.get('generation_tokens')} generated tokens, "
                f"{last.get('tokens_per_second'):.2f} tokens/s, status {meta.get('status')}. "
                "Prompt-token figures elsewhere are estimates, not tokenizer counts."
            )


def _problem_panel(tutor: Tutor) -> None:
    st.subheader("Current problem")
    problem = tutor.problem
    statement = st.text_area("Problem statement", problem.statement, height=120)
    state = st.text_input("State variables", ", ".join(problem.state_variables))
    control = st.text_input("Control inputs", ", ".join(problem.control_variables))
    measurement = st.text_input("Measurements", ", ".join(problem.measurement_variables))
    assumptions = st.text_area("Assumptions", "\n".join(problem.assumptions), height=100)
    formulas = st.text_area("Equations", "\n".join(problem.formulas), height=80)
    st.caption(f"Version {problem.version}. Confirmed: {problem.confirmed}. Stale results: {problem.stale_results}.")
    if problem.unresolved:
        st.warning("Unresolved: " + "; ".join(problem.unresolved))
    col1, col2 = st.columns(2)
    if col1.button("Save corrections"):
        tutor.update_problem(
            statement=statement,
            state_variables=[item.strip() for item in state.split(",") if item.strip()],
            control_variables=[item.strip() for item in control.split(",") if item.strip()],
            measurement_variables=[item.strip() for item in measurement.split(",") if item.strip()],
            assumptions=[item.strip() for item in assumptions.splitlines() if item.strip()],
            formulas=[item.strip() for item in formulas.splitlines() if item.strip()],
        )
        st.rerun()
    if col2.button("Reset problem"):
        tutor.reset_problem()
        st.rerun()


def _knowledge_panel(tutor: Tutor) -> None:
    st.subheader("Knowledge base")
    index = tutor.index
    if index is None:
        from robotutor.core import open_index

        index = open_index(tutor.settings)
        tutor.index = index
    summary = index.summary()
    st.write(
        {
            "documents": summary["documents"],
            "pages": summary["pages"],
            "chunks": summary["chunks"],
            "ocr_pages": summary["ocr_pages"],
            "failed_pages": summary["failed_pages"],
            "embeddings": summary["embedded_chunks"],
            "embedding_model": summary["embedding_model"],
            "updated": summary["updated_at"],
            "disk_bytes": summary["disk_bytes"],
        }
    )
    semantic = st.checkbox("Also compute embeddings", value=False)
    if st.button("Update index"):
        embedder = None
        if semantic:
            def embedder(texts, client=tutor.client, model=tutor.settings.embedding_model):
                return client.embeddings(model, texts)

        with st.spinner("Indexing local documents"):
            summary = index.build(
                semantic=semantic,
                embedder=embedder,
                embedding_model=tutor.settings.embedding_model if semantic else None,
            )
        st.json(summary)
    query = st.text_input("Retrieval test")
    if query:
        hits = index.keyword_search(query, tutor.settings.top_k, tutor.categories, tutor.exclude)
        for hit in hits:
            st.markdown(f"`{hit.citation()}` · {hit.category} · {hit.method} · score {hit.score:.3f}")
            st.text(hit.text[:700])
            if hit.warnings and hit.warnings != "[]":
                st.caption(hit.warnings)


def _argument_input(name: str) -> object:
    if name in {"landmark_index", "component_index", "seed"}:
        return st.number_input(name, value=0, step=1, key=f"arg-{name}")
    if name == "layout":
        return st.selectbox(name, ["xy_fixed_heading", "xytheta"], key=f"arg-{name}")
    if name == "heading":
        return st.number_input(name, value=0.0, format="%.6f", key=f"arg-{name}")
    if name in {"process_noise_is_state_space"}:
        return st.checkbox(name, value=True, key=f"arg-{name}")
    if name in MATRIX_ARGUMENTS:
        return parse_numeric_table(st.text_area(name, "1 0; 0 1", key=f"arg-{name}")).tolist()
    if name in VECTOR_ARGUMENTS or name.endswith("_vector") or name.endswith("_deviations"):
        return parse_numeric_table(st.text_area(name, "0 0", key=f"arg-{name}")).reshape(-1).tolist()
    if name == "angle":
        return st.number_input(name, value=0.0, format="%.6f", key=f"arg-{name}")
    return st.text_input(name, key=f"arg-{name}")


def _math_panel(tutor: Tutor) -> None:
    st.subheader("Mathematics")
    st.caption("Runs the local engine. The language model is not asked to invent these numbers.")
    choice = st.selectbox("Tool", ROUTINE_TOOLS)
    spec = None
    from robotutor.math.registry import REGISTRY

    spec = REGISTRY[choice]
    arguments = {}
    for field in spec.schema.get("required", []):
        arguments[field] = _argument_input(field)
    advanced = st.checkbox("Edit raw JSON instead")
    if advanced:
        raw = st.text_area("Arguments JSON", json.dumps(arguments), height=160)
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError as exc:
            st.error(str(exc))
            return
    if st.button("Run calculation"):
        run = execute(choice, arguments)
        st.session_state["last_tool_run"] = run.as_dict()
    run = st.session_state.get("last_tool_run")
    if run:
        st.write(f"Status: {'validated' if run['ok'] else 'failed'} in {run['seconds']:.4f}s")
        st.json(run["output"] if run["ok"] else {"error": run["error"]})
        output = run.get("output") or {}
        for key in ("latex", "jacobian_latex", "covariance_latex", "gain_latex"):
            if output.get(key):
                st.latex(output[key])
        if st.button("Ask the tutor to explain this result"):
            st.session_state["pending_prompt"] = (
                "Explain these deterministic results. Do not recompute them.\n\n"
                + json.dumps({"tool": run["name"], "inputs": run["arguments"], "output": run["output"], "error": run["error"]}, default=str)
            )
            st.rerun()


def main() -> None:
    base = load_settings()
    settings, client, exclude, categories = _settings_from_sidebar(base)
    if "conversation_id" not in st.session_state:
        fresh = Tutor(settings, client=client)
        st.session_state.conversation_id = fresh.new_conversation()
    tutor = Tutor(settings, client=client)
    try:
        tutor.load(st.session_state.conversation_id)
    except ConversationError:
        st.session_state.conversation_id = tutor.new_conversation()
    tutor.exclude = exclude
    tutor.categories = categories
    saved = tutor.store.list_conversations()
    labels = {f"{item['title']} ({item['id'][:8]})": item["id"] for item in saved}
    selected = st.sidebar.selectbox("Saved conversations", ["(current)"] + list(labels))
    if selected != "(current)" and labels[selected] != tutor.conversation_id:
        st.session_state.conversation_id = labels[selected]
        st.rerun()
    title = st.sidebar.text_input("Rename current", "")
    if st.sidebar.button("Rename") and title.strip():
        tutor.store.rename(tutor.conversation_id, title.strip())
        st.rerun()
    if st.sidebar.button("New conversation"):
        st.session_state.conversation_id = tutor.new_conversation()
        st.rerun()
    delete_id = st.sidebar.text_input("Delete id")
    confirm = st.sidebar.checkbox("Confirm delete")
    if st.sidebar.button("Delete conversation"):
        if not confirm:
            st.sidebar.error("Check confirm delete first.")
        else:
            try:
                tutor.store.delete(delete_id.strip() or tutor.conversation_id, confirm=True)
            except ConversationError as exc:
                st.sidebar.error(str(exc))
            else:
                if delete_id.strip() in {"", tutor.conversation_id}:
                    st.session_state.conversation_id = tutor.new_conversation()
                st.rerun()
    if st.sidebar.button("Export Markdown"):
        st.sidebar.download_button(
            "Download",
            tutor.store.export_markdown(tutor.conversation_id),
            file_name="robotutor-conversation.md",
        )
    report = doctor_report(settings, client=client)
    with st.sidebar.expander("Machine"):
        st.text(f"Available RAM: {report['memory'].get('mem_available')}")
        st.text(f"Swap used: {report['memory'].get('swap_used')}")
        st.caption(report["warnings"][1] if len(report["warnings"]) > 1 else "")

    st.title("RoboTutor Local")
    st.caption(
        "Offline practice tutor for probabilistic robotics. "
        "Use during an assessment only with the instructor's authorization. "
        "The language model does not decide physical validity, and the calculator does not invent the model."
    )
    conversation, reference = st.columns([3, 2], gap="large")
    with conversation:
        for message in tutor.messages:
            _render_message(message)
        pending = st.session_state.pop("pending_prompt", None)
        prompt = pending or st.chat_input("Ask about the problem")
        if prompt:
            with st.chat_message("user"):
                st.write(prompt)
            with st.chat_message("assistant"):
                status = st.empty()
                body = st.empty()
                chunks: list[str] = []

                def on_token(token: str) -> None:
                    chunks.append(token)
                    body.markdown(prepare_math_markdown("".join(chunks)))

                status.caption("The local model is working. The first load can take about a minute, and this page stays quiet until tokens arrive.")
                result = tutor.reply(prompt, on_content=on_token, on_status=lambda value: status.caption(value))
                if result.status == "error":
                    st.error(result.content or result.warning or "The local model failed.")
                body.markdown(prepare_math_markdown(result.content or "_(empty)_"))
                if result.warning and result.status != "error":
                    st.warning(result.warning)
                _show_sources(
                    {
                        "retrieved": result.retrieved,
                        "cited": result.cited,
                    }
                )
            st.rerun()
    with reference:
        problem_tab, knowledge_tab, math_tab = st.tabs(["Problem", "Knowledge", "Mathematics"])
        with problem_tab:
            _problem_panel(tutor)
        with knowledge_tab:
            _knowledge_panel(tutor)
        with math_tab:
            _math_panel(tutor)


if __name__ == "__main__":
    main()
else:
    main()
