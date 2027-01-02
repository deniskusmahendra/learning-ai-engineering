"""Streamlit chat UI for the single research agent."""

import json
import logging
import os
import time
from collections.abc import Iterator
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage
from research_agent import MODEL_NAME, build_agent

logger = logging.getLogger(__name__)

REQUIRED_ENV_VARS = ("GROQ_API_KEY", "TAVILY_API_KEY")
RESULT_PREVIEW_CHARS = 1200
SUGGESTIONS = [
    "What's the current weather in Jakarta?",
    "What are the latest AI news stories?",
    "Summarize the latest trends in agentic AI.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def reset_chat() -> None:
    st.session_state.messages = []


def missing_required_keys() -> list[str]:
    return [name for name in REQUIRED_ENV_VARS if not os.getenv(name)]


@st.cache_resource(show_spinner=False)
def get_agent():
    return build_agent()


def for_markdown(text: str) -> str:
    """Escape dollar signs so prices are not rendered as LaTeX math."""
    return text.replace("$", r"\$")


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


def truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def tool_label(name: str, args: dict[str, Any], *, done: bool) -> str:
    if name == "get_weather_data":
        city = str(args.get("city", "the city"))
        return f"{'Checked' if done else 'Checking'} the weather in {city}"
    if name == "tavily_search":
        query = truncate(str(args.get("query", "")), 48)
        base = "Searched the web" if done else "Searching the web"
        return f'{base} for "{query}"' if query else base
    return f"{'Ran' if done else 'Running'} {name}"


def result_preview(result: str) -> str:
    text = result.strip()
    if len(text) <= RESULT_PREVIEW_CHARS:
        return text or "(empty result)"
    return text[:RESULT_PREVIEW_CHARS].rstrip() + "\n… (truncated)"


def populate_step(widget: Any, step: dict[str, Any]) -> None:
    args = step.get("args") or {}
    if args:
        widget.caption("Arguments")
        widget.code(
            json.dumps(args, indent=2, ensure_ascii=False),
            language="json",
            wrap_lines=True,
        )
    widget.caption("Result")
    widget.code(
        result_preview(step.get("result", "")),
        language="text",
        wrap_lines=True,
    )


def render_past_step(step: dict[str, Any]) -> None:
    widget = st.status(
        step["label"],
        type="step",
        state=step.get("state", "complete"),
    )
    populate_step(widget, step)


def stream_agent_response(
    agent: Any,
    history: list[dict[str, str]],
    status: Any,
    turn_state: dict[str, Any],
) -> Iterator[str]:
    """Stream answer tokens while updating the status timeline with tool steps."""
    started = time.perf_counter()
    reasoning_parts: list[str] = []
    answer_parts: list[str] = []
    fallback_answer = {"text": ""}
    steps: dict[str, dict[str, Any]] = {}
    step_ids: list[str] = []
    step_widgets: dict[str, Any] = {}
    last_reasoning_update = 0.0

    with status:
        reasoning_slot = st.empty()

    def show_reasoning(*, force: bool = False) -> None:
        nonlocal last_reasoning_update
        text = "".join(reasoning_parts).strip()
        if not text:
            return
        now = time.perf_counter()
        if not force and now - last_reasoning_update < 0.2:
            return
        last_reasoning_update = now
        reasoning_slot.markdown(f"**Reasoning**\n\n{for_markdown(text)}")

    def create_step(call_id: str, name: str, args: dict[str, Any]) -> None:
        running_label = tool_label(name, args, done=False)
        with status:
            widget = st.status(running_label, type="step")
        steps[call_id] = {
            "id": call_id,
            "name": name,
            "label": tool_label(name, args, done=True),
            "args": args,
            "result": "",
            "state": "running",
        }
        step_widgets[call_id] = widget
        step_ids.append(call_id)

    def finish_step(call_id: str, result: str, *, is_error: bool) -> None:
        step = steps.get(call_id)
        if step is None:
            return
        step["result"] = result
        step["state"] = "error" if is_error else "complete"
        widget = step_widgets.pop(call_id, None)
        if widget is not None:
            populate_step(widget, step)
            widget.update(label=step["label"], state=step["state"])

    def handle_update(update: Any) -> None:
        if not isinstance(update, dict):
            return
        messages = update.get("messages") or []
        for message in messages:
            if isinstance(message, AIMessage) and message.tool_calls:
                for raw_call in message.tool_calls:
                    call_id = raw_call.get("id") or f"call-{len(step_ids)}"
                    name = raw_call.get("name") or "tool"
                    args = raw_call.get("args")
                    create_step(call_id, name, args if isinstance(args, dict) else {})
            elif isinstance(message, AIMessage) and not message.tool_calls:
                text = content_to_text(message.content)
                if text:
                    fallback_answer["text"] = text
            elif isinstance(message, ToolMessage):
                result = content_to_text(message.content)
                is_error = (
                    getattr(message, "status", "success") == "error"
                    or result.startswith("Error:")
                )
                finish_step(message.tool_call_id, result, is_error=is_error)

    try:
        for mode, payload in agent.stream(
            {"messages": history}, stream_mode=["updates", "messages"]
        ):
            if mode == "messages":
                chunk, metadata = payload
                if metadata.get("langgraph_node") != "model":
                    continue
                reasoning = chunk.additional_kwargs.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    reasoning_parts.append(reasoning)
                    show_reasoning()
                text = content_to_text(chunk.content)
                if text:
                    answer_parts.append(text)
                    yield for_markdown(text)
            elif mode == "updates":
                for update in payload.values():
                    handle_update(update)
    except Exception:
        status.update(label="Agent failed", state="error")
        raise
    else:
        show_reasoning(force=True)
        for call_id in step_ids:
            if steps[call_id]["state"] == "running":
                finish_step(call_id, "No result returned.", is_error=True)

        elapsed = time.perf_counter() - started
        tool_count = len(step_ids)
        if tool_count:
            noun = "tool" if tool_count == 1 else "tools"
            label = f"Used {tool_count} {noun} · {elapsed:.1f}s"
        else:
            label = f"Thought for {elapsed:.1f}s"
        status.update(label=label, state="complete")

        if not answer_parts and fallback_answer["text"]:
            answer_parts.append(fallback_answer["text"])
            yield for_markdown(fallback_answer["text"])

        turn_state["answer"] = "".join(answer_parts)
        turn_state["reasoning"] = "".join(reasoning_parts).strip()
        turn_state["steps"] = [
            {
                "id": steps[call_id]["id"],
                "name": steps[call_id]["name"],
                "label": steps[call_id]["label"],
                "args": steps[call_id]["args"],
                "result": steps[call_id]["result"],
                "state": steps[call_id]["state"],
            }
            for call_id in step_ids
        ]
        turn_state["label"] = label


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Research assistant",
    page_icon=":material/travel_explore:",
    layout="centered",
)

st.title("Research assistant")
st.caption(
    "Ask a question — the agent can search the web and check the current weather."
)

missing_keys = missing_required_keys()
if missing_keys:
    st.error(
        "Missing required API keys: "
        + ", ".join(missing_keys)
        + ". Add them to the `.env` file at the repository root, then restart the app.",
        icon=":material/key_off:",
    )
    st.stop()

st.session_state.setdefault("messages", [])

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.button(
        "New chat",
        icon=":material/add_comment:",
        width="stretch",
        on_click=reset_chat,
    )
    st.divider()
    st.caption(f"Model · `{MODEL_NAME}`")
    st.markdown("**Tools**")
    st.markdown(
        "- **Web search** — Tavily, top 3 results\n"
        "- **Current weather** — Weatherstack"
    )
    if not os.getenv("WEATHERSTACK_API_KEY"):
        st.warning(
            "WEATHERSTACK_API_KEY is not set, so the weather tool will return an error.",
            icon=":material/key_off:",
        )

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(for_markdown(message["content"]))
            continue

        steps = message.get("steps") or []
        reasoning = message.get("reasoning") or ""
        if steps or reasoning:
            with st.status(
                message.get("label", "Done"),
                type="compact",
                state="complete",
                expanded=False,
            ) as past_status:
                if reasoning:
                    past_status.markdown(f"**Reasoning**\n\n{for_markdown(reasoning)}")
                for step in steps:
                    render_past_step(step)
        st.markdown(for_markdown(message["content"]))

# ---------------------------------------------------------------------------
# Chat input and suggestions
# ---------------------------------------------------------------------------
prompt = st.chat_input(
    "Ask about the weather or research anything",
    submit_mode="stop",
)

if not st.session_state.messages:
    suggestions = st.empty()
    selected = suggestions.pills(
        "Suggested questions",
        SUGGESTIONS,
        label_visibility="collapsed",
    )
    if selected:
        prompt = selected
    if prompt:
        suggestions.empty()

# ---------------------------------------------------------------------------
# Run the agent
# ---------------------------------------------------------------------------
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(for_markdown(prompt))

    history = [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        status = st.status(":shimmer[Thinking]", type="compact", expanded=False)
        answer_slot = st.container()
        turn_state: dict[str, Any] = {}

        try:
            with answer_slot:
                st.write_stream(
                    stream_agent_response(get_agent(), history, status, turn_state)
                )
        except Exception as exc:
            logger.exception("Agent run failed")
            status.update(label="Request failed", state="error")
            st.error(
                f"The agent could not complete the request: {exc}",
                icon=":material/error:",
            )
        else:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": turn_state.get("answer", ""),
                    "reasoning": turn_state.get("reasoning", ""),
                    "steps": turn_state.get("steps", []),
                    "label": turn_state.get("label", "Done"),
                }
            )
