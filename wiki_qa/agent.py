"""Agentic loop: Claude Sonnet + search_wikipedia tool.

Single entry point: `run(prompt, *, prompt_id=None, with_tool=True) -> Trace`.

Loop invariant: keep calling `messages.create` until stop_reason != "tool_use",
or until MAX_ITER iterations have run. On iter cap we exit cleanly with
`stop_reason="max_iter_cap"` and whatever assistant text was produced in the
last response — capped runs are data, not a fail.

`tool_choice` is hard-coded to "auto" because the product spec is explicit
that not-searching must remain a real option for stable facts, conversational
turns, tasks, etc. Do not change this to "any" or "required".

`with_tool=False` omits the `tools` parameter from the API call entirely —
zero tool exposure — for the regression prong's baseline-Claude comparison.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from typing import Any

import anthropic

from .prompts import hash_text, load_baseline_system_prompt, load_system_prompt
from .tool_def import TOOL_NAME, get_tool_definition
from .trace import ToolCallTrace, Trace
from .wiki import search_wikipedia

MODEL_ID = "claude-sonnet-4-6"
MAX_ITER = 6
MAX_TOKENS = 4096


def run(
    prompt: str,
    *,
    prompt_id: str | None = None,
    with_tool: bool = True,
) -> Trace:
    start = time.monotonic()
    # Pick the system prompt by mode. The tool-aware production prompt would
    # contaminate a no-tool baseline (model role-plays tool calls when the prompt
    # advertises a tool the API doesn't expose). The baseline prompt has no tool
    # references, so the no-tool comparison isolates the tool's effect.
    system_text = load_system_prompt() if with_tool else load_baseline_system_prompt()
    # Hash before substitution so trace bookkeeping is stable across days —
    # iterations of the prompt template change the hash, but daily date rolls don't.
    sys_hash = hash_text(system_text)
    system_text = _substitute_template(system_text)

    client = anthropic.Anthropic()
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

    create_kwargs: dict[str, Any] = {
        "model": MODEL_ID,
        "max_tokens": MAX_TOKENS,
        "system": system_text,
        "messages": messages,
    }
    if with_tool:
        create_kwargs["tools"] = [get_tool_definition()]
        create_kwargs["tool_choice"] = {"type": "auto"}

    tool_calls: list[ToolCallTrace] = []
    usage = {"input_tokens": 0, "output_tokens": 0}
    answer_text = ""
    final_stop_reason = "max_iter_cap"

    for _ in range(MAX_ITER):
        resp = client.messages.create(**create_kwargs)
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        # Always update answer_text from the latest response. If we exit via
        # tool_use → next-iter, this will be overwritten. If we exit cleanly
        # OR hit the iter cap, this is what we return.
        answer_text = "".join(b.text for b in resp.content if b.type == "text")

        if resp.stop_reason != "tool_use":
            final_stop_reason = resp.stop_reason
            break

        # Continue: append assistant message + execute tools + append tool_results.
        messages.append({"role": "assistant", "content": _serialize_blocks(resp.content)})

        tool_use_blocks = [b for b in resp.content if b.type == "tool_use"]
        result_blocks: list[dict[str, Any]] = []
        for tu in tool_use_blocks:
            result_block, trace_entry = _dispatch_tool(tu)
            tool_calls.append(trace_entry)
            result_blocks.append(result_block)

        messages.append({"role": "user", "content": result_blocks})

    latency_ms = int((time.monotonic() - start) * 1000)

    return Trace(
        prompt=prompt,
        prompt_id=prompt_id,
        mode="with-tool" if with_tool else "no-tool",
        model=MODEL_ID,
        system_prompt_hash=sys_hash,
        answer=answer_text,
        stop_reason=final_stop_reason,
        latency_ms=latency_ms,
        n_tool_calls=len(tool_calls),
        tool_calls=tool_calls,
        usage=usage,
    )


def _substitute_template(text: str) -> str:
    """Mustache-style placeholder substitution at call time. Currently supports
    `{{today}}` → ISO-format local date. Add more placeholders here as needed.
    """
    return text.replace("{{today}}", dt.date.today().isoformat())


def _serialize_blocks(content: list[Any]) -> list[dict[str, Any]]:
    """Convert Anthropic SDK content blocks to dicts for the next API call."""
    out: list[dict[str, Any]] = []
    for b in content:
        if b.type == "text":
            out.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        # Ignoring other block types — not exposed in this build.
    return out


def _dispatch_tool(tool_use_block: Any) -> tuple[dict[str, Any], ToolCallTrace]:
    """Execute a single tool_use block. Returns (tool_result block, trace entry).

    Only `search_wikipedia` is exposed. If the model ever calls a different
    tool name (shouldn't happen given the tool definition we send), we surface
    that as an error to both the model and the trace.
    """
    name = tool_use_block.name
    tu_input = tool_use_block.input or {}
    query = tu_input.get("query", "") if name == TOOL_NAME else ""

    tc_start = time.monotonic()
    error_msg: str | None = None
    result: dict[str, Any]

    if name != TOOL_NAME:
        error_msg = f"unknown tool: {name!r}"
        result = _empty_tool_payload(error_msg)
    else:
        try:
            result = search_wikipedia(query)
        except Exception as e:  # network, parse, API error — model can re-plan
            error_msg = f"{type(e).__name__}: {e}"
            result = _empty_tool_payload(error_msg)

    tc_latency = int((time.monotonic() - tc_start) * 1000)

    trace_entry = ToolCallTrace(
        query=query,
        title=result.get("title"),
        latency_ms=tc_latency,
        is_thin=bool(result.get("is_thin")),
        is_disambiguation=bool(result.get("is_disambiguation")),
        n_alt_titles=len(result.get("alt_titles") or []),
        extract_word_count=int(result.get("extract_word_count") or 0),
        error=error_msg,
    )

    result_block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": tool_use_block.id,
        "content": json.dumps(result),
    }
    if error_msg:
        result_block["is_error"] = True

    return result_block, trace_entry


def _empty_tool_payload(error_msg: str) -> dict[str, Any]:
    return {
        "title": None,
        "url": None,
        "extract": "",
        "is_thin": True,
        "is_disambiguation": False,
        "alt_titles": [],
        "extract_word_count": 0,
        "error": error_msg,
    }
