"""Trace shape for agent runs. One Trace per agent invocation; one
ToolCallTrace per tool call within that run.

Designed for JSONL emission: dataclasses with `asdict` give plain dict/list/scalar
output, no extra serialization layer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCallTrace:
    query: str               # original query string the model issued
    title: str | None        # resolved Wikipedia title (post-redirect) or None
    latency_ms: int          # wall time of this single tool call
    is_thin: bool
    is_disambiguation: bool
    n_alt_titles: int
    extract_word_count: int  # post-cap word count actually surfaced to the model
    error: str | None = None


@dataclass
class Trace:
    prompt: str
    mode: str                                  # "with-tool" | "no-tool"
    model: str
    system_prompt_hash: str                    # sha256 prefix; tracks prompt iteration
    answer: str                                # may be partial if stop_reason=="max_iter_cap"
    stop_reason: str                           # API stop_reason or "max_iter_cap"
    latency_ms: int                            # wall time of the full run
    n_tool_calls: int
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)  # cumulative across iterations
    prompt_id: str | None = None               # required for eval rows; None for ad-hoc CLI

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
