"""Loaders for user-owned prompt files.

The system prompt and the search_wikipedia tool description are both authored
by the prompt engineer (this is a take-home for that role) and live as plain
markdown files outside the package. The loaders refuse to load while a file
still contains the `[TODO:` placeholder marker — failing fast at startup beats
shipping a placeholder string to the model or to the tool definition.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
SYSTEM_PROMPT_PATH = PROMPTS_DIR / "system.md"
SYSTEM_BASELINE_PROMPT_PATH = PROMPTS_DIR / "system_baseline.md"
TOOL_DESCRIPTION_PATH = PROMPTS_DIR / "tool_description.md"

PLACEHOLDER_MARKER = "[TODO:"


class PromptNotWrittenError(RuntimeError):
    """Raised when a user-owned prompt file still has the [TODO:] placeholder."""


def load_system_prompt() -> str:
    return _load_or_refuse(SYSTEM_PROMPT_PATH, "system prompt")


def load_baseline_system_prompt() -> str:
    """Baseline (no-tool) system prompt — used by the regression-prong no-tool mode
    to give the model a clean apples-to-apples comparison without contamination
    from references to the search_wikipedia tool.
    """
    return _load_or_refuse(SYSTEM_BASELINE_PROMPT_PATH, "baseline system prompt")


def load_tool_description() -> str:
    return _load_or_refuse(TOOL_DESCRIPTION_PATH, "tool description")


def _load_or_refuse(path: Path, label: str) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text or text.startswith(PLACEHOLDER_MARKER):
        raise PromptNotWrittenError(
            f"{label} not written yet (placeholder marker `[TODO:` present in {path}). "
            "Edit this file before running the agent."
        )
    return text


def hash_text(text: str) -> str:
    """First 12 hex chars of SHA-256. Compact, sufficient for trace bookkeeping."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
