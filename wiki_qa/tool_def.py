"""Anthropic tool definition for search_wikipedia.

The `description` (loaded from prompts/tool_description.md) is a prompt-engineering
artifact authored by the user. The input schema is fixed by the wrapper contract.
"""

from __future__ import annotations

from typing import Any

from .prompts import load_tool_description

TOOL_NAME = "search_wikipedia"


def get_tool_definition() -> dict[str, Any]:
    return {
        "name": TOOL_NAME,
        "description": load_tool_description(),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (entity, topic, or phrase) to look up on Wikipedia.",
                }
            },
            "required": ["query"],
        },
    }
