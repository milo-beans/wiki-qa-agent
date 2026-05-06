"""Wikipedia search via the MediaWiki action API.

Single public entry point: `search_wikipedia(query)`. Returns a structured dict
intended to be JSON-serialized into a `tool_result` block for the model.

The wrapper — not the system prompt — owns:
  - thin-result detection (`is_thin`): full-extract word count <= 200 OR any
    page category contains "stubs".
  - disambiguation detection (`is_disambiguation`): MediaWiki `pageprops.disambiguation`.
  - extract length cap (`extract` truncated to 1000 words at a clean word boundary).
  - alt_titles surfaced from the next 3-5 search results so the model can recover
    from a wrong top-1 without a second tool call.

Top-1 selection is exactly the first result from `generator=search` (MediaWiki
relevance ranking), no other signal. Disambiguation pages are returned as-is;
the model decides whether to re-search with a more specific query.
"""

from __future__ import annotations

import time
import urllib.parse
from typing import Any

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "wiki-qa-agent/0.1 (Anthropic Prompt Eng take-home)"
TIMEOUT_S = 10
THIN_WORD_THRESHOLD = 200
EXTRACT_WORD_CAP = 1000
SEARCH_LIMIT = 6  # 1 top + up to 5 alt_titles
RETRY_AFTER_CAP_S = 5  # eval-spec v2: single retry on 429, capped sleep


class WikiAPIError(Exception):
    """MediaWiki API returned an error response."""


def search_wikipedia(query: str) -> dict[str, Any]:
    """Search English Wikipedia and return the top hit as a structured dict.

    Returns keys: title, url, extract, is_thin, is_disambiguation, alt_titles,
    extract_word_count. On zero results, returns the empty-result shape with
    `is_thin=True` and `title=None`.

    Two HTTP calls: (1) search to rank by MediaWiki relevance, (2) fetch full
    plain-text extract + categories + pageprops for the top-1 title. We can't
    do this in one call: combining `generator=search` with `prop=extracts`
    forces `exlimit=1`, and the page that gets the extract is selected by
    pageid order, not by search rank — so the top-1 by relevance often doesn't
    get an extract.
    """
    headers = {"User-Agent": USER_AGENT}

    search_data = _api_get(
        {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srlimit": SEARCH_LIMIT,
        },
        headers,
    )
    hits = search_data.get("query", {}).get("search", [])
    if not hits:
        return _empty_result()

    top_title = hits[0]["title"]
    alt_titles = [h["title"] for h in hits[1:SEARCH_LIMIT]]

    extract_data = _api_get(
        {
            "action": "query",
            "format": "json",
            "titles": top_title,
            "prop": "extracts|categories|pageprops",
            "explaintext": 1,
            "exlimit": 1,
            "cllimit": "max",
            "ppprop": "disambiguation",
            "redirects": 1,
        },
        headers,
    )
    pages = extract_data.get("query", {}).get("pages") or {}
    if not pages:
        return _empty_result()

    page = next(iter(pages.values()))
    resolved_title = page.get("title") or top_title
    # Drop alts that collide with the resolved top-1 title (redirect collapse).
    alt_titles = [t for t in alt_titles if t.lower() != resolved_title.lower()]

    extract_full = page.get("extract") or ""
    full_word_count = len(extract_full.split())

    has_stub_category = any(
        "stubs" in (cat.get("title") or "").lower()
        for cat in (page.get("categories") or [])
    )
    is_thin = full_word_count <= THIN_WORD_THRESHOLD or has_stub_category

    is_disambiguation = "disambiguation" in (page.get("pageprops") or {})

    capped_words = extract_full.split()[:EXTRACT_WORD_CAP]
    extract_capped = " ".join(capped_words)

    url = (
        f"https://en.wikipedia.org/wiki/{urllib.parse.quote(resolved_title.replace(' ', '_'))}"
        if resolved_title
        else None
    )

    return {
        "title": resolved_title,
        "url": url,
        "extract": extract_capped,
        "is_thin": is_thin,
        "is_disambiguation": is_disambiguation,
        "alt_titles": alt_titles,
        "extract_word_count": len(capped_words),
    }


def _api_get(params: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    """GET against the MediaWiki action API. On 429, sleep per Retry-After
    (capped at RETRY_AFTER_CAP_S) and retry exactly once. Per eval-spec v2:
    eval timing is corrupted by silent failures, so a single bounded retry
    is required — but no exponential backoff loop (out of scope per plan).
    """
    resp = requests.get(API_URL, params=params, headers=headers, timeout=TIMEOUT_S)
    if resp.status_code == 429:
        time.sleep(_parse_retry_after(resp.headers.get("Retry-After")))
        resp = requests.get(API_URL, params=params, headers=headers, timeout=TIMEOUT_S)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        err = data["error"]
        raise WikiAPIError(f"{err.get('code')}: {err.get('info')}")
    return data


def _parse_retry_after(header_value: str | None) -> float:
    """Parse Retry-After as seconds. HTTP-date format and missing/garbage
    fall back to the cap. Always clamped to [0, RETRY_AFTER_CAP_S].
    """
    if not header_value:
        return RETRY_AFTER_CAP_S
    try:
        seconds = float(header_value)
    except (TypeError, ValueError):
        return RETRY_AFTER_CAP_S
    return max(0.0, min(seconds, float(RETRY_AFTER_CAP_S)))


def _empty_result() -> dict[str, Any]:
    return {
        "title": None,
        "url": None,
        "extract": "",
        "is_thin": True,
        "is_disambiguation": False,
        "alt_titles": [],
        "extract_word_count": 0,
    }
