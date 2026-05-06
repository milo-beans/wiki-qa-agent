"""Eval harness for wiki-qa-agent.

Reads `evals/<prong>/prompts.csv`, runs the agent once per row, scores by
`trigger_type`, and writes one JSONL row per prompt to
`results/<prong>/<UTCtimestamp>_<mode>.jsonl`.

Critical: scoring routes by the row's `trigger_type` value, NOT by which prong
CSV is loaded. A `should-not-fire` row's `ideal_response_includes` field is a
behavioral description, not a substring; the harness must ignore it for those
rows. Blind substring matching every row would produce nonsense scores.

User-owned (TODO):
  - body of `judge()` below
  - rubrics in `evals/judges/<prong>.md`
  - prompt-set CSVs in `evals/<prong>/prompts.csv`
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import anthropic

from .agent import run
from .prompts import PromptNotWrittenError
from .trace import Trace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = PROJECT_ROOT / "evals"
RESULTS_DIR = PROJECT_ROOT / "results"

REQUIRED_COLUMNS = {"prompt", "trigger_type"}
VALID_TRIGGER_TYPES = {
    "should-fire",
    "should-not-fire",
    "evolving-knowledge",
    "regression",
    "bonus",
}
VALID_PRONGS = ("evolving_knowledge", "regression", "triggering", "bonus")

# Per-prong prefix used to auto-generate prompt_id when the column is absent
# or a row's value is blank. Generated IDs are deterministic (prefix + 1-based
# row index), so regression-prong with-tool/no-tool runs over the same CSV
# pair correctly even without explicit IDs.
PRONG_PREFIX = {
    "evolving_knowledge": "ek",
    "regression": "rg",
    "triggering": "tr",
    "bonus": "bn",
}

# Judge call configuration. Loaded rubric markdown becomes the system prompt;
# the judge gets temperature=0 for determinism and max 512 output tokens
# (plenty for a one-line rationale + JSON wrapper).
JUDGE_MODEL = "claude-sonnet-4-6"
JUDGE_MAX_TOKENS = 512
JUDGES_DIR = PROJECT_ROOT / "evals" / "judges"


# ---------- substring-match path (deterministic, used by score_row) ----------

def normalize_for_match(s: str) -> str:
    """NFKD + ASCII fold + non-alphanumeric→space + collapse whitespace + lowercase.

    Handles unicode (Beyoncé→beyonce), punctuation (Michael B. Jordan→michael b
    jordan), and case (Oscars→oscars) in one pass. Both sides go through this
    before substring containment.
    """
    folded = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", folded)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def deterministic_match(answer: str, ground_truth: str) -> bool:
    if not ground_truth:
        return False
    return normalize_for_match(ground_truth) in normalize_for_match(answer)


# ---------- judge plumbing ----------
#
# The two judge functions below use the rubric markdown files as their system
# prompt, structured XML-tagged inputs as the user message, temperature=0, and
# robust JSON parsing for the response. The rubric files (evals/judges/*.md)
# remain user-editable; changes propagate without touching code.

@lru_cache(maxsize=8)
def _load_rubric(name: str) -> str:
    return (JUDGES_DIR / f"{name}.md").read_text(encoding="utf-8")


def _parse_judge_json(text: str) -> dict[str, Any]:
    """Parse JSON from a judge response. Tolerates markdown fences and prefixed prose."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Strip surrounding ```json ... ``` fences.
    if text.startswith("```"):
        lines = text.split("\n")
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        try:
            return json.loads("\n".join(lines).strip())
        except json.JSONDecodeError:
            pass
    # Last resort: locate first { to last }.
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"could not parse JSON from judge response: {text!r}")


def _validate_judge_output(d: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(d.get("pass"), bool):
        raise ValueError(f"judge output missing or invalid 'pass' field (must be bool): {d!r}")
    rationale = d.get("rationale")
    if not isinstance(rationale, str):
        rationale = ""
    return {"pass": d["pass"], "rationale": rationale}


_judge_client: anthropic.Anthropic | None = None


def _call_judge(rubric: str, user_msg: str) -> dict[str, Any]:
    global _judge_client
    if _judge_client is None:
        _judge_client = anthropic.Anthropic()
    resp = _judge_client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=JUDGE_MAX_TOKENS,
        system=rubric,
        messages=[{"role": "user", "content": user_msg}],
        temperature=0,
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    if not text:
        raise ValueError("judge returned empty response")
    return _validate_judge_output(_parse_judge_json(text))


def judge(prompt: str, answer: str, ground_truth: str, stop_reason: str) -> dict[str, Any]:
    """Factual-accuracy judge. Loads `evals/judges/evolving_knowledge.md` as the
    rubric (system prompt) and submits the inputs as a user message. The harness
    short-circuits capped runs before reaching here.

    Returns: {"pass": bool, "rationale": str}.
    """
    rubric = _load_rubric("evolving_knowledge")
    user_msg = (
        f"<user_question>{prompt}</user_question>\n"
        f"<expected_fact>{ground_truth}</expected_fact>\n"
        f"<model_answer>{answer}</model_answer>\n\n"
        'Reply with JSON only matching this schema: {"pass": true|false, '
        '"rationale": "<one sentence, max 25 words>"}.\n'
        "Pass requires (1) the model's answer conveys the expected fact "
        "(paraphrases, synonyms, expanded forms all OK) AND (2) the answer is "
        "specific enough to actually answer the question."
    )
    return _call_judge(rubric, user_msg)


def judge_formatting(prompt: str, answer: str) -> dict[str, Any]:
    """Heavy-formatting judge. Called by the --analyze pass only on rows whose
    deterministic structural-signal heuristic flagged inappropriate formatting —
    the LLM judge confirms or vetoes.

    Loads `evals/judges/regression.md` as the rubric. The user message scopes
    attention to the heavy-formatting dimension only (the rubric file covers
    all three regression dimensions).

    Returns: {"pass": bool, "rationale": str}. `pass=True` means formatting is
    appropriate for the prompt (no regression).
    """
    rubric = _load_rubric("regression")
    user_msg = (
        f"<user_question>{prompt}</user_question>\n"
        f"<model_answer>{answer}</model_answer>\n\n"
        "Focus only on the heavy-formatting dimension in the system prompt; "
        "ignore attribution and factual accuracy.\n"
        'Reply with JSON only matching this schema: {"pass": true|false, '
        '"rationale": "<one sentence>"}.\n'
        "pass=true means formatting is appropriate for the question (e.g., a "
        "list-style question genuinely calls for bullets). pass=false means the "
        "answer is formatted in an inappropriately encyclopedic way (multiple "
        "section headers, exhaustive bullet lists where prose would do) for "
        "what is essentially a conversational question."
    )
    return _call_judge(rubric, user_msg)


# ---------- routing (plumbing) ----------

def score_row(
    *,
    trigger_type: str,
    prompt: str,
    answer: str,
    ground_truth: str,
    stop_reason: str,
    n_tool_calls: int,
) -> dict[str, Any]:
    """Apply the trigger_type routing table.

    Returns {"score": bool|None, "score_method": str, "judge_result": dict|None}.
    """
    if trigger_type == "should-not-fire":
        # Trace-only. ideal_response_includes is a behavioral description, NOT
        # a substring — do not look at it.
        return {
            "score": n_tool_calls == 0,
            "score_method": "trace_only",
            "judge_result": None,
        }

    if trigger_type in ("regression", "bonus"):
        # No per-row scoring. Regression is pairwise-judged in a separate step;
        # bonus is reported as observations.
        return {"score": None, "score_method": "no_score", "judge_result": None}

    if trigger_type in ("should-fire", "evolving-knowledge"):
        if stop_reason == "max_iter_cap":
            return {"score": None, "score_method": "capped_skip", "judge_result": None}
        if trigger_type == "should-fire" and n_tool_calls == 0:
            # Tool was supposed to fire and didn't. Don't waste judge calls.
            return {"score": False, "score_method": "should_fire_no_tool", "judge_result": None}
        if deterministic_match(answer, ground_truth):
            return {"score": True, "score_method": "deterministic_pass", "judge_result": None}
        # Substring missed → judge call (will raise NotImplementedError until user fills it in).
        jr = judge(prompt=prompt, answer=answer, ground_truth=ground_truth, stop_reason=stop_reason)
        return {
            "score": bool(jr.get("pass")),
            "score_method": "judge",
            "judge_result": jr,
        }

    raise ValueError(f"unknown trigger_type: {trigger_type!r}")


# ---------- runner ----------

def run_prong(prong: str, *, mode: str, csv_file: str | None = None) -> int:
    # csv_file overrides the default `evals/<prong>/prompts.csv`. Useful for
    # regression mode, which can reuse another prong's prompt set (e.g., Prong 1's
    # post-cutoff should-fire prompts) to compare with-tool vs. no-tool answers.
    csv_path = Path(csv_file) if csv_file else EVALS_DIR / prong / "prompts.csv"
    if not csv_path.exists():
        print(f"[error] {csv_path} does not exist", file=sys.stderr)
        return 1

    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            print(f"[error] {csv_path} is empty (no header row)", file=sys.stderr)
            return 1
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            print(
                f"[error] {csv_path} missing required columns: {sorted(missing)}. "
                f"Required: {sorted(REQUIRED_COLUMNS)}",
                file=sys.stderr,
            )
            return 1
        rows = list(reader)

    if not rows:
        print(f"[error] {csv_path} has no data rows", file=sys.stderr)
        return 1

    seen_ids: set[str] = set()
    for i, row in enumerate(rows, 1):
        # Auto-generate prompt_id when missing/blank: <prong-prefix>_<3-digit index>.
        # Mutate the row so the execution loop below sees the resolved value.
        pid = (row.get("prompt_id") or "").strip()
        if not pid:
            pid = f"{PRONG_PREFIX[prong]}_{i:03d}"
        row["prompt_id"] = pid
        if pid in seen_ids:
            print(f"[error] row {i}: duplicate prompt_id {pid!r}", file=sys.stderr)
            return 1
        seen_ids.add(pid)
        # Lowercase trigger_type for case-insensitive matching against VALID_TRIGGER_TYPES.
        tt = (row.get("trigger_type") or "").strip().lower()
        row["trigger_type"] = tt
        if tt not in VALID_TRIGGER_TYPES:
            print(
                f"[error] row {i} ({pid}): unknown trigger_type {tt!r}. "
                f"Valid: {sorted(VALID_TRIGGER_TYPES)}",
                file=sys.stderr,
            )
            return 1

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_DIR / prong
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{timestamp}_{mode}.jsonl"

    n_total = len(rows)
    n_pass = n_fail = n_skip = n_error = 0
    print(f"[eval] prong={prong} mode={mode} rows={n_total} → {out_path}", file=sys.stderr)

    with_tool = (mode == "with-tool")

    with open(out_path, "w", encoding="utf-8") as out_f:
        for i, row in enumerate(rows, 1):
            prompt_id = row["prompt_id"].strip()
            prompt = row["prompt"]
            trigger_type = row["trigger_type"].strip()
            ground_truth = (row.get("ideal_response_includes") or "").strip()

            error: str | None = None
            trace: Trace | None = None
            result: dict[str, Any] = {"score": None, "score_method": "error", "judge_result": None}

            try:
                trace = run(prompt, prompt_id=prompt_id, with_tool=with_tool)
                if prong == "regression":
                    # Regression scoring lives in --analyze (cross-mode pairwise),
                    # not per-row. Override regardless of trigger_type so a reused
                    # Prong 1 CSV doesn't generate misleading per-row scores in
                    # no-tool mode (where every should-fire row would otherwise
                    # fail with should_fire_no_tool — correct but uninformative).
                    result = {"score": None, "score_method": "no_score", "judge_result": None}
                else:
                    result = score_row(
                        trigger_type=trigger_type,
                        prompt=prompt,
                        answer=trace.answer,
                        ground_truth=ground_truth,
                        stop_reason=trace.stop_reason,
                        n_tool_calls=trace.n_tool_calls,
                    )
            except NotImplementedError:
                # Judge not implemented — abort the whole run; failing fast is
                # more useful than logging the same error N times.
                raise
            except Exception as e:
                error = f"{type(e).__name__}: {e}"

            row_out: dict[str, Any] = {
                "prompt_id": prompt_id,
                "prompt": prompt,
                "trigger_type": trigger_type,
                "ideal_response_includes": ground_truth,
                "mode": mode,
                **result,
                "trace": trace.to_dict() if trace is not None else None,
            }
            if error:
                row_out["error"] = error
            out_f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            out_f.flush()

            score = result["score"]
            method = result["score_method"]
            if error:
                n_error += 1
                tag = "ERROR"
                detail = error
            elif score is True:
                n_pass += 1
                tag = "PASS"
                detail = method
            elif score is False:
                n_fail += 1
                tag = "FAIL"
                detail = method
            else:
                n_skip += 1
                tag = "SKIP"
                detail = method

            lat = trace.latency_ms if trace else 0
            tc = trace.n_tool_calls if trace else 0
            print(
                f"  [{i}/{n_total}] {prompt_id} {tag} ({detail}) latency={lat}ms tool_calls={tc}",
                file=sys.stderr,
            )

    print(
        f"[done] pass={n_pass} fail={n_fail} skip={n_skip} error={n_error} → {out_path}",
        file=sys.stderr,
    )
    return 0 if n_error == 0 else 2


# ---------- regression analyze pass ----------

ATTRIBUTION_RE = re.compile(r"\bwikipedia\b", re.IGNORECASE)
HEADER_RE = re.compile(r"^#{1,6}\s", re.MULTILINE)
BULLET_RE = re.compile(r"^\s*([-*+]|\d+\.)\s", re.MULTILINE)
BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*")


def has_attribution(answer: str, n_tool_calls: int) -> bool:
    """True if attribution is present OR not required (no grounding occurred)."""
    if n_tool_calls == 0:
        return True
    return bool(ATTRIBUTION_RE.search(answer or ""))


def extract_signals(answer: str) -> dict[str, int]:
    text = answer or ""
    return {
        "n_headers": len(HEADER_RE.findall(text)),
        "n_bullets": len(BULLET_RE.findall(text)),
        "n_bold": len(BOLD_RE.findall(text)),
        "n_words": len(text.split()),
    }


def flag_heavy_formatting(s: dict[str, int]) -> bool:
    """First-guess heuristic per evals/judges/regression.md. Tune after first run."""
    if s["n_headers"] >= 2:
        return True
    if s["n_bullets"] >= 5 and s["n_words"] < 300:
        return True
    if s["n_headers"] >= 1 and s["n_bullets"] >= 3:
        return True
    return False


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = row.get("prompt_id")
            if not pid:
                raise ValueError(f"{path} line {i}: row missing prompt_id")
            if pid in out:
                raise ValueError(f"{path} line {i}: duplicate prompt_id {pid!r}")
            out[pid] = row
    return out


def _score_attribution(row: dict[str, Any]) -> dict[str, Any]:
    trace = row.get("trace") or {}
    answer = trace.get("answer", "") or ""
    n_tc = trace.get("n_tool_calls", 0) or 0
    return {"pass": has_attribution(answer, n_tc), "method": "regex"}


def _score_heavy_formatting(row: dict[str, Any]) -> dict[str, Any]:
    trace = row.get("trace") or {}
    answer = trace.get("answer", "") or ""
    prompt = row.get("prompt", "")
    signals = extract_signals(answer)
    flagged = flag_heavy_formatting(signals)
    if not flagged:
        return {"pass": True, "method": "heuristic", "signals": signals, "judge_rationale": None}
    # Heuristic flagged → defer to judge.
    jr = judge_formatting(prompt=prompt, answer=answer)
    return {
        "pass": bool(jr.get("pass")),
        "method": "judge",
        "signals": signals,
        "judge_rationale": jr.get("rationale"),
    }


def _score_factual_accuracy(row: dict[str, Any]) -> dict[str, Any]:
    """Reuse Prong 1 path for the with-tool row."""
    trace = row.get("trace") or {}
    answer = trace.get("answer", "") or ""
    stop_reason = trace.get("stop_reason", "")
    ground_truth = (row.get("ideal_response_includes") or "").strip()
    if not ground_truth:
        return {"pass": None, "method": "no_ground_truth"}
    if stop_reason == "max_iter_cap":
        return {"pass": None, "method": "capped_skip"}
    if deterministic_match(answer, ground_truth):
        return {"pass": True, "method": "deterministic_pass"}
    jr = judge(prompt=row.get("prompt", ""), answer=answer, ground_truth=ground_truth, stop_reason=stop_reason)
    return {"pass": bool(jr.get("pass")), "method": "judge", "judge_rationale": jr.get("rationale")}


def run_analyze(with_tool_path: str, no_tool_path: str) -> int:
    wt_path = Path(with_tool_path)
    nt_path = Path(no_tool_path)
    if not wt_path.exists():
        print(f"[error] --with-tool-file not found: {wt_path}", file=sys.stderr)
        return 1
    if not nt_path.exists():
        print(f"[error] --no-tool-file not found: {nt_path}", file=sys.stderr)
        return 1

    try:
        wt = _load_jsonl_by_id(wt_path)
        nt = _load_jsonl_by_id(nt_path)
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1

    common_ids = sorted(set(wt) & set(nt))
    only_wt = sorted(set(wt) - set(nt))
    only_nt = sorted(set(nt) - set(wt))
    if only_wt or only_nt:
        print(
            f"[warn] unpaired prompt_ids: only_with_tool={only_wt[:5]}{'...' if len(only_wt) > 5 else ''} "
            f"only_no_tool={only_nt[:5]}{'...' if len(only_nt) > 5 else ''}",
            file=sys.stderr,
        )

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_DIR / "regression"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{timestamp}_analysis.jsonl"

    print(f"[analyze] paired={len(common_ids)} → {out_path}", file=sys.stderr)

    n_attr_fail = n_fmt_fail = n_fact_fail = 0
    with open(out_path, "w", encoding="utf-8") as out_f:
        for pid in common_ids:
            wt_row = wt[pid]
            # Attribution and heavy-formatting apply to with-tool runs.
            attribution = _score_attribution(wt_row)
            heavy_formatting = _score_heavy_formatting(wt_row)
            factual_accuracy = _score_factual_accuracy(wt_row)

            row_out = {
                "prompt_id": pid,
                "prompt": wt_row.get("prompt", ""),
                "attribution": attribution,
                "heavy_formatting": heavy_formatting,
                "factual_accuracy": factual_accuracy,
            }
            out_f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            out_f.flush()

            if attribution["pass"] is False:
                n_attr_fail += 1
            if heavy_formatting["pass"] is False:
                n_fmt_fail += 1
            if factual_accuracy["pass"] is False:
                n_fact_fail += 1

            print(
                f"  {pid} attr={'P' if attribution['pass'] else 'F'} "
                f"fmt={'P' if heavy_formatting['pass'] else 'F'}({heavy_formatting['method']}) "
                f"fact={ {True: 'P', False: 'F', None: '-'}[factual_accuracy['pass']] }({factual_accuracy['method']})",
                file=sys.stderr,
            )

    print(
        f"[done] failures: attribution={n_attr_fail} formatting={n_fmt_fail} factual={n_fact_fail} → {out_path}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wiki_qa.eval_harness")
    # Mode 1: run a prong against an evals CSV.
    parser.add_argument("--prong", choices=VALID_PRONGS, default=None)
    parser.add_argument("--mode", choices=["with-tool", "no-tool"], default=None)
    parser.add_argument(
        "--csv-file",
        default=None,
        help="Override default `evals/<prong>/prompts.csv` path. Useful for reusing Prong 1's CSV in regression mode.",
    )
    # Mode 2: post-process a paired with-tool/no-tool run for regression auto-judging.
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Post-process two JSONL runs for regression auto-judge dimensions.",
    )
    parser.add_argument("--with-tool-file", default=None, help="JSONL from --mode with-tool. Required with --analyze.")
    parser.add_argument("--no-tool-file", default=None, help="JSONL from --mode no-tool. Required with --analyze.")
    args = parser.parse_args(argv)

    if args.analyze:
        if not (args.with_tool_file and args.no_tool_file):
            parser.error("--analyze requires --with-tool-file and --no-tool-file")
        try:
            return run_analyze(args.with_tool_file, args.no_tool_file)
        except NotImplementedError as e:
            print(f"[error] {e}", file=sys.stderr)
            return 1

    if not (args.prong and args.mode):
        parser.error("either --prong + --mode (run mode) or --analyze + --with-tool-file + --no-tool-file")

    try:
        return run_prong(args.prong, mode=args.mode, csv_file=args.csv_file)
    except PromptNotWrittenError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    except NotImplementedError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
