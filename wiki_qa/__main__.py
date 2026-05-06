"""CLI: `python -m wiki_qa "question"` or `python -m wiki_qa --demo`.

Default behavior: answer to stdout, one-line trace summary to stderr. Use
--trace-file to also append the full trace as a JSONL row (one line per query,
single or demo). The regression prong's baseline runs with --no-tool.
"""

from __future__ import annotations

import argparse
import json
import sys

from .agent import run
from .prompts import PromptNotWrittenError
from .trace import Trace

DEMO_QUERIES = [
    # Stable encyclopedic fact (anti-trigger per product spec — should NOT search):
    "What is the seating capacity of Walt Disney Concert Hall?",
    # Lesser-known person (a bonus-prong-style case):
    "Who is Larry Sanger?",
    # Time-bounded / post-cutoff (should fire the tool):
    "Who is the current Prime Minister of Japan?",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wiki_qa",
        description="Wikipedia-augmented Claude Q&A agent.",
    )
    parser.add_argument("question", nargs="?", help="Question to ask the agent.")
    parser.add_argument(
        "--no-tool",
        action="store_true",
        help="Omit the search_wikipedia tool entirely (regression-prong baseline).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a small set of sample queries instead of taking a single question.",
    )
    parser.add_argument(
        "--trace-file",
        type=str,
        default=None,
        help="Append the full trace as a JSONL row to this file.",
    )
    args = parser.parse_args(argv)

    if args.demo:
        runner = lambda: _run_demo(no_tool=args.no_tool, trace_file=args.trace_file)
    elif args.question:
        runner = lambda: _run_one(args.question, no_tool=args.no_tool, trace_file=args.trace_file)
    else:
        parser.error("Provide a question, or use --demo.")

    try:
        return runner()
    except PromptNotWrittenError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1


def _run_one(question: str, *, no_tool: bool, trace_file: str | None) -> int:
    trace = run(question, with_tool=not no_tool)
    print(trace.answer)
    _emit_trace(trace, trace_file)
    return 0


def _run_demo(*, no_tool: bool, trace_file: str | None) -> int:
    n = len(DEMO_QUERIES)
    for i, q in enumerate(DEMO_QUERIES, 1):
        print(f"\n=== Demo {i}/{n}: {q}")
        trace = run(q, with_tool=not no_tool)
        print(f"\n{trace.answer}\n")
        _emit_trace(trace, trace_file)
    return 0


def _emit_trace(trace: Trace, trace_file: str | None) -> None:
    print(_summary(trace), file=sys.stderr)
    if trace.stop_reason == "max_iter_cap":
        print("[warn] hit max-iter cap — partial answer", file=sys.stderr)
    if trace_file:
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict()) + "\n")


def _summary(trace: Trace) -> str:
    if trace.tool_calls:
        hits = ", ".join(
            (tc.title or "<no-result>")
            + (" (thin)" if tc.is_thin else "")
            + (" (disambig)" if tc.is_disambiguation else "")
            + (f" [error]" if tc.error else "")
            for tc in trace.tool_calls
        )
    else:
        hits = "—"
    return (
        f"[trace] mode={trace.mode} latency={trace.latency_ms}ms "
        f"tool_calls={trace.n_tool_calls} stop_reason={trace.stop_reason} "
        f"hits=[{hits}]"
    )


if __name__ == "__main__":
    raise SystemExit(main())
