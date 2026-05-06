# wiki-qa-agent

Wikipedia-augmented Claude Q&A agent. Built for the Anthropic Prompt Engineering take-home.

The model is Claude Sonnet (`claude-sonnet-4-6`) with one tool: `search_wikipedia(query)`. The tool wrapper hits the MediaWiki action API directly — no hosted RAG, no `web_search`. Every run logs latency and tool-call count.

## Setup

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```
cp .env.example .env
# edit .env to set ANTHROPIC_API_KEY
uv sync
```

## Run

```
uv run --env-file .env python -m wiki_qa "your question here"
uv run --env-file .env python -m wiki_qa --demo               # 3 sample queries
uv run --env-file .env python -m wiki_qa --no-tool "..."      # baseline (no tool exposure)
uv run --env-file .env python -m wiki_qa --trace-file run.jsonl "..."   # append full trace
```

Default output: answer to stdout, one-line trace summary to stderr (`[trace] mode=... latency=...ms tool_calls=N ...`). On `--trace-file <path>`, the full trace is appended as a JSONL row (one row per query in either single or demo mode).

The agent refuses to start while `prompts/system.md` or `prompts/tool_description.md` still contains the `[TODO:` placeholder marker — fill those in before running.

## Eval

```
uv run --env-file .env python -m wiki_qa.eval_harness --prong evolving_knowledge --mode with-tool
uv run --env-file .env python -m wiki_qa.eval_harness --prong triggering         --mode with-tool

# Regression: reuse Prong 1's CSV via --csv-file. With --prong regression, per-row
# scoring is forced to "no_score" — regression scoring lives in --analyze.
uv run --env-file .env python -m wiki_qa.eval_harness --prong regression --mode with-tool \
    --csv-file evals/evolving_knowledge/prompts.csv
uv run --env-file .env python -m wiki_qa.eval_harness --prong regression --mode no-tool \
    --csv-file evals/evolving_knowledge/prompts.csv
```

Output: `results/<prong>/<UTCtimestamp>_<mode>.jsonl`, one JSONL row per prompt with `prompt_id`, `prompt`, `trigger_type`, `ideal_response_includes`, `mode`, `score`, `score_method`, `judge_result?`, `trace`. Pass/fail counts print to stderr at the end of the run.

### Regression analyze pass

After running both `--mode with-tool` and `--mode no-tool` for the regression prong, post-process them into per-row attribution / heavy-formatting / factual-accuracy scores:

```
uv run --env-file .env python -m wiki_qa.eval_harness --analyze \
    --with-tool-file results/regression/<UTCtimestamp>_with-tool.jsonl \
    --no-tool-file   results/regression/<UTCtimestamp>_no-tool.jsonl
```

Output: `results/regression/<UTCtimestamp>_analysis.jsonl` with `attribution`, `heavy_formatting`, `factual_accuracy` per `prompt_id`. Tone/voice is intentionally NOT auto-judged — that's a manual eyeball pass over the paired with-tool/no-tool runs.

### Prompt-set CSV schema

Each `evals/<prong>/prompts.csv` requires three columns: `prompt_id`, `prompt`, `trigger_type`. A fourth column `ideal_response_includes` is load-bearing for some `trigger_type` values and ignored for others (see below).

`trigger_type` (per-row, **routes scoring** — not the directory the CSV lives in):

| value | behavior |
|---|---|
| `should-fire` | substring match on `ideal_response_includes`; on miss → judge. Plus must have `n_tool_calls ≥ 1` or auto-fail. |
| `should-not-fire` | trace-only: pass iff `n_tool_calls == 0`. `ideal_response_includes` is **ignored** (it's a behavioral description, not a substring to look for). |
| `evolving-knowledge` | substring match on `ideal_response_includes`; on miss → judge. |
| `regression` | run only, no per-row scoring. Pairwise judge runs as a separate step over the joined results. |
| `bonus` | run only, no per-row scoring. Reported as observations. |

Substring match normalization (applied to both sides before containment): NFKD → ASCII fold → strip non-alphanumeric → collapse whitespace → lowercase. Handles unicode (Beyoncé → beyonce), punctuation (Michael B. Jordan → michael b jordan), and case (Oscars → oscars) in one pass.

### Score methods (in JSONL output)

- `trace_only` — should-not-fire rows.
- `should_fire_no_tool` — should-fire row, tool didn't fire (auto-fail).
- `deterministic_pass` — substring matched on normalized form.
- `judge` — substring missed; judge invoked. `judge_result` populated.
- `capped_skip` — `stop_reason == "max_iter_cap"`. Row kept and tagged; `score = null`. The analysis decides what to do with capped runs — they are data, not failures.
- `no_score` — regression / bonus.
- `error` — agent run threw an exception (network, API, etc.). Row written with `error` field; harness exits with code 2 if any errors occurred.

### Judge stub

The judge function lives at `wiki_qa/eval_harness.py::judge()`. The harness calls it only when `deterministic_match` misses on `should-fire` or `evolving-knowledge` rows (capped runs are short-circuited). Signature:

```python
def judge(prompt: str, answer: str, ground_truth: str, stop_reason: str) -> dict:
    # must return at minimum {"pass": bool, "rationale": str}
    ...
```

Implement the body using the rubric in `evals/judges/<prong>.md`. Until then, any deterministic miss aborts the run.

## Layout

```
wiki_qa/
├── __main__.py        # CLI: python -m wiki_qa "..."
├── agent.py           # agent loop, tool dispatch, trace assembly
├── eval_harness.py    # eval runner; deterministic match + routing; judge() is the user-owned hook
├── prompts.py         # loads prompts/system.md + tool_description.md (refuses on [TODO: marker)
├── tool_def.py        # Anthropic tool schema for search_wikipedia
├── trace.py           # Trace + ToolCallTrace dataclasses
└── wiki.py            # search_wikipedia + is_thin + disambig + 429 retry

prompts/               # ─── you write these ───
├── system.md          # system prompt
└── tool_description.md  # description shown to the model in the tool schema

evals/                 # ─── you write the CSVs and judge rubrics ───
├── <prong>/prompts.csv
└── judges/<prong>.md

results/               # eval runner writes JSONL here (gitignored)
```

Operational notes:

- The agent refuses to start while either `prompts/*.md` file still contains the `[TODO:` placeholder marker.
- `tool_choice` is hard-coded to `"auto"`. Do not change it — the product spec is explicit that not-searching must remain a real option.
- `--no-tool` mode omits the tool definition from the API call entirely (no `tools` param, no `tool_choice` param). This is the regression-prong baseline.
- The Wikipedia wrapper retries once on HTTP 429, sleeping per `Retry-After` (capped at 5s).
- Max agent iterations: 6. On cap, the trace records `stop_reason="max_iter_cap"` and the answer field is the last assistant text from the iteration that hit the cap (may be partial or empty). Capped runs are kept by the eval harness with `score=null, score_method="capped_skip"`.
