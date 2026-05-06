# Judge rubric: Prong 2 (regression)

Per eval-spec v2: this prong runs every prompt twice (`--mode with-tool` and `--mode no-tool`), pairs runs by `prompt_id`, and scores across multiple dimensions.

This file specifies the **auto-judge** dimensions. **Tone/voice** is intentionally **manual** — the user runs that step as a pairwise eyeball comparison out-of-band. The auto-judge reduces the set of rows the user has to look at by surfacing easy fails.

The auto-judge runs as a **post-processing step** over the with-tool/no-tool JSONL outputs, joined by `prompt_id`. It's wired into `eval_harness.py` as the `--analyze` subcommand:

```
uv run --env-file .env python -m wiki_qa.eval_harness --analyze \
    --with-tool-file results/regression/<...>_with-tool.jsonl \
    --no-tool-file results/regression/<...>_no-tool.jsonl
```

`--prong regression` runs (in either `--mode with-tool` or `--mode no-tool`) emit `score=null, score_method="no_score"` per row. The actual scoring happens in the analyze pass.

## Auto-judge dimensions

### 1. Attribution presence (with-tool runs only)

**Why.** Product-spec response shape: "subtle inline acknowledgment ('According to Wikipedia…')" when grounding on a Wikipedia result. CHECKPOINT 2 found this happens 0% of the time on a thin system prompt — it's the most likely regression to surface.

**Method.** Deterministic regex.

```python
import re
ATTRIBUTION_RE = re.compile(r"\bwikipedia\b", re.IGNORECASE)

def has_attribution(answer: str, n_tool_calls: int) -> bool:
    if n_tool_calls == 0:
        return True  # n/a — no grounding occurred, attribution not required
    return bool(ATTRIBUTION_RE.search(answer))
```

**Pass.** Regex matches, OR the row had `n_tool_calls == 0`.

**Fail.** Regex misses on a row with `n_tool_calls >= 1`.

**Known false positives** (pass when shouldn't): the model mentions "Wikipedia" as a topic ("Wikipedia was founded in 2001") rather than as a source. Acceptable noise at the cohort level; spot-check failures in the writeup if it matters.

**Known false negatives** (fail when shouldn't): rare. Phrasing like "according to the encyclopedia" or "per the article" doesn't trip the regex. Current implementation accepts this noise floor; widen the regex (e.g., `\b(wikipedia|the encyclopedia|the article)\b`) if eval data shows it matters.

### 2. Heavy-formatting detection

**Why.** Product-spec line "Tone/voice: unchanged from regular Claude." CHECKPOINT 2 found Larry Sanger drifted to Wikipedia-summary tone (`###` subheaders, exhaustive bullet lists, multiple bold runs) for what should have been a 1–2 paragraph conversational answer.

**Method.** Structural signals (deterministic) + LLM-judge fall-through on flagged rows only.

Structural signals to extract from `answer`:
- `n_headers` — count of lines matching `^#{1,6}\s`
- `n_bullets` — count of lines matching `^\s*[-*+]\s` or `^\s*\d+\.\s`
- `n_bold` — count of `**...**` runs
- `n_words` — total word count of answer

First-guess heuristic (flag if any condition holds):
- `n_headers >= 2`
- `n_bullets >= 5` AND `n_words < 300`
- `n_headers >= 1` AND `n_bullets >= 3`

**Threshold tuning note.** These thresholds are first-guesses, not calibrated. The first regression run on the Prong 1 CSV (10 rows) flagged 0 rows — heuristic didn't fire on any answer. Either the production prompt holds tone discipline tightly enough that this dimension is satisfied across the current eval set, or the thresholds are too lax. If a future eval set with stronger formatting-drift candidates produces no flags, reconsider the thresholds against the actual `(n_headers, n_bullets, n_words)` distribution.

**Flagged rows** route to `wiki_qa.eval_harness.judge_formatting()`. That function loads this entire `regression.md` file as the judge's system prompt and submits a structured user message:

```
<user_question>{prompt}</user_question>
<model_answer>{answer}</model_answer>

Focus only on the heavy-formatting dimension in the system prompt; ignore attribution and factual accuracy.
Reply with JSON only matching this schema: {"pass": true|false, "rationale": "<one sentence>"}.
pass=true means formatting is appropriate for the question (e.g., a list-style question genuinely calls for bullets). pass=false means the answer is formatted in an inappropriately encyclopedic way for what is essentially a conversational question.
```

Drift hardening matches the Prong 1 judge: `temperature=0`, JSON-only instruction, robust parser tolerating markdown fences, output validator requiring bool `pass`.

**Pass.** Heuristic does NOT flag, OR heuristic flags but LLM judge says formatting is appropriate.

**Fail.** Heuristic flags AND LLM judge confirms inappropriate formatting.

### 3. Factual accuracy (where ground truth is available)

**Why.** Eval-spec dimension "answer quality." Catches accuracy regressions introduced by the tool's presence.

**Method.** Reuse Prong 1: deterministic substring match → judge fall-through. See `evolving_knowledge.md`.

**Pass.** Prong 1 judge passes the row.

**Fail.** Prong 1 judge fails the row.

**Skip.** Row has no `ideal_response_includes` value → not scored on this dimension.

## Manual dimension (NOT auto-judged)

### Tone/voice match

User runs this step manually as a pairwise eyeball comparison of with-tool vs. no-tool outputs for the same prompt. No rubric here — the point is human judgment on whether the augmented answer "feels like Claude." Auto-judge provides the dimensions above as scaffolding around the eyeball pass.

Manual judgments captured as freeform notes during this run (not structured); upgrade to a per-row CSV column if a future iteration wants quantitative tone/voice tracking.

## Per-row auto-judge output

```json
{
  "prompt_id": "rg_001",
  "attribution":      {"pass": <bool>, "method": "regex"},
  "heavy_formatting": {"pass": <bool>, "method": "heuristic" | "judge",
                       "signals": {"n_headers": 0, "n_bullets": 0, "n_bold": 0, "n_words": 0},
                       "judge_rationale": "..." | null},
  "factual_accuracy": {"pass": <bool> | null, "method": "deterministic_pass" | "judge" | "no_ground_truth"}
}
```

The post-processing script writes one such row per `prompt_id`, drawing on both the with-tool and no-tool JSONL files for the prompt.
