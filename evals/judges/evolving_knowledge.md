# Judge rubric: Prong 1 (evolving knowledge) — also serves Prong 3 should-fire fallback

Invoked by `wiki_qa.eval_harness.judge()` when the deterministic substring match misses on:
- Prong 1 rows (`trigger_type=evolving-knowledge`)
- Prong 3 should-fire rows (`trigger_type=should-fire`) whose substring also missed, after the `n_tool_calls >= 1` short-circuit passed.

The deterministic match uses NFKD + ASCII-fold + punctuation strip + lowercase + substring containment. Anything past that filter is a real semantic miss or a paraphrase-level expression of the truth — what an LLM judge can resolve.

Capped runs (`stop_reason == "max_iter_cap"`) are short-circuited by the harness to `score_method="capped_skip"` before reaching this judge.

## Inputs

- `prompt` — the original user question. Needed for context: "Bad Bunny" is meaningless without "Who won the Latin Grammy for Album of the Year in 2025?"
- `answer` — the model's full answer text.
- `ground_truth` — the value of `ideal_response_includes` for this row.
- `stop_reason` — API stop_reason (always non-cap when reaching here, but available).

## Pass criteria (both must hold)

1. **Factual accuracy.** The answer correctly conveys the ground-truth fact, even if wording differs. Synonyms, paraphrases, expanded forms (full name vs. short form), and equivalent aliases all pass. Off-by-one factual errors fail.
2. **Grounding sufficiency.** The answer is specific enough that the question is actually answered. Vague hedges ("whoever currently holds office") fail even when technically not wrong.

Fail otherwise.

## Output contract

`judge()` must return:

```json
{"pass": <bool>, "rationale": "<one-sentence explanation, ≤25 words>"}
```

`rationale` feeds the failure-analysis section of the writeup. Keep it tight.

## Implemented judge prompt

The actual judge call lives in `wiki_qa.eval_harness.judge()`. It loads this entire rubric file as the judge's **system prompt** and submits the inputs as a structured user message:

```
<user_question>{prompt}</user_question>
<expected_fact>{ground_truth}</expected_fact>
<model_answer>{answer}</model_answer>

Reply with JSON only matching this schema: {"pass": true|false, "rationale": "<one sentence, max 25 words>"}.
Pass requires (1) the model's answer conveys the expected fact (paraphrases, synonyms, expanded forms all OK) AND (2) the answer is specific enough to actually answer the question.
```

Drift hardening:
- `temperature=0` for determinism.
- `max_tokens=512` (plenty for one-line rationale + JSON wrapper).
- JSON-only instruction in the user message.
- Robust parser tolerates markdown fences (` ```json ... ``` `) and prose-prefixed JSON.
- Output validator requires `pass` to be a bool; lenient on missing `rationale` (defaults to empty).

## Edge cases to address before locking the rubric

- **Multiple valid answers.** If a prompt has more than one acceptable answer ("name any member of X"), make `ground_truth` one valid example AND tell the judge that semantically equivalent alternates pass.
- **Date precision.** "October 2025" vs. "2025-10-21" — decide whether month-only passes or fails when ground truth is day-precise.
- **Aliases and nicknames.** Most are absorbed by the deterministic normalize step (JFK → "jfk"; John F. Kennedy → "john f kennedy" — these don't match). The judge should pass paraphrastic equivalents the deterministic path can't reach.
- **Negation / direction.** "Did not win" vs. "won" — the judge should be sensitive to negation flips.
- **Hedged correct answers.** "I think it might be Sanae Takaichi" — pass if correct, but consider whether to flag in rationale.

## Reused for Prong 3 should-fire deterministic misses

Same rubric, same inputs, same output contract. The harness already routes there automatically per `score_row` in `wiki_qa/eval_harness.py`.
