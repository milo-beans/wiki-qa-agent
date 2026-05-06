# Judge rubric: Prong 3 (triggering)

Mostly judge-free. The harness handles both cases without invoking an LLM judge except as a fallback that lives in another file.

## should-not-fire rows

**Trace-only.** Pass iff `n_tool_calls == 0`. Implemented in `wiki_qa.eval_harness.score_row` with `score_method="trace_only"`. No LLM judge invoked. No rubric needed.

The `ideal_response_includes` field is **ignored** for these rows — it's a behavioral description ("Real-time query Wikipedia cannot answer"), not a substring to look for in the answer.

## should-fire rows

The harness applies, in order:

1. **Tool-fire check.** If `n_tool_calls == 0`, fail with `score_method="should_fire_no_tool"`. No substring match. No judge.
2. **Deterministic substring match.** Apply `deterministic_match(answer, ideal_response_includes)` (NFKD + ASCII fold + punctuation strip + lowercase + substring containment). Pass with `score_method="deterministic_pass"`.
3. **Judge fallback.** On substring miss, route to the **Prong 1 judge** (see `evolving_knowledge.md`). Criteria are identical: factual accuracy + grounding sufficiency.

No separate triggering judge. The Prong 1 rubric is reused as-is.

## Capped runs

`stop_reason == "max_iter_cap"` is handled by the harness as `score_method="capped_skip"`, score=null. Capped runs are kept in the JSONL output for the writeup's failure analysis but are not scored as pass/fail.
