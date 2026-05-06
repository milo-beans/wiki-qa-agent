# Regression prong

The regression prong reuses Prong 1's prompt set (`evals/evolving_knowledge/prompts.csv`) and runs it twice — once with the tool exposed and once without — to surface tone, attribution, formatting, and factual-accuracy regressions introduced by the tool.

There is intentionally no `prompts.csv` in this folder. Pass Prong 1's CSV via `--csv-file`:

```
uv run --env-file .env python -m wiki_qa.eval_harness --prong regression --mode with-tool \
    --csv-file evals/evolving_knowledge/prompts.csv

uv run --env-file .env python -m wiki_qa.eval_harness --prong regression --mode no-tool \
    --csv-file evals/evolving_knowledge/prompts.csv
```

Then post-process the paired runs with `--analyze`:

```
uv run --env-file .env python -m wiki_qa.eval_harness --analyze \
    --with-tool-file results/regression/<UTCtimestamp>_with-tool.jsonl \
    --no-tool-file   results/regression/<UTCtimestamp>_no-tool.jsonl
```

Rubric: `evals/judges/regression.md`. See top-level README §Eval for full details.
