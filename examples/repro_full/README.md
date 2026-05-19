# Full Twin-2K-500 pass

Runs **every persona** in HuggingFace `LLM-Digital-Twin/Twin-2K-500`
(n = 2,058) through the 20-question paper bank.

## Sizing

| Aspect | Value |
|---|---|
| Calls | 2,058 × 20 = **41,160** |
| Cost (`gpt-4o-mini` on OpenRouter) | ~$2–3 |
| Wall clock | ~25–35 min at `concurrency=20` |
| Output | `responses_long.csv` (41 k rows), `responses_wide.csv` (2,058 × 21) |

LiteLLM's disk cache makes a re-run essentially free, so it's fine to crash
partway and restart — finished calls are served from cache on retry.

## Dry run first

Recommended: do a small sanity pass before the full run.

```bash
uv run --env-file .env python examples/repro_full/run.py --n 50
```

50 × 20 = 1,000 calls, ~$0.07, ~3 min. Confirms the pipeline still works
against the live API before committing to the full grid.

## Full run

```bash
uv run --env-file .env python examples/repro_full/run.py
```

## Sanity checks after it finishes

- `n_ok / n_total` should be ≥ 99% (Instructor + retries handle the long tail).
- The script prints a per-question failure breakdown if any rows fail to parse —
  useful for spotting a single bad question prompt.
- Compare your `responses_wide.csv` against `examples/repro_10/responses_wide.csv`
  for the 10 overlapping pids (seed=7 of repro_10) — they should match
  exactly, since `temperature=0.0` and the LiteLLM cache will have served
  the cached values from any prior repro_10 run.

## Output format

`responses_long.csv` columns:
`respondent_id, question_id, raw_answer, parsed_answer, parse_ok, cost_usd, latency_ms`

`responses_wide.csv`: one row per pid, one column per question_id, cell = parsed answer.

The Twin-2K-500 `pid` is preserved as a string in `respondent_id`, so you can
join back to the source dataset for demographics / weights at analysis time.
