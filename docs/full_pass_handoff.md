# Handoff: full Twin-2K-500 pass + analysis

This document is the single read for an agent picking up where the v0.1
work left off and aiming for a full paper-grade pass and analysis.

**Status as of 2026-05-15:** v0.1 library is green, two examples run
end-to-end against real personas, no evaluation code exists.

## What works today

```
PersonaSet ──(Custom | TextQA | JsonDump formatter)──▶ persona text
QuestionBank ──(YAML / from_list)──▶ MCQ | Likert | Numeric | OpenEnded
Simulator(model, cache_dir) ──▶ DataFrame of parsed responses
                              + manifest.json (run reproducibility)
```

- Caching: delegated to LiteLLM disk cache. Identical re-runs ≈ free
  (5 ms / call vs. ~1 s cold on `gpt-4o-mini`).
- Provider-agnostic via LiteLLM. Tested live against OpenRouter.
- 74 unit/integration tests pass; one opt-in live smoke test (`DOPPL_LIVE_LLM=1`).
- Coverage: 95 % overall, all core modules ≥90 %.

What is **not** built yet, and was deliberately deferred from v0.1:

- `evaluate/` — MAD, accuracy, subgroup error, regression replication.
- `weighting/` — raking against target marginals (e.g. Prolific or census).
- `personas/loaders/huggingface.py` — currently the Twin-2K-500 pilot
  example pulls the dataset directly inside its `run.py`.
- Any analysis or plot code.

## Examples — what each one proves

### `examples/quickstart/`
3 inline personas × 3 questions. Smoke test that the API works without
external data dependencies. Use this to verify a new model string,
new provider creds, or a refactor of `Simulator.run`.

### `examples/twin_2k_500_pilot/`
10 random Twin-2K-500 personas × the same 3 questions. Proves the
library works against the real persona schema (`persona_summary`
narrative format, ~13 K chars / ~3–4 K tokens per persona). Use this
when scaling something new — concurrency, a different formatter,
a new question type — before committing to a full pass.

Both examples accept `--model` for any LiteLLM-supported string and
share the LiteLLM disk cache layout (`<example>/.doppl_cache/`).

## Reaching the full paper-grade pass

The original goal (`PLAN.md`) is to reproduce the digital-twin column of
Toubia et al. (JMR submission, Figures 6/7) with newer models. The unit
of comparison is a **1,197 persona × 20 question grid**, raked to Prolific
demographics, scored against external benchmark means (GSS / CPS / Pew).

What's blocking that today, in implementation order:

1. ~~**The 20-outcome question bank.**~~ **Done.** Transcribed verbatim
   from `paper/SSRN_09152025.tex` Appendix B (the academic-paper repo) into
   `examples/twin_2k_500_pilot/survey_questions.yaml`. 19 MCQ + 1 Numeric
   (`web_hours_per_week`). Domains and `benchmark_source` (GSS / CPS / Pew)
   are populated. `coding_rule` blocks are intentionally left absent — the
   right collapse (e.g. "Strongly agree" + "Agree" → 1) is an analysis-time
   decision and belongs with `evaluate/`. `Question.benchmark_source` is a
   first-class optional field on the Pydantic model now.

2. **Benchmark means.** Transcribe GSS / CPS / Pew published values from
   the paper's appendix tables into `benchmarks.csv` with columns
   `question_id, source, mean`. This is also a one-time pull.

3. **Stratified persona sampler.** Currently the pilot uses
   `df.sample(n=10, random_state=seed)` — uniform random. The paper uses
   **1,197 personas raked to Prolific's age × gender × race marginals**.
   The reason: only with matched marginals is the digital-twin column
   directly comparable to the Prolific column of Figures 6/7. Without
   raking, the twin–Prolific gap is confounded with demographic
   differences.
   - Pull Prolific marginals from the paper's §"Comparison with Prolific"
     section (transcribe once into `prolific_marginals.csv`).
   - Implement raking in `doppl/weighting/rake.py`. Either depend on
     `anesrake` or roll a small in-house IPF loop (50 lines).
   - Surface as `doppl.rake(df, target_marginals=...)`.

4. **`evaluate/`** — port what was deleted. Minimum surface for a paper
   pass:
   - `evaluate.mad(predicted_means, benchmark_means)` — Eq. 1 of the JMR
     paper. Both unweighted and post-stratification-weighted.
   - `evaluate.coding.apply_coding_rule(question, parsed_answer)` already
     exists in `src/doppl/questions/coding.py` — wire it through to
     produce the canonical binary / continuous variable per question
     before MAD.
   - Per-domain breakdown (the seven domains: voting, privacy,
     life_satisfaction, ses, social_attitudes, internet, trust).
   - Optional but desirable: subgroup-mean error (by age × education)
     and regression-coefficient replication, since both are weaknesses
     of commercial silicon samples per the paper.

5. **Run the grid.** With the above, the full pass is a thin driver:
   load Twin-2K-500, rake to 1,197, `Simulator.run` against the 20-Q bank,
   apply coding rules, compute MAD per domain, dump to CSV.

   Pilot first at n=20 or n=50 personas to sanity-check parse rates and
   per-domain means before committing to the 1,197-row pass.

## Cost budgeting

Real numbers from the pilot (`gpt-4o-mini` on OpenRouter): **30 calls ≈ $0.014**
total. From there:

| Configuration | Calls | Approx cost (`gpt-4o-mini`) |
|---|---|---|
| Quickstart (3 × 3) | 9 | < $0.01 |
| Twin pilot (10 × 3) | 30 | ~$0.014 |
| Pilot calibration (20 × 20) | 400 | ~$0.20 |
| Full grid (1,197 × 20) | 23,940 | **~$12** |

Same full grid on other models (rough multipliers):
- `gemini-2.5-flash`: ~0.3× → **~$4**
- `claude-3.5-haiku`: ~3× → **~$36**
- `claude-sonnet-4-6`: ~30× → **~$400**

`persona_summary` (13 K chars) gives those numbers. If you use
`persona_text` (128 K chars / ~32 K tokens) for paper-grade fidelity,
multiply input-token cost by ~10×.

**Cost-tracking gotcha**: `litellm.completion_cost` returns 0.0 on live
OpenRouter responses for some models — pricing data isn't always wired
up. Cached re-runs *do* surface cost from stored usage metadata, which
is where the $0.014 number above comes from. If accurate live cost
tracking matters, read `completion.usage.prompt_tokens` /
`completion_tokens` directly in `simulator/providers.py` and multiply
by a per-model price table.

## Reproducibility

Every `Simulator.run` writes `<cache_dir>/manifest.json` containing:
library version, model, prompt-template hash, persona-formatter name,
question-bank hash, total cost, timestamp. Combined with the LiteLLM
disk cache and a seeded HF sample (`df.sample(n=..., random_state=...)`),
runs are bit-for-bit reproducible.

The persona-formatter name is recorded but the *formatter config*
(`demographics_cols`, `prior_responses_col`, custom callable identity)
is not yet. If a future run uses a different `Custom` callable you can't
tell from the manifest. **Worth fixing** if anyone starts running
multiple formatter variants in parallel.

## Auth and dependencies

- Single key in `.env`: `OPENROUTER_API_KEY` (or `OPEN_ROUTER_API_KEY`,
  remapped by the example scripts). LiteLLM picks it up automatically.
- For HuggingFace pulls: anonymous access works but hits a low rate
  limit. For repeated runs set `HF_TOKEN` in `.env`.
- Install: `uv pip install -e ".[dev,examples]"` (the `examples` extra
  adds `datasets`).

## Reading order before starting

1. This file.
2. `LIBRARY_PLAN.md` — architectural decisions, including why
   `evaluate/` was dropped from v0.1.
3. `PLAN.md` — the original Twin-2K-500 reproduction plan.
4. `src/doppl/simulator/core.py` and `src/doppl/manifest.py` — the
   load-bearing imperative shell.
5. `examples/twin_2k_500_pilot/run.py` — the working pattern to extend.

## Concrete next step

Pick one of:

- **Smallest useful next pass**: implement `evaluate.mad` against
  externally-supplied benchmark means on the existing 10-persona pilot
  output (synthetic benchmarks to test the wiring). One day of work.
- **Paper-grade pass**: do all five steps above. ~1 week per
  `LIBRARY_PLAN.md` Phasing §v0.1.
- **Cheaper sensitivity pass**: implement raking and run 1,197 × 3
  questions on `gemini-2.5-flash` (~$0.50) to confirm the pipeline
  scales before committing to the 20-question grid.

The library is built to make any of these a thin driver, not a fork.
