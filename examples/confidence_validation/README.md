# confidence_validation

Validation harness for `doppl.confidence.Confidence`. This is the
acceptance gate described in `docs/confidence.md`: the per-question
confidence score must clear a non-trivial Spearman ρ on Twin-2K-500
wave-4 retest items before we promote `Confidence` / `Embedder`
into the public `doppl` import surface.

## Status: blocked on Twin-2K-500 loader

This harness cannot run until the Twin-2K-500 loader lands at
`src/doppl/personas/loaders/twin_2k_500.py`. See
`docs/full_pass_handoff.md`. The loader must expose, at minimum:

- `load_personas(...) -> list[Persona]`
- `load_question_bank(...) -> QuestionBank`
- `load_base_questions(...) -> list[str]` — shared wave 1–3 question
  texts (non-holdout). Twin-2K-500's survey is identical across
  respondents, so the base is a single list.
- `load_wave4_retest_targets(...) -> tuple[QuestionBank, pd.DataFrame]`
  — the retest items and the ground-truth response frame keyed by
  `(respondent_id, question_id)`.

`run.py` is a thin script that, once the loader exists, will:

1. Load Twin-2K-500 with a `--sample` knob (default 100 personas;
   full-pass at 2058 for the paper-grade run).
2. Build persona objects from wave 1–3 demographic + survey columns.
3. Build a `Confidence` config from the shared wave 1–3 non-holdout
   question list.
4. Run `Simulator` with the chosen chat model and `confidence=...`
   over the wave-4 retest targets.
5. Report:
   - Spearman ρ between `confidence_score` and binary correctness,
     overall and per H&B task.
   - AUC for using `confidence_score` to predict correctness.
   - Calibration decile plot.
   - Comparison across (embedder × aggregator) cells:
     - `openai/text-embedding-3-small` × `topk_mean`
     - `openai/text-embedding-3-small` × `max`
     - `huggingface/dwulff/mpnet-personality` × `topk_mean` (HF
       Inference Endpoint)
     - `huggingface/dwulff/mpnet-personality` × `max`

## Acceptance threshold

Spearman ρ ≥ 0.15 averaged across the 17 H&B tasks, with at least one
(embedder, aggregator) cell meeting it. See `docs/confidence.md` for the
rationale and the limitations recorded against this approach.

## Library status

The library code is shipped and tested:

- `src/doppl/embeddings/` — `Embedder` protocol, `LiteLLMEmbedder`.
- `src/doppl/confidence/` — pure scoring core, `Confidence` config,
  internal `_BaseScorer`.
- `Simulator` accepts `confidence=Confidence(...)` and emits two extra
  result columns (`confidence_score`, `top_k_neighbors`) plus five
  manifest extras.

Both `Embedder` and `Confidence` are intentionally NOT re-exported
from `doppl.__init__`. Import via the full path until this harness
clears.

## Running (once unblocked)

```bash
uv run python examples/confidence_validation/run.py --sample 100
```

A manual smoke test against an OpenAI embedding endpoint, no Twin-2K
data required, lives at the bottom of `run.py` behind
`DOPPL_LIVE_EMBEDDINGS=1`. It just confirms the embedding path is wired
end-to-end against a real provider; it tells you nothing about
predictive validity.
