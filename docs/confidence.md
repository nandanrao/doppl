# Per-question confidence via question-embedding similarity

**Status:** v0 library code landed and tested. The validation harness
that gates promotion to the top-level public API is stubbed at
`examples/confidence_validation/` but blocked on the Twin-2K-500 loader
(see `docs/full_pass_handoff.md`). Until that harness runs and clears
the acceptance threshold below, `Confidence` is intentionally **not**
re-exported from `doppl.__init__`; import via
`from doppl.confidence import Confidence`.

## Motivation

A digital twin built from a persona's prior survey answers will not be
equally accurate on every new question. The Toubia et al. 2025 paper
documents this qualitatively — twins do well on framing, Linda,
anchoring (redwood), and badly on outcome bias, sunk cost, the African-
countries anchor, and politically polarized items — but provides
**no per-question confidence estimator** and no method for predicting
which held-out items the twin will get right. Their `ml_prediction/`
baseline uses XGBoost on demographic features to *compete with* the
twin, not to predict the twin's confidence.

The intuition being operationalised: a twin should be more reliable on a
new question when the persona-defining content covers semantically
similar territory. The library measures that with text embeddings of
the questions.

This is novel framing — no prior work in the silicon-sampling lineage
(Argyle, Horton, Aher, Park, Toubia) uses input-side embedding
similarity as a confidence or abstention signal for persona simulation.

## What's implemented

- `doppl.confidence.Confidence` — the single public dataclass. Holds the
  embedder model id (or instance), the shared `base` list of question
  texts, `k`, and `aggregator`. Validated on construction.
- `doppl.confidence.scoring` — pure functional math:
  `cosine_similarity_matrix`, `top_k`, `aggregate`, `score_against_history`.
  No IO, all `float64` internally. Exposed for power users.
- `doppl.embeddings.Embedder` — a `runtime_checkable` Protocol mapping
  `list[str] → np.ndarray (n, dim) float32`. Determinism for a given
  `(model_id, input)` pair is required so the Simulator's
  reproducibility guarantees extend to the score.
- `doppl.embeddings.LiteLLMEmbedder` — default implementation backed by
  LiteLLM. Covers OpenAI, OpenRouter (via `api_base`), HuggingFace
  Inference Endpoints, and anything else LiteLLM routes. Reuses the disk
  cache already configured by `Simulator.__init__`.
- `Simulator` integration — one optional kwarg, `confidence`, which
  accepts a single `Confidence` **or** a list. When set, the simulator
  embeds the base once at the start of `run()`, embeds each unique
  target question text once per config, and attaches result columns:
  - Single config: `confidence_score: float`,
    `top_k_neighbors: str` (compact JSON of `[{text, similarity}, …]`).
  - List of configs: `confidence_score__{name}` and
    `top_k_neighbors__{name}` per config, where `name` defaults to
    `f"{aggregator}_k{k}"`. Names must be unique within the list.
  Manifest `extras` records the scorer config(s): single → flat
  `embedder_model_id`/`embedder_dim`/`confidence_k`/`confidence_aggregator`/`confidence_base_size`;
  list → `extras["confidence"]` is an array of `{name, embedder_model_id,
  embedder_dim, k, aggregator, base_size}` records.

## Deferred

- Local `SentenceTransformersEmbedder` backend. The Protocol
  accommodates it; not built.
- Bundled psychometric embedders (`dwulff/mpnet-personality`,
  SurveyBot3000). Reachable in v0 via the LiteLLM HF Inference Endpoint
  path; not bundled, not the default.
- Aggregators beyond `topk_mean` and `max` — weighted variants, etc.
- SQuID-style centering, ABTT / whitening, negative-similarity tricks.
  The protocol does not preclude them.
- Using the score to *gate* simulation (abstain, fall back to a
  different model). v0 only reports; it does not act.
- Q+A on the persona side. v0 embeds question text only because the
  target side has no answer (that's what's being predicted). Q+A is a
  future experiment.

## Usage

```python
from doppl import Simulator
from doppl.confidence import Confidence

confidence = Confidence(
    model="openai/text-embedding-3-small",
    base=[
        "How often do you exercise?",
        "Do you drink coffee daily?",
        "Have you voted in the last election?",
        # … the rest of the shared base
    ],
    k=5,
    aggregator="topk_mean",
)

sim = Simulator(model="openai/gpt-4o-mini", confidence=confidence)
df = sim.run(personas, questions)
# df gains: `confidence_score: float`, `top_k_neighbors: str`
```

If `confidence` is `None`, the result columns and runtime behaviour
are exactly as before — no silent defaulting.

### Comparing multiple configs in one run

Pass a list of `Confidence` to compare aggregators or `k` values
side-by-side without paying for two `sim.run` calls. LiteLLM's disk
cache absorbs the duplicate base-embedding work when the configs
share the same `(model, base)`:

```python
sim = Simulator(
    model="openai/gpt-4o-mini",
    confidence=[
        Confidence(model=embed_model, base=base, k=3, aggregator="topk_mean", name="mean_k3"),
        Confidence(model=embed_model, base=base, k=1, aggregator="max",       name="max_k1"),
    ],
)
df = sim.run(personas, questions)
# Columns: confidence_score__mean_k3, confidence_score__max_k1,
#          top_k_neighbors__mean_k3, top_k_neighbors__max_k1.
```

`name` is optional; the default is `f"{aggregator}_k{k}"`. Duplicate
names raise `ValueError` at `Simulator.__init__` time.

## Base input shape

`Confidence.base` is a single `Sequence[str]` shared across every
persona in the run. The simulator does not look at persona identity
when scoring — confidence is a property of the target question, given
this base.

This matches the Twin-2K-500 setup: every persona answered the same
wave 1–3 survey, so the base is one list, not a per-persona dict. If
your survey actually varies by persona (rare), score outside the
simulator: build a `Confidence` per cohort and call the simulator
separately for each.

`Confidence.model` accepts either a model-id string (wrapped in a
`LiteLLMEmbedder` at run time, with optional `embedder_api_base` /
`embedder_api_key` on the dataclass) or any `Embedder` instance.

## Provider configuration

`LiteLLMEmbedder` takes `model`, `api_base`, `api_key`, `batch_size`,
`timeout`. Three concrete invocations:

- **OpenAI direct:** `LiteLLMEmbedder("openai/text-embedding-3-small")`
  picks up `OPENAI_API_KEY` from env.
- **OpenRouter** (OpenAI-compatible, no native LiteLLM adapter):
  ```python
  LiteLLMEmbedder(
      "openai/<openrouter-model-id>",
      api_base="https://openrouter.ai/api/v1",
      api_key=os.environ["OPENROUTER_API_KEY"],
  )
  ```
  Cache keys include `api_base`, so OpenRouter and direct-OpenAI calls
  cache independently.
- **HuggingFace Inference Endpoints (paid, warm)** for psychometric
  embedders. The recommended path for the `dwulff/mpnet-personality`
  (SurveyBot3000) bi-encoder called out in the validation-harness gate:

  ```python
  from doppl.confidence import Confidence

  confidence = Confidence(
      model="huggingface/dwulff/mpnet-personality",
      base=base,
      k=5,
      aggregator="topk_mean",
      embedder_api_base="https://<your-endpoint>.endpoints.huggingface.cloud",
      embedder_api_key=os.environ["HF_API_KEY"],
  )
  ```

  Equivalent in raw form: `LiteLLMEmbedder("huggingface/dwulff/mpnet-personality",
  api_base=..., api_key=...)`. Either route works; `Confidence` is the
  preferred surface because the simulator owns the lifecycle.

`model_id` is `"{model}@{api_base}"` when `api_base` is set, else just
`"{model}"`. It is recorded in the manifest and used as a cache-key
component. `api_key` is never included in `model_id`.

### Setting up the HF Inference Endpoint

The endpoint route is **not** the free HF Serverless Inference API —
that one's rate-limited and cold-starts unpredictably. You need a
dedicated [Inference Endpoint](https://huggingface.co/docs/inference-endpoints/).
Steps, once per model:

1. Open the model page (e.g.
   <https://huggingface.co/dwulff/mpnet-personality>) and click
   **Deploy → Inference Endpoints (dedicated)**, or go to
   <https://ui.endpoints.huggingface.co/new>.
2. Choose a CPU instance (the smallest, ~$0.06/hour, is plenty for
   sentence-transformers-sized models). GPU only matters above ~100 RPS.
3. Set **Task = Sentence Embeddings** if it isn't auto-detected. This
   is what makes the endpoint expose the `/embeddings`-compatible
   route LiteLLM expects.
4. Optionally enable **Scale-to-zero** (~5-minute warm-up cost on
   first call after idle; fine for batch runs, painful for ad-hoc
   probing).
5. Once status is **Running**, copy the endpoint URL — that's
   `embedder_api_base` above. `HF_API_KEY` is a regular HF user token
   with `read` scope.

Cost expectation for a Twin-2K-500-shaped run (≈200 base questions +
≈20 wave-4 targets): seconds of CPU time, so well under $0.01 if you
shut the endpoint down after. Remember to **delete or pause the
endpoint** when done; idle CPU instances still bill while running.

Cache behaviour is identical to the OpenAI path — LiteLLM's disk
cache keys on `(model, api_base, input)`, so OpenAI vs HF results
live in separate cache lanes and you can compare cells in one run
via the list-of-configs API without losing reproducibility.

No new required dependencies were added; LiteLLM and numpy were already
on the dependency tree.

## What the literature says

Three pieces shape the design and the expectations.

**SQuID (arXiv:2509.24906).** Centered LLM embeddings of PVQ-RR item
text recover the 19×19 population dimension-correlation matrix at
r ≈ 0.74. Item-level, population-only — never validated against
individual response patterns. Likely inflated by pretraining
contamination (PVQ-RR is heavily published).

**SurveyBot3000 / `dwulff/mpnet-personality`
(Hommel & Arslan, AMPPS 2025).** A bi-encoder fine-tuned on
(item-A, item-B, empirical-r) triplets with NLI-contradiction labels
used to recover negative correlations. Predicts inter-item Pearson r at
~0.6 and inter-scale r at ~0.7 on Big 5 / HEXACO. Strictly stronger
than naive cosine on generic embeddings for the psychometric-similarity
task. Still population-level. Publicly available as a sentence-
transformers model on HuggingFace.

**"Rethinking psychometrics through LLMs" (Sci. Reports 2025).** Mostly
a population-level claim. The 70%-accuracy individual-level headline is
on GAD-7/PHQ-9 — strongly overlapping anxiety/depression constructs —
so it's weak evidence for the leap being made here.

**The unvalidated leap.** All cited methods predict *population-level*
item-correlation matrices. This library uses a similarity score as a
proxy for *whether a specific twin* will answer *this specific new
question* correctly. That requires the standard IRT/CTT assumption that
population factor structure reflects within-person covariance, which
holds approximately in stable trait domains and breaks down for
heterogeneous or situational constructs. **No paper has demonstrated
this individual-level claim.** That is the gap the v0 validation
harness exists to close — or to falsify before the feature is promoted.

## Validation harness — the v0 acceptance gate

`examples/confidence_validation/` is stubbed and blocked on the
Twin-2K-500 loader. When unblocked, the harness will:

1. Load Twin-2K-500 with a sample-size knob (default 100 personas,
   full-pass at 2058 for the paper-grade run).
2. Split per persona: wave 1–3 non-holdout → persona history; wave 4
   retest items → targets with ground truth.
3. Run `Simulator` with the chosen chat model and `Confidence`.
4. Report:
   - Spearman ρ between `confidence_score` and binary correctness,
     overall and per-task.
   - AUC for using `confidence_score` to predict correctness.
   - Calibration plot: scores binned into deciles, accuracy per bin.
   - Comparison across (embedder × aggregator) cells:
     `openai/text-embedding-3-small` × {topk_mean, max} and
     `huggingface/dwulff/mpnet-personality` × {topk_mean, max} (via HF
     Endpoint).

**Acceptance threshold for promoting `Confidence` and `Embedder`
into the public API: Spearman ρ ≥ 0.15 averaged across the 17 H&B
tasks, with at least one (embedder, aggregator) cell meeting it.** The
bar is intentionally modest — "carries enough signal to be worth
surfacing," not "perfect predictor." If nothing beats noise, the
feature is shelved and the negative result documented; nothing
misleading ships.

## Tests

The suite is intentionally focused on quality over volume:

- `tests/confidence/test_scoring.py` (25 tests) — pure-core unit tests
  using handcrafted vectors. Covers cosine edge cases (orthogonal,
  antiparallel, zero-vector, scale-invariance, dim-mismatch errors),
  `top_k` stable tie-breaking, aggregator math, and the end-to-end
  `score_against_history` contract.
- `tests/embeddings/test_litellm_embedder.py` (11 tests) — IO shell
  tested with `mocker.patch("litellm.embedding", …)`. No network.
  Covers shape/dtype, lazy `dim`, empty-input short-circuit, batching,
  cross-batch order preservation, dim-mismatch errors, `model_id`
  composition rules (including never leaking `api_key`), and error
  propagation.
- `tests/test_simulator_confidence.py` (13 tests) — Simulator +
  `Confidence` integration with a deterministic `_StubEmbedder`.
  Covers column conditioning (present when `confidence` set, absent
  otherwise), identical scores across personas (base is shared), each
  unique target embedded once regardless of persona count, text-keyed
  `top_k_neighbors` JSON, manifest extras, `Confidence` validation
  errors (`k`, `aggregator`, non-str base entries), and the list-of-
  configs path: named result columns
  (`confidence_score__{name}`/`top_k_neighbors__{name}`), auto-named
  defaults (`f"{aggregator}_k{k}"`), duplicate-name rejection, and the
  array-shaped `extras["confidence"]` manifest record.

No live embedding test in the default CI run. A manual smoke test
gated on `DOPPL_LIVE_EMBEDDINGS=1` lives in
`examples/confidence_validation/run.py`; it calls the real OpenAI
embedding endpoint and checks dim, finite values, and basic cosine
sanity.

## File layout

```
src/doppl/
  embeddings/
    __init__.py          # re-exports Embedder, LiteLLMEmbedder
    base.py              # Embedder Protocol
    litellm.py           # LiteLLMEmbedder
  confidence/
    __init__.py          # re-exports Confidence + pure-core helpers
    config.py            # Confidence dataclass (public)
    scoring.py           # pure core: cosine, top_k, aggregate, …
    scorer.py            # _BaseScorer (internal, used by Simulator)
  simulator/
    core.py              # Simulator integration: embed base once,
                         # score each unique target once, attach cols
tests/
  embeddings/test_litellm_embedder.py
  confidence/test_scoring.py
  test_simulator_confidence.py
examples/
  confidence_validation/
    README.md            # describes the blocker and the loader contract
    run.py               # stub + DOPPL_LIVE_EMBEDDINGS smoke test
```

An end-to-end smoke demo (not the validation harness) lives at
`examples/confidence_twin2k_demo/`. It samples a few Twin-2K-500
personas, extracts the wave 1–3 question texts from one persona's
`persona_json` (the survey is shared, so one parse suffices), and asks
three fresh questions through `Simulator(confidence=Confidence(...))`.
Routes embeddings through OpenRouter by default so a single
`OPENROUTER_API_KEY` covers both chat and embedding calls.

`src/doppl/__init__.py` does **not** re-export `Confidence` or
`Embedder` — that re-export is the acceptance gate's reward, not a
default. Until then the public-API surface area is unchanged.

## Limitations recorded

- **Population vs. individual.** The unvalidated leap above. The
  harness is the test. If ρ is flat across all embedders and
  aggregators on Twin-2K, the right answer is "this doesn't work on
  this dataset" and the feature is shelved.
- **Surface similarity ≠ informativeness.** Two questions can be
  lexically close without sharing the latent trait that drives the
  answer; two can be lexically distant and tap the same trait. The
  score is a proxy, not a truth.
- **High vs. low score asymmetry.** A low score should be more
  trustworthy than a high one — low coverage genuinely indicates the
  twin is guessing; high coverage might indicate signal *or* a
  familiar-topic illusion. The harness will report AUC in both tails
  separately, not only globally.
- **Contamination on benchmark items.** Embeddings of well-known
  scales encode published factor structure as much as item semantics.
  Twin-2K is mostly not PVQ-RR-like — a grab-bag of personality,
  cognitive, economic, and H&B items — which makes contamination less
  of a worry than it was for SQuID, but worth checking per-task.
- **Aggregation choice.** `topk_mean` vs `max` is a real open
  question. The harness reports both; if one dominates across tasks,
  it should be promoted to default for v0.1.
