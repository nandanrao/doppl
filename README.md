# doppl

LLM-based digital-twin survey simulation.

`doppl` takes a `pandas.DataFrame` of personas and a `QuestionBank`, asks an
LLM (any provider via [LiteLLM](https://docs.litellm.ai)) how each persona
would answer the questions, and returns a tidy DataFrame of parsed responses.
Response caching is delegated to LiteLLM, so identical re-runs are free.

## Status

Early development (v0.1). The library currently produces responses only —
scoring, MAD, subgroup error, and regression-coefficient replication are
deliberately out of scope for v0.1 and will return in a later version.

## Install (dev)

```bash
uv venv
uv pip install -e ".[dev]"
```

## Quick example

```python
import doppl

# If your dataframe has structured columns, format with text_qa or json_dump.
personas = doppl.text_qa(
    df,
    id_col="respondent_id",
    cols=["age", "gender", "race", "education"],
)
# If you already have a formatted text column, skip the formatter:
# personas = [doppl.Persona(id=row.id, text=row.persona_summary) for row in df.itertuples()]

questions = doppl.QuestionBank.from_yaml("survey_questions.yaml")

sim = doppl.Simulator(
    model="openrouter/anthropic/claude-sonnet-4-6",
    cache_dir=".doppl_cache",
)
responses = sim.run(personas, questions)
# DataFrame columns: respondent_id, question_id, raw_answer, parsed_answer,
#                    parse_ok, cost_usd, latency_ms,
#                    prompt_tokens, completion_tokens
```

A run-reproducibility manifest is written to `{cache_dir}/manifest.json`
(library version, model, prompt-template hash, persona-formatter name,
question-bank hash, total cost, total prompt/completion tokens).

## Experimental: per-question confidence

`doppl.confidence.Confidence` adds a cosine-similarity confidence
score for each target question by comparing its embedding against a
shared base of prior survey questions. Pass one config (or a list of
configs to compare aggregators / k values side-by-side) to the
simulator:

```python
from doppl.confidence import Confidence

confidence = Confidence(
    model="openai/text-embedding-3-small",
    base=[...],          # list[str] of prior question texts
    k=5,
    aggregator="topk_mean",
)
df = Simulator(model=..., confidence=confidence).run(personas, questions)
# df gains `confidence_score`, `top_k_neighbors` columns.
```

The library code is in place; the validation harness that gates this
from becoming top-level public API is blocked on the Twin-2K-500
loader. Until that runs and clears the acceptance threshold, import
from `doppl.confidence` and treat it as experimental — see
[`docs/confidence.md`](docs/confidence.md) for the design, the
acceptance gate, and recorded limitations,
[`examples/confidence_twin2k_demo/`](examples/confidence_twin2k_demo/)
for a runnable smoke demo, and
[`examples/confidence_validation/`](examples/confidence_validation/)
for the harness stub.

## More docs

- [`docs/full_pass_handoff.md`](docs/full_pass_handoff.md) — current status, working examples, cost numbers, and the ordered checklist of what's still missing to run a paper-grade Twin-2K-500 pass.
- [`docs/confidence.md`](docs/confidence.md) — design and v0 usage for the experimental confidence scorer.
- [`examples/quickstart/`](examples/quickstart/) — 3 inline personas × 3 questions; smallest possible end-to-end run.
- [`examples/twin_2k_500_pilot/`](examples/twin_2k_500_pilot/) — 10 random personas pulled live from HuggingFace.
- [`examples/repro_10/`](examples/repro_10/) — smallest reproducible run (10 personas × the 20-Q paper bank), writes CSV.

## License

Apache-2.0.
