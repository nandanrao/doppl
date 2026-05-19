# Confidence demo on Twin-2K-500

Smoke-tests the per-question confidence layer (`Confidence` +
`LiteLLMEmbedder`) against real wave 1–3 questions from
`LLM-Digital-Twin/Twin-2K-500`.

This is **not** the validation harness — that's
[`../confidence_validation/`](../confidence_validation/) (blocked on a wave-4 loader
and a hard acceptance gate of Spearman ρ ≥ 0.15). This demo just confirms the
scorer wires up end-to-end against real data and that scores vary across
questions in plausible ways.

## What it does

1. Samples a small number of personas from `full_persona`.
2. Pulls the wave 1–3 question texts off any one persona's `persona_json`
   — the survey is the same for everyone in Twin-2K-500, so a single
   parse gives the shared base.
3. Uses each persona's narrative `persona_summary` as the persona text
   handed to the LLM (same choice as `../twin_2k_500_pilot/`).
4. Asks three new questions (a media-trust MCQ, a risk-tolerance Likert, an
   internet-hours numeric) and reports `confidence_score` plus the top-k
   neighbor question texts pulled from the base. Because the base is
   shared, `confidence_score` is identical across personas for a given
   question.

## Setup

```bash
uv pip install -e ".[dev,examples]"
# .env at the repo root needs OPENROUTER_API_KEY — the demo routes both the
# chat model and the embedding model through OpenRouter so one key covers
# both. Pass --embedding-api-base "" to hit OpenAI directly instead (then
# you also need OPENAI_API_KEY).
```

## Run

```bash
python examples/confidence_twin2k_demo/run.py
# more personas / different seed
python examples/confidence_twin2k_demo/run.py --n 5 --seed 42
# swap embedder
python examples/confidence_twin2k_demo/run.py \
    --embedding-model openai/text-embedding-3-large
# cap the base for cheap smoke runs
python examples/confidence_twin2k_demo/run.py --base-limit 20
```

## Reading the output

For each (persona, question) row you get:

- `parsed_answer` — the LLM's structured answer.
- `confidence_score` — top-k mean cosine similarity between the new
  question's embedding and the persona's history-question embeddings.
- `top_k_neighbors` — compact JSON of the top history items by similarity,
  printed at the bottom against their original question text so you can
  eyeball whether the score is finding sensible matches.

A risk-tolerance Likert should score noticeably higher than a media-trust
question on most personas, because the H&B + economic-preferences blocks in
the history cover risk-flavored material and the survey does not directly
probe media trust.
