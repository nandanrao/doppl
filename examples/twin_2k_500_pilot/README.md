# Twin-2K-500 pilot

End-to-end smoke test of doppl against real persona data: pulls
`LLM-Digital-Twin/Twin-2K-500` from HuggingFace, samples 10 random respondents
(seeded), and runs the same 3-question battery the [quickstart](../quickstart/)
uses.

This is intentionally small — it confirms the loader + formatter + simulator
work against the real dataset schema. The eventual paper-reproduction example
(1,197 personas × 20 outcomes) would build on this loader.

## Setup

```bash
uv pip install -e ".[dev,examples]"   # adds `datasets`
```

Auth is the same as the quickstart: drop `OPENROUTER_API_KEY` (or
`OPEN_ROUTER_API_KEY`) into `.env` at the repo root.

## Run

```bash
python examples/twin_2k_500_pilot/run.py
# more personas
python examples/twin_2k_500_pilot/run.py --n 25 --seed 42
# different model
python examples/twin_2k_500_pilot/run.py --model openrouter/anthropic/claude-3.5-haiku
```

First call pulls the dataset (~2,000 rows, cached by HuggingFace). The seeded
sample is deterministic. LiteLLM disk cache makes re-runs essentially free
(~5 ms / call vs. ~1 s cold).

## What this exercises

- Real persona data with the full Toubia narrative format (Big 5, need-for-cognition, heuristics-and-biases, demographics)
- `Custom` formatter passing `persona_summary` through unchanged
- One MCQ + Numeric + Likert question (all three structured-output paths via Instructor)
- LiteLLM caching across runs

## Notes on persona size

The Twin-2K-500 `full_persona` config exposes three columns per respondent:

| Column | Approx size | Format |
|---|---|---|
| `persona_text` | ~128 K chars / ~32 K tokens | Full wave 1–3 Q&A transcript |
| `persona_summary` | ~13 K chars / ~3–4 K tokens | Narrative description |
| `persona_json` | structured | Block/question JSON |

This pilot uses `persona_summary`. For Toubia's paper-grade replication you
would use `persona_text` — at the cost of ~10× the tokens per call.
