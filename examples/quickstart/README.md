# Quickstart

Smallest possible end-to-end run: 3 inline personas × 3 questions, one model
call per pair, results printed to the terminal.

## Setup

1. Create the dev env and install:
   ```bash
   uv venv
   uv pip install -e ".[dev]"
   ```
2. Add an API key. Either drop a `.env` at the repo root with
   ```
   OPENROUTER_API_KEY=sk-or-...
   ```
   (also accepts `OPEN_ROUTER_API_KEY`), or export the standard env var your
   chosen provider expects (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, …).

## Run

```bash
python examples/quickstart/run.py
# different model
python examples/quickstart/run.py --model openrouter/anthropic/claude-3.5-haiku
# local Ollama, no key needed
python examples/quickstart/run.py --model ollama/llama3
```

First run hits the provider; identical re-runs come from LiteLLM's disk cache
(latencies drop ~50–100×). Cache lives under `.doppl_cache/` next to the
script, alongside the run manifest.

## What it exercises

- `doppl.text_qa(df, id_col, cols)` formatter function over an inline DataFrame
- `QuestionBank.from_list` with one of each question type (MCQ, Numeric, Likert)
- `Simulator.run` with concurrency, structured parsing via Instructor, LiteLLM cache
- Run manifest at `.doppl_cache/manifest.json`
