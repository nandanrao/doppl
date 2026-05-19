"""Smallest reproducible doppl run — 10 Twin-2K-500 personas × the 20-Q paper bank.

    uv run --env-file .env python examples/repro_10/run.py

Run from the repo root (the script reads the YAML by relative path and writes
CSVs to CWD).
"""
from __future__ import annotations

from datasets import load_dataset

import doppl

QUESTIONS_YAML = "examples/twin_2k_500_pilot/survey_questions.yaml"


def main() -> None:
    print("Sampling 10 personas from Twin-2K-500 (seed=7)…")
    ds = load_dataset("LLM-Digital-Twin/Twin-2K-500", "full_persona", split="data")
    sample = ds.to_pandas().sample(n=10, random_state=7).reset_index(drop=True)
    sample["pid"] = sample["pid"].astype(str)

    # persona_summary is already a fully-formed narrative — no formatter needed.
    personas = [
        doppl.Persona(id=str(r.pid), text=r.persona_summary)
        for r in sample.itertuples()
    ]
    questions = doppl.QuestionBank.from_yaml(QUESTIONS_YAML)

    sim = doppl.Simulator(
        model="openrouter/openai/gpt-4o-mini",
        cache_dir=".doppl_cache",
        concurrency=10,
    )
    print(f"Running {len(personas)} × {len(questions)} = {len(personas) * len(questions)} calls…")
    df = sim.run(personas, questions)

    df.to_csv("responses_long.csv", index=False)
    df.pivot(index="respondent_id", columns="question_id", values="parsed_answer") \
      .to_csv("responses_wide.csv")

    n_ok = int(df["parse_ok"].sum())
    print(f"\n{n_ok}/{len(df)} parsed OK | avg latency {df['latency_ms'].mean():.0f} ms")
    print("Wrote: responses_long.csv, responses_wide.csv, .doppl_cache/manifest.json")


if __name__ == "__main__":
    main()
