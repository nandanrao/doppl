"""Full Twin-2K-500 × 20-Q paper bank — every persona in the dataset.

    uv run --env-file .env python examples/repro_full/run.py
    uv run --env-file .env python examples/repro_full/run.py --n 200    # smaller dry run

Run from the repo root. Writes `responses_long.csv`, `responses_wide.csv`,
and `.doppl_cache/manifest.json` to CWD.

Sizing on `openrouter/openai/gpt-4o-mini` (defaults):
    2,058 personas × 20 questions = 41,160 calls
    ≈ $2–3 total cost
    ≈ 25–35 minutes wall clock at concurrency=20
"""
from __future__ import annotations

import argparse

from datasets import load_dataset

import doppl

QUESTIONS_YAML = "examples/twin_2k_500_pilot/survey_questions.yaml"
DATASET = "LLM-Digital-Twin/Twin-2K-500"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None,
                        help="Limit to first N personas (default: all 2,058)")
    parser.add_argument("--model", default="openrouter/openai/gpt-4o-mini")
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()

    print(f"Loading {DATASET}…")
    ds = load_dataset(DATASET, "full_persona", split="data")
    df = ds.to_pandas()
    if args.n is not None:
        df = df.head(args.n)

    personas = [
        doppl.Persona(id=str(r.pid), text=r.persona_summary)
        for r in df.itertuples()
    ]
    questions = doppl.QuestionBank.from_yaml(QUESTIONS_YAML)

    n_calls = len(personas) * len(questions)
    print(f"Running {len(personas)} personas × {len(questions)} questions "
          f"= {n_calls:,} calls through {args.model} (concurrency={args.concurrency})…")

    sim = doppl.Simulator(
        model=args.model,
        cache_dir=".doppl_cache",
        concurrency=args.concurrency,
        max_retries=5,   # bump from default 3 — long runs see more transient errors
    )
    out = sim.run(personas, questions)

    out.to_csv("responses_long.csv", index=False)
    out.pivot(index="respondent_id", columns="question_id", values="parsed_answer") \
       .to_csv("responses_wide.csv")

    n_ok = int(out["parse_ok"].sum())
    n_failed = len(out) - n_ok
    print(f"\n{n_ok}/{len(out)} parsed OK ({n_failed} failed) "
          f"| total cost ${out['cost_usd'].sum():.4f} "
          f"| avg latency {out['latency_ms'].mean():.0f} ms")
    if n_failed:
        failed_qs = out.loc[~out["parse_ok"], "question_id"].value_counts()
        print("Failures by question:")
        print(failed_qs.to_string())
    print("Wrote: responses_long.csv, responses_wide.csv, .doppl_cache/manifest.json")


if __name__ == "__main__":
    main()
