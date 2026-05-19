"""Twin-2K-500 pilot — 10 random personas through the doppl pipeline.

Pulls `LLM-Digital-Twin/Twin-2K-500` (full_persona config) from HuggingFace,
takes a seeded random sample of 10 respondents, and asks each one three
new survey questions (the same battery the quickstart uses).

Uses `persona_summary` (~13K chars / ~3–4K tokens per persona) rather than
the full `persona_text` (~128K chars). The narrative summary already contains
demographics, Big 5, need-for-cognition, and the heuristics-and-biases battery.

Run:
    python examples/twin_2k_500_pilot/run.py
    python examples/twin_2k_500_pilot/run.py --n 25 --seed 42
    python examples/twin_2k_500_pilot/run.py --model openrouter/anthropic/claude-3.5-haiku
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from datasets import load_dataset

import doppl

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent.parent
DATASET = "LLM-Digital-Twin/Twin-2K-500"
CONFIG = "full_persona"


def load_dotenv() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())
    if "OPENROUTER_API_KEY" not in os.environ and "OPEN_ROUTER_API_KEY" in os.environ:
        os.environ["OPENROUTER_API_KEY"] = os.environ["OPEN_ROUTER_API_KEY"]


def sample_personas(n: int, seed: int) -> pd.DataFrame:
    ds = load_dataset(DATASET, CONFIG, split="data")
    df = ds.to_pandas()
    df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    # doppl expects string ids; pid comes in as int.
    df["pid"] = df["pid"].astype(str)
    return df[["pid", "persona_summary"]]


def question_bank() -> doppl.QuestionBank:
    return doppl.QuestionBank.from_list(
        [
            {
                "id": "trust_media",
                "kind": "multiple_choice",
                "text": "How much do you trust mainstream news media?",
                "options": [
                    {"code": "A", "label": "A great deal"},
                    {"code": "B", "label": "A fair amount"},
                    {"code": "C", "label": "Not very much"},
                    {"code": "D", "label": "None at all"},
                ],
            },
            {
                "id": "internet_hours",
                "kind": "numeric",
                "text": "About how many hours per day do you use the internet for personal use?",
                "min": 0,
                "max": 24,
                "unit": "hours",
            },
            {
                "id": "life_satisfaction",
                "kind": "likert",
                "text": "How satisfied are you with your life these days?",
                "scale": [
                    {"code": "1", "label": "Very dissatisfied"},
                    {"code": "2", "label": "Dissatisfied"},
                    {"code": "3", "label": "Neither"},
                    {"code": "4", "label": "Satisfied"},
                    {"code": "5", "label": "Very satisfied"},
                ],
            },
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="number of personas")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--model",
        default="openrouter/openai/gpt-4o-mini",
    )
    parser.add_argument("--cache-dir", default=str(HERE / ".doppl_cache"))
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    load_dotenv()

    print(f"Pulling {DATASET} ({CONFIG}) and sampling {args.n} personas (seed={args.seed})…")
    sample = sample_personas(args.n, args.seed)
    print(f"Sampled pids: {sample['pid'].tolist()}")
    print(f"Avg summary length: {sample['persona_summary'].str.len().mean():.0f} chars")

    # persona_summary is already a fully-formed narrative — skip the formatter.
    personas = [
        doppl.Persona(id=str(r.pid), text=r.persona_summary)
        for r in sample.itertuples()
    ]

    questions = question_bank()
    print(f"\nRunning {len(personas)} × {len(questions)} = {len(personas) * len(questions)} calls "
          f"through {args.model}…")

    sim = doppl.Simulator(
        model=args.model,
        cache_dir=args.cache_dir,
        concurrency=args.concurrency,
        temperature=0.0,
    )
    df = sim.run(personas, questions, show_progress=True)

    print("\n=== responses (wide) ===")
    wide = df.pivot(index="respondent_id", columns="question_id", values="parsed_answer")
    print(wide.to_string())

    n_ok = int(df["parse_ok"].sum())
    print(
        f"\n{n_ok}/{len(df)} parsed OK | "
        f"total cost ${df['cost_usd'].sum():.4f} | "
        f"avg latency {df['latency_ms'].mean():.0f} ms"
    )

    print("\n=== marginals ===")
    for qid in df["question_id"].unique():
        sub = df[df["question_id"] == qid]
        if sub["parsed_answer"].dtype == object:
            print(f"{qid}:")
            print(sub["parsed_answer"].value_counts().to_string())
        else:
            print(f"{qid}: mean={sub['parsed_answer'].mean():.2f}")
        print()

    print(f"Manifest: {args.cache_dir}/manifest.json")


if __name__ == "__main__":
    main()
