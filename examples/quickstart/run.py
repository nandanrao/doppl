"""doppl quickstart — three personas, three questions, one model.

Run it:
    python examples/quickstart/run.py
    python examples/quickstart/run.py --model openrouter/anthropic/claude-3.5-haiku

Auth: this script reads ``.env`` in the repo root and accepts either
``OPENROUTER_API_KEY`` (LiteLLM's expected name) or ``OPEN_ROUTER_API_KEY``.
For other providers, just export the standard env var that LiteLLM expects
(``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, etc.).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

import doppl

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent.parent


def load_dotenv() -> None:
    """Tiny .env reader — only KEY=VALUE lines, no quoting tricks."""
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())
    # LiteLLM looks for OPENROUTER_API_KEY (no underscore); accept either spelling.
    if "OPENROUTER_API_KEY" not in os.environ and "OPEN_ROUTER_API_KEY" in os.environ:
        os.environ["OPENROUTER_API_KEY"] = os.environ["OPEN_ROUTER_API_KEY"]


def personas_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "respondent_id": "R001",
                "age": 67,
                "gender": "F",
                "education": "high school",
                "region": "rural Ohio",
                "news_habits": "Reads a print paper every morning.",
                "tech_use": "Owns a smartphone but only uses it for calls.",
            },
            {
                "respondent_id": "R002",
                "age": 24,
                "gender": "M",
                "education": "BA, Computer Science",
                "region": "Brooklyn, NY",
                "news_habits": "Scrolls Twitter throughout the day.",
                "tech_use": "Owns a smartphone, uses it for everything.",
            },
            {
                "respondent_id": "R003",
                "age": 41,
                "gender": "F",
                "education": "MA, Public Health",
                "region": "suburban Atlanta",
                "news_habits": "Listens to NPR during commute.",
                "tech_use": "Owns a smartphone.",
            },
        ]
    )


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
    parser.add_argument(
        "--model",
        default="openrouter/openai/gpt-4o-mini",
        help="LiteLLM model string (default: openrouter/openai/gpt-4o-mini)",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(HERE / ".doppl_cache"),
        help="Directory for the LiteLLM disk cache + manifest",
    )
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    load_dotenv()

    personas = doppl.text_qa(
        personas_df(),
        id_col="respondent_id",
        cols=["age", "gender", "education", "region", "news_habits", "tech_use"],
    )

    print(f"Loaded {len(personas)} personas, {len(question_bank())} questions.")
    print(f"Sample persona text:\n---\n{personas[0].text}\n---\n")

    sim = doppl.Simulator(
        model=args.model,
        cache_dir=args.cache_dir,
        concurrency=args.concurrency,
        temperature=0.0,
    )
    df = sim.run(personas, question_bank(), show_progress=True)

    print("\nResponses:")
    print(
        df[["respondent_id", "question_id", "parsed_answer", "parse_ok", "cost_usd"]]
        .to_string(index=False)
    )

    n_ok = int(df["parse_ok"].sum())
    print(
        f"\n{n_ok}/{len(df)} parsed OK, "
        f"total cost ${df['cost_usd'].sum():.4f}, "
        f"avg latency {df['latency_ms'].mean():.0f} ms"
    )
    print(f"Manifest: {args.cache_dir}/manifest.json")


if __name__ == "__main__":
    main()
