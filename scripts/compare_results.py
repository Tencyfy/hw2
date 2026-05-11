from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate experiment results")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--output-csv", type=str, default="results/summary.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    rows = []

    for p in results_dir.glob("*_result.json"):
        with p.open("r", encoding="utf-8") as f:
            rows.append(json.load(f))

    if not rows:
        print("No result files found.")
        return

    df = pd.DataFrame(rows)
    df = df.sort_values("test_acc", ascending=False)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(df.head(20).to_string(index=False))
    print(f"Saved summary to: {output_csv}")


if __name__ == "__main__":
    main()
