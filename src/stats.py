"""Compare models with a Wilcoxon signed-rank test on the macro F1 of the 7 test signers.

Usage: python src/stats.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d --out exp1
"""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from evaluate import latest_runs
from extraction_stats import save_table


def compare(first, second):
    """Paired test: each signer gives one pair. Seeds are averaged first, as they are not new people."""
    difference = second - first
    result = wilcoxon(second, first, alternative="two-sided")
    return {"mean_difference": round(difference.mean(), 4), "signers_better": int((difference > 0).sum()),
            "signers_worse": int((difference < 0).sum()), "statistic": float(result.statistic),
            "p_value": round(float(result.pvalue), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    runs = pd.read_csv(args.results / "runs.csv")
    scores = {c: latest_runs(runs, c).groupby("test_signer")["test_macro_f1"].mean() for c in args.configs}
    rows = [{"model_a": a, "model_b": b, **compare(scores[a], scores[b])} for a, b in combinations(args.configs, 2)]
    table = pd.DataFrame(rows)
    save_table(table, args.results / "tables" / f"{args.out}_wilcoxon")
    print("Difference = model_b minus model_a. With 7 signers the smallest possible p-value is 0.0156.")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
