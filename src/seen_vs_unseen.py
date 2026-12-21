"""Exp 2 table: seen signers (Kaggle split) against unseen signers (LOSO, Exp 1). Trains nothing.

Usage: python src/seen_vs_unseen.py --models bilstm transformer_conv1d --out exp2
"""
import argparse
from pathlib import Path

import pandas as pd

from evaluate import latest_runs
from extraction_stats import save_table


def seen_scores(runs, name):
    """Kaggle test scores of one model, one value per seed."""
    seen = runs[runs["config"] == name].drop_duplicates("seed", keep="last")
    if seen.empty or seen["config_hash"].nunique() != 1:
        raise ValueError(f"No runs, or runs with different settings, for {name}")
    return seen


def seen_accuracy_per_signer(seen, results):
    """Accuracy on the Kaggle test clips of each signer, all seeds together (few clips per signer)."""
    tables = [pd.read_csv(results / "predictions" / f"{run_id}.csv") for run_id in seen["run_id"]]
    test = pd.concat(tables).query("part == 'test'")
    return (test["predicted"] == test["sign_number"]).groupby(test["signer"]).mean().round(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="e.g. bilstm transformer_conv1d")
    parser.add_argument("--out", required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    runs = pd.read_csv(args.results / "runs.csv")
    rows, per_signer = [], {}
    for model in args.models:
        seen = seen_scores(runs, f"exp2_seen_{model}")
        loso = latest_runs(runs, f"exp1_{model}")
        unseen = loso.groupby("test_signer")[["test_macro_f1", "test_accuracy"]].mean()  # seeds averaged per signer
        rows.append({"model": model, "seeds": len(seen),
                     "seen_macro_f1": seen["test_macro_f1"].mean(), "seen_macro_f1_sd_seeds": seen["test_macro_f1"].std(),
                     "seen_accuracy": seen["test_accuracy"].mean(),
                     "unseen_macro_f1": unseen["test_macro_f1"].mean(), "unseen_macro_f1_sd_signers": unseen["test_macro_f1"].std(),
                     "unseen_accuracy": unseen["test_accuracy"].mean(),
                     "drop_macro_f1": seen["test_macro_f1"].mean() - unseen["test_macro_f1"].mean()})
        per_signer[f"{model}_seen_accuracy"] = seen_accuracy_per_signer(seen, args.results)
        per_signer[f"{model}_unseen_accuracy"] = unseen["test_accuracy"].round(3)
    table = pd.DataFrame(rows).round(3)
    signers = pd.DataFrame(per_signer).rename_axis("signer").reset_index()
    save_table(table, args.results / "tables" / f"{args.out}_seen_vs_unseen")
    save_table(signers, args.results / "tables" / f"{args.out}_accuracy_per_signer")
    print(table.to_string(index=False), "\n")
    print(signers.to_string(index=False))


if __name__ == "__main__":
    main()
