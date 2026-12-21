"""Exp 3 ablation table and the family check. Trains nothing; reads results/runs.csv.

Every ablation is compared with the proposed model (conv1d Transformer) trained with the same seed (0).
The seed-to-seed spread of the proposed model is reported as a yardstick for "too small to matter".

Usage: python src/ablation.py --base exp1_transformer_conv1d --ablations exp3a_no_normalise ... --out exp3
       python src/ablation.py --base exp1_transformer_conv1d --family family_r6_no_sue_mum family_r7_no_sue --out family
"""
import argparse
from pathlib import Path

import pandas as pd

from evaluate import latest_runs, per_signer_table
from extraction_stats import save_table
from stats import compare


def ablation_table(runs, base, ablations, seed=0):
    """Macro F1 per test signer for the base model and each ablation, with the change in the mean."""
    chosen = {name: latest_runs(runs, name).query("seed == @seed") for name in [base, *ablations]}
    table = per_signer_table(chosen, "test_macro_f1")
    scores = {name: part.groupby("test_signer")["test_macro_f1"].mean() for name, part in chosen.items()}
    extra = [{"config": name, "change_in_mean": round(scores[name].mean() - scores[base].mean(), 3),
              **({} if name == base else compare(scores[base], scores[name]))} for name in chosen]
    return table.merge(pd.DataFrame(extra).drop(columns=["mean_difference"], errors="ignore"), on="config")


def seed_spread(runs, base):
    """How much the mean macro F1 of the base model moves between seeds alone."""
    means = latest_runs(runs, base).groupby("seed")["test_macro_f1"].mean()
    return means.round(3), round(means.max() - means.min(), 3)


def family_table(runs, base, family):
    """Rounds 6 and 7 with and without the other family member in training, per seed."""
    rows = []
    for name in family:
        part = runs[runs["config"] == name].drop_duplicates(["seed", "round"], keep="last")
        for (round_number, seed), run in part.groupby(["round", "seed"]):
            normal = latest_runs(runs, base).query("round == @round_number and seed == @seed").iloc[0]
            rows.append({"round": round_number, "test_signer": run["test_signer"].iloc[0], "seed": seed,
                         "removed": name, "with_family": normal["test_macro_f1"],
                         "without_family": run["test_macro_f1"].iloc[0], "n_train_with": normal["n_train"],
                         "n_train_without": run["n_train"].iloc[0]})
    table = pd.DataFrame(rows)
    table["change"] = table["without_family"] - table["with_family"]
    mean = table.groupby(["round", "test_signer", "removed"], as_index=False)[
        ["with_family", "without_family", "change"]].mean()
    mean["seed"] = "mean"
    return pd.concat([table, mean]).round(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="exp1_transformer_conv1d")
    parser.add_argument("--ablations", nargs="*", default=[])
    parser.add_argument("--family", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    runs = pd.read_csv(args.results / "runs.csv")
    if args.ablations:
        table = ablation_table(runs, args.base, args.ablations)
        save_table(table, args.results / "tables" / f"{args.out}_ablation")
        means, spread = seed_spread(runs, args.base)
        print(table.to_string(index=False))
        print(f"\n{args.base} mean macro F1 per seed: {means.to_dict()}; spread between seeds {spread}")
    if args.family:
        table = family_table(runs, args.base, args.family)
        save_table(table, args.results / "tables" / f"{args.out}_check")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
