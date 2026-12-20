"""Look at the mistakes: missing hands, hard signers and hard signs. Trains nothing.

Usage: python src/error_analysis.py --configs exp1_bilstm exp1_transformer_conv1d --out exp1
"""
import argparse
from pathlib import Path

import pandas as pd

from evaluate import latest_runs, load_test_predictions
from extraction_stats import save_table

LEFT_HANDED = ["Amy", "Ernest"]  # found in Phase 1, see results/SUMMARY.md


def load_clips(runs, results):
    """Every test prediction with the measurements of its clip."""
    clips = pd.read_csv(results / "tables" / "extraction_per_clip.csv")
    table = load_test_predictions(runs, results)[["path", "signer", "sign_number", "predicted"]]
    table = table.merge(clips[["path", "malay", "seconds", "moving_hand_missing", "both_missing"]], on="path")
    return table.assign(correct=table["sign_number"] == table["predicted"])


def missing_hands_and_errors(table):
    """Missing-hand rate of correct and wrong predictions, over everybody and inside each signer.

    The comparison inside one signer matters: a hard signer may simply have more missing hands.
    """
    columns = ["moving_hand_missing", "both_missing"]
    rows = []
    for name, group in [("all", table), *table.groupby("signer")]:
        means = group.groupby("correct")[columns].mean()
        rows.append({"signer": name, "accuracy": group["correct"].mean(),
                     **{f"{c}_{'correct' if ok else 'wrong'}": means[c].get(ok) for c in columns for ok in (True, False)}})
    return pd.DataFrame(rows).round(3)


def describe_signers(table):
    """One row per signer: accuracy, hand, missing hands, clip length and the signs most often wrong."""
    rows = []
    for signer, group in table.groupby("signer"):
        wrong = group[~group["correct"]].groupby("malay").size().sort_values(ascending=False)
        favourite = group["predicted"].value_counts(normalize=True)
        rows.append({"signer": signer, "hand": "left" if signer in LEFT_HANDED else "right",
                     "accuracy": group["correct"].mean(), "moving_hand_missing": group["moving_hand_missing"].mean(),
                     "mean_seconds": group["seconds"].mean(), "most_wrong_signs": ", ".join(wrong.index[:5]),
                     "top_prediction": favourite.index[0], "top_prediction_share": favourite.iloc[0]})
    return pd.DataFrame(rows).sort_values("accuracy").round(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    all_runs = pd.read_csv(args.results / "runs.csv")
    for name in args.configs:
        table = load_clips(latest_runs(all_runs, name), args.results)
        missing, signers = missing_hands_and_errors(table), describe_signers(table)
        save_table(missing, args.results / "tables" / f"{args.out}_{name}_missing_hands")
        save_table(signers, args.results / "tables" / f"{args.out}_{name}_signers")
        print(f"\n{name}\n{missing.to_string(index=False)}\n{signers.to_string(index=False)}")


if __name__ == "__main__":
    main()
