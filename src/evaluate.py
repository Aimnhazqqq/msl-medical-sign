"""Combine the saved test predictions of all rounds into tables. Trains nothing.

Usage: python src/evaluate.py --configs subset_bilstm subset_transformer_conv1d --out phase2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from extraction_stats import save_table
from splits import ROUNDS


def latest_runs(runs, config_name):
    """Keep the newest run for every seed and round, and check that they used the same settings."""
    chosen = runs[runs["config"] == config_name].drop_duplicates(["seed", "round"], keep="last")
    if chosen.empty:
        raise ValueError(f"No runs for {config_name}")
    if chosen["config_hash"].nunique() != 1:
        raise ValueError(f"The runs of {config_name} used different settings")
    for seed, rounds in chosen.groupby("seed")["round"]:
        if set(rounds) != set(ROUNDS):
            raise ValueError(f"{config_name} seed {seed}: rounds {sorted(set(ROUNDS) - set(rounds))} are missing")
    return chosen


def per_signer_table(runs_by_config, metric):
    """Rows: models. Columns: test signers, then the mean and standard deviation over signers.

    With several seeds, each signer's score is first averaged over the seeds.
    """
    rows = []
    for name, runs in runs_by_config.items():
        scores = runs.groupby("test_signer")[metric].mean()[[test for test, _ in ROUNDS.values()]]
        rows.append({"config": name, **scores, "mean": scores.mean(), "sd": scores.std(ddof=1)})
    return pd.DataFrame(rows).round(3)


def load_test_predictions(runs, results):
    """All test predictions of one experiment in one table."""
    tables = [pd.read_csv(results / "predictions" / f"{run_id}.csv") for run_id in runs["run_id"]]
    table = pd.concat(tables)
    return table[table["part"] == "test"]


def confused_pairs(matrix, names, top=10):
    """Sign pairs that are mixed up most often, adding both directions together."""
    both = matrix + matrix.T
    rows = [(names[i], names[j], matrix[i, j], matrix[j, i], both[i, j])
            for i in range(len(names)) for j in range(i + 1, len(names)) if both[i, j] > 0]
    rows.sort(key=lambda r: -r[-1])
    return pd.DataFrame(rows[:top], columns=["sign_a", "sign_b", "a_read_as_b", "b_read_as_a", "total"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True, help="experiment names")
    parser.add_argument("--out", required=True, help="start of the output file names")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels.csv"))
    args = parser.parse_args()
    tables = args.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    all_runs = pd.read_csv(args.results / "runs.csv")
    names = pd.read_csv(args.labels).set_index("sign_number")["malay"]
    runs = {name: latest_runs(all_runs, name) for name in args.configs}

    for metric in ("macro_f1", "accuracy", "top5"):
        for part in ("test", "val"):
            table = per_signer_table(runs, f"{part}_{metric}")
            save_table(table, tables / f"{args.out}_{part}_{metric}")
            if metric != "top5":
                print(f"\n{part} {metric}, by test signer\n{table.to_string(index=False)}")

    for name in args.configs:
        predictions = load_test_predictions(runs[name], args.results)
        signs = sorted(predictions["sign_number"].unique())
        matrix = confusion_matrix(predictions["sign_number"], predictions["predicted"], labels=signs)
        labels = [f"{names[s]} ({s})" for s in signs]
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(tables / f"{args.out}_{name}_confusion.csv")
        f1 = f1_score(predictions["sign_number"], predictions["predicted"], labels=signs, average=None)
        per_sign = pd.DataFrame({"sign": labels, "clips": matrix.sum(axis=1), "f1": f1.round(3)}).sort_values("f1")
        pairs = confused_pairs(matrix, labels)
        save_table(per_sign, tables / f"{args.out}_{name}_per_sign")
        save_table(pairs, tables / f"{args.out}_{name}_confused_pairs")
        print(f"\n{name}: {int(np.trace(matrix))} of {matrix.sum()} test clips correct")
        print(per_sign.to_string(index=False))
        print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
