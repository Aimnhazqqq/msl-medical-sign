"""Choose the app's "not sure" threshold on the validation signers, then report what it does on the test signers.

Trains nothing. It reads the saved predictions of the final setup's LOSO runs (7 rounds x 3 seeds), where
every clip has a probability for each of the 40 signs.

The rule: the app answers plainly only when the top sign's probability is at least a threshold. Below it,
the app still shows the top three but says it is not sure and asks for the sign to be recorded again.
The threshold is the lowest value (in steps of 0.05) at which the clips the app answers plainly are right
at least TARGET of the time on the VALIDATION signers. The test signers are only used to report the result.

Usage: python src/confidence_check.py
Writes results/tables/confidence_check.{csv,md}, results/tables/confidence_threshold.json and
results/figures/confidence_check.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import latest_runs  # noqa: E402
from extraction_stats import save_table  # noqa: E402

CONFIG = "exp3h_hands_only_flip"
TARGET = 0.85  # plain answers should be right at least 85% of the time on the validation signers
GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def load_predictions(results, config=CONFIG):
    """Validation and test predictions of every seed and round, with the top confidence and correctness."""
    runs = latest_runs(pd.read_csv(results / "runs.csv"), config)
    table = pd.concat(pd.read_csv(results / "predictions" / f"{run_id}.csv") for run_id in runs["run_id"])
    probabilities = table[[f"p_{i}" for i in range(1, 41)]].to_numpy()
    top3 = np.argsort(probabilities, axis=1)[:, ::-1][:, :3] + 1  # column p_k is sign number k
    return pd.DataFrame({"part": table["part"].to_numpy(),
                         "confidence": probabilities.max(axis=1),
                         "correct": (table["predicted"] == table["sign_number"]).to_numpy(),
                         "in_top3": (top3 == table["sign_number"].to_numpy()[:, None]).any(axis=1)})


def coverage_table(table, thresholds=GRID):
    """For each threshold: share of clips answered plainly, and how often those and the others were right."""
    rows = []
    for t in thresholds:
        sure = table["confidence"] >= t
        rows.append({"threshold": t, "answered": sure.mean(),
                     "right_when_answered": table.loc[sure, "correct"].mean() if sure.any() else np.nan,
                     "right_when_not_sure": table.loc[~sure, "correct"].mean() if (~sure).any() else np.nan})
    return pd.DataFrame(rows)


def choose_threshold(validation, target=TARGET, thresholds=GRID):
    """Lowest threshold whose plain answers are right at least `target` of the time. Validation clips only."""
    if set(validation["part"]) != {"val"}:
        raise ValueError("The threshold must be chosen on validation clips only")
    table = coverage_table(validation, thresholds)
    passing = table[table["right_when_answered"] >= target]
    if passing.empty:
        raise ValueError(f"No threshold reaches {target:.0%} on the validation signers")
    return float(passing["threshold"].iloc[0])


def calibration_error(table, bins=10):
    """Expected calibration error: the gap between confidence and accuracy, averaged over confidence bins."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(table["confidence"], edges) - 1, 0, bins - 1)
    gaps = [abs(table["correct"][which == b].mean() - table["confidence"][which == b].mean()) * (which == b).mean()
            for b in range(bins) if (which == b).any()]
    return float(sum(gaps))


def draw(val, test, threshold, path):
    """Accuracy of the plain answers against the share of clips answered, for both groups of signers."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for name, table, colour in (("Validation signers", val, "#257de0"), ("Test signers (unseen)", test, "#f47230")):
        ax.plot(table["answered"] * 100, table["right_when_answered"] * 100, "-o", ms=3, color=colour, label=name)
        chosen = table[table["threshold"] == threshold].iloc[0]
        ax.plot(chosen["answered"] * 100, chosen["right_when_answered"] * 100, "o", ms=8, mfc="none", color=colour)
    ax.axhline(TARGET * 100, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Clips answered without a 'not sure' message (%)")
    ax.set_ylabel("Top sign right (%)")
    ax.set_title(f"Threshold {threshold:.2f}, chosen on the validation signers (circles)", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    table = load_predictions(args.results)
    validation, test = table[table["part"] == "val"], table[table["part"] == "test"]
    threshold = choose_threshold(validation)
    val_rows, test_rows = coverage_table(validation), coverage_table(test)

    both = val_rows.merge(test_rows, on="threshold", suffixes=("_val", "_test")).round(3)
    save_table(both, args.results / "tables" / "confidence_check")
    draw(val_rows, test_rows, threshold, args.results / "figures" / "confidence_check.png")

    at_test = test_rows[test_rows["threshold"] == threshold].iloc[0]
    summary = {"config": CONFIG, "target": TARGET, "threshold": threshold,
               "validation_clips": int(len(validation)), "test_clips": int(len(test)),
               "test_accuracy_all": round(float(test["correct"].mean()), 3),
               "test_answered": round(float(at_test["answered"]), 3),
               "test_right_when_answered": round(float(at_test["right_when_answered"]), 3),
               "test_right_when_not_sure": round(float(at_test["right_when_not_sure"]), 3),
               "test_in_top3_when_not_sure": round(float(test.loc[test["confidence"] < threshold, "in_top3"].mean()), 3),
               "calibration_error_val": round(calibration_error(validation), 3),
               "calibration_error_test": round(calibration_error(test), 3)}
    (args.results / "tables" / "confidence_threshold.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
