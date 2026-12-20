"""Figures for the report: macro F1 per test signer, and training curves.

Trains nothing; reads results/runs.csv and results/history/.
Usage: python src/figures.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d --out exp1
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window
import matplotlib.pyplot as plt
import pandas as pd

from evaluate import latest_runs
from splits import ROUNDS

# Colours in a fixed order (a palette checked for colour-blind readers); text stays grey/black.
COLOURS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
LEFT_HANDED = {"Amy", "Ernest"}
NAMES = {"exp1_bilstm": "BiLSTM", "exp1_transformer_linear": "Transformer (linear stem)",
         "exp1_transformer_conv1d": "Transformer (conv1d stem)"}


def style(axis):
    """Quiet axes: light horizontal grid, no box on top and right."""
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color(SOFT)
    axis.tick_params(colors=SOFT, labelcolor=INK)


def per_signer_bars(runs, configs, path):
    """Grouped bars: mean test macro F1 over the seeds for each signer; whiskers show the lowest and highest seed."""
    signers = [ROUNDS[r][0] for r in sorted(ROUNDS)]
    width = 0.8 / len(configs)
    figure, axis = plt.subplots(figsize=(10, 4.6))
    for i, name in enumerate(configs):
        by_signer = latest_runs(runs, name).groupby("test_signer")["test_macro_f1"]
        mean, low, high = (by_signer.agg(f).reindex(signers) for f in ["mean", "min", "max"])
        x = [s + (i - (len(configs) - 1) / 2) * width for s in range(len(signers))]
        label = f"{NAMES.get(name, name)}: mean {mean.mean():.3f}"
        axis.bar(x, mean, width, color=COLOURS[i], edgecolor="white", linewidth=1.5, label=label)
        axis.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ticks = [f"{s}\n(left-handed)" if s in LEFT_HANDED else s for s in signers]
    axis.set_xticks(range(len(signers)), ticks)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Test macro F1", color=INK)
    axis.set_title("Macro F1 on each unseen signer (LOSO, 40 signs; bars = mean of 3 seeds, whiskers = min to max)",
                   color=INK, fontsize=10, loc="left")
    style(axis)
    axis.legend(frameon=False, loc="upper left", ncol=len(configs), fontsize=9, labelcolor=INK)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def training_curves(runs, configs, results, path, round_number=1, seed=0):
    """Loss and validation macro F1 per epoch for one round, for the learning rate that round kept."""
    figure, axes = plt.subplots(2, len(configs), figsize=(4 * len(configs), 6), sharex="col")
    for col, name in enumerate(configs):
        run = latest_runs(runs, name).query("round == @round_number and seed == @seed").iloc[0]
        history = pd.read_csv(results / "history" / f"{run['run_id']}.csv")
        history = history[history["learning_rate"] == run["learning_rate"]]
        top, bottom = axes[0, col], axes[1, col]
        top.plot(history["epoch"], history["train_loss"], color=COLOURS[0], linewidth=2, label="train loss")
        top.plot(history["epoch"], history["val_loss"], color=COLOURS[1], linewidth=2, label="validation loss")
        bottom.plot(history["epoch"], history["val_macro_f1"], color=COLOURS[0], linewidth=2)
        for axis in (top, bottom):
            axis.axvline(run["best_epoch"], color=SOFT, linestyle="--", linewidth=1)
            style(axis)
        top.set_title(f"{NAMES.get(name, name)}\nlr {run['learning_rate']:g}, best epoch {run['best_epoch']}",
                      color=INK, fontsize=10)
        bottom.set_ylim(0, 1)
        bottom.set_xlabel("Epoch", color=INK)
    axes[0, 0].set_ylabel("Loss (label smoothing 0.1)", color=INK)
    axes[1, 0].set_ylabel("Validation macro F1", color=INK)
    axes[0, 0].legend(frameon=False, fontsize=9, labelcolor=INK)
    run = latest_runs(runs, configs[0]).query("round == @round_number").iloc[0]
    figure.suptitle(f"Training curves, round {round_number} (test {run['test_signer']}, validation "
                    f"{run['val_signer']}), seed {seed}; dashed line = epoch kept", color=INK, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    results = Path(args.results)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(results / "runs.csv")
    per_signer_bars(runs, args.configs, results / "figures" / f"{args.out}_per_signer_macro_f1.png")
    training_curves(runs, args.configs, results, results / "figures" / f"{args.out}_training_curves.png", args.round)
    print("Saved figures to", results / "figures")


if __name__ == "__main__":
    main()
