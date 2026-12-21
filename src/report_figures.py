"""Figures for the final report, drawn at the size they are printed (about 6 inches wide) so the text stays readable.

Trains nothing; reads results/runs.csv, results/history/ and results/tables/.
Usage: python src/report_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import figures
from evaluate import latest_runs

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
BLUE, ORANGE, AQUA, VIOLET = figures.COLOURS
RED = "#ec4647"
INK, SOFT, GRID = figures.INK, figures.SOFT, figures.GRID
PALE = "#f2f6fc"
OUT = Path("results/figures")
RESULTS = Path("results")
SIGNERS = ["Amy", "Albert", "Choo", "Ernest", "Joel", "Sue", "Sue_mum"]
NAMES = {"exp1_bilstm": "BiLSTM (baseline)", "exp1_transformer_linear": "Transformer, linear stem",
         "exp1_transformer_conv1d": "Transformer, conv1d stem (proposed)",
         "exp3h_hands_only_flip": "Final: conv1d, hands only + mirroring"}


def box(axis, x, y, w, h, title, lines=(), fill=PALE, edge=BLUE, title_size=9, line_size=8, width=1.3):
    """A rounded box with a bold title and smaller lines under it (coordinates in inches)."""
    axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                  facecolor=fill, edgecolor=edge, linewidth=width))
    axis.text(x + w / 2, y + h - 0.1, title, ha="center", va="top", fontsize=title_size, weight="bold", color=INK)
    for i, line in enumerate(lines):
        axis.text(x + w / 2, y + h - 0.33 - 0.17 * i, line, ha="center", va="top", fontsize=line_size, color=INK)


def arrow(axis, start, end, dashed=False):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, color=SOFT,
                                   linewidth=1.1, linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


def canvas(width, height):
    """A blank figure whose axis units are inches."""
    figure = plt.figure(figsize=(width, height))
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    return figure, axis


def workflow():
    """System workflow, top to bottom: one preprocessing path shared by training, evaluation and the app."""
    figure, axis = canvas(6.3, 5.9)
    steps = [
        ("1. Video clip", [".mp4 of one isolated sign", "from the dataset or an upload"]),
        ("2. MediaPipe Holistic", ["33 body + 2 × 21 hand landmarks", "x, y, z per frame; NaN if not found"]),
        ("3. Clean", ["aspect ratio; fill hand gaps ≤ 3 frames", "presence flag per hand per frame"]),
        ("4. Normalise and resample", ["origin: mid-shoulder; unit: shoulder width", "resample to 32 frames"]),
        ("5. Model", ["conv1d stem + Transformer encoder", "final model: hands only (128 features)"]),
        ("6. Output", ["top 3 signs in Malay and English, with track record", "keypoint view; warning if hands < 50% of frames"]),
    ]
    x, w, h, gap, top = 0.1, 3.3, 0.74, 0.2, 5.8
    ys = [top - h - i * (h + gap) for i in range(len(steps))]
    for i, (title, lines) in enumerate(steps):
        box(axis, x, ys[i], w, h, title, lines)
        if i < len(steps) - 1:
            arrow(axis, (x + w / 2, ys[i]), (x + w / 2, ys[i + 1] + h))
    # Training-only augmentation enters between cleaning (step 3) and normalisation (step 4).
    ax_, aw = 3.85, 2.35
    aug_y = ys[3] + 0.1
    box(axis, ax_, aug_y, aw, 1.3, "Augmentation", ["training clips only", "time: crop 80–100%, drop ≤ 10%",
                                                      "space: rotate ±15°, scale ±10%,", "shift ±0.05, jitter σ 0.01",
                                                      "mirroring (final model)"], fill="#fff6ee", edge=ORANGE)
    arrow(axis, (ax_, aug_y + 0.95), (x + w + 0.02, ys[3] + h + gap / 2), dashed=True)
    ev_y = ys[5] + 0.3
    box(axis, ax_, ev_y, aw, 1.0, "Evaluation", ["leave-one-signer-out, 7 rounds", "1 test + 1 validation signer",
                                                  "macro F1 per held-out signer"], fill="#eefaf6", edge=AQUA)
    arrow(axis, (x + w + 0.02, ys[4] + h / 2), (ax_, ev_y + 0.75), dashed=True)
    axis.text(x, 0.05, "Dashed arrows: used only while developing the model (not in the prototype).", fontsize=7.5, color=SOFT)
    figure.savefig(OUT / "report_workflow.png", dpi=250)
    plt.close(figure)


def models():
    """The three compared architectures side by side."""
    figure, axis = canvas(6.3, 6.1)
    columns = [
        ("BiLSTM\n(baseline)", "709,160 parameters", ORANGE, [
            ("Input", "32 frames × 227 features"), ("Linear 227 → 128", "GELU, dropout"),
            ("2-layer BiLSTM", "hidden 128 per direction"), ("Mean + max pooling", "over the 32 frames"),
            ("Dropout + linear", "→ 40 sign scores")]),
        ("Transformer,\nlinear stem", "303,912 parameters", BLUE, [
            ("Input", "32 frames × 227 features"), ("Linear 227 → 128", "one token per frame"),
            ("CLS token + positions", "33 tokens × 128"), ("2 encoder layers", "4 heads, FF 256, dropout 0.2"),
            ("LayerNorm + linear", "CLS → 40 sign scores")]),
        ("Transformer, conv1d\nstem (proposed)", "469,928 parameters", AQUA, [
            ("Input", "32 frames × 227 features"), ("Conv1d k=5, BN, GELU", "Conv1d k=3, BN, GELU"),
            ("CLS token + positions", "33 tokens × 128"), ("2 encoder layers", "4 heads, FF 256, dropout 0.2"),
            ("LayerNorm + linear", "CLS → 40 sign scores")]),
    ]
    w, h, gap = 1.92, 0.7, 0.3
    for c, (title, params, colour, layers) in enumerate(columns):
        x = 0.08 + c * (w + 0.19)
        axis.text(x + w / 2, 6.02, title, ha="center", va="top", fontsize=9, weight="bold", color=INK, linespacing=1.15)
        axis.text(x + w / 2, 5.6, params, ha="center", va="top", fontsize=8, color=SOFT)
        for i, (name, detail) in enumerate(layers):
            y = 4.55 - i * (h + gap)
            highlight = c == 2 and i == 1
            axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                          facecolor="#e2f7f1" if highlight else PALE, edgecolor=colour,
                                          linewidth=2.2 if highlight else 1.2))
            axis.text(x + w / 2, y + h * 0.66, name, ha="center", va="center", fontsize=8, weight="bold", color=INK)
            axis.text(x + w / 2, y + h * 0.3, detail, ha="center", va="center", fontsize=7.5, color=INK)
            if i < len(layers) - 1:
                arrow(axis, (x + w / 2, y), (x + w / 2, y - gap))
    axis.text(0.08, 0.2, "Input size shown for the default features (225 coordinates + 2 hand flags). The final model\n"
              "uses the hands only (128 features) and has 406,568 parameters.", fontsize=7.5, color=SOFT, va="bottom")
    figure.savefig(OUT / "report_models.png", dpi=250)
    plt.close(figure)


def per_signer(configs, path):
    """Grouped bars: mean test macro F1 over the seeds for each signer; whiskers show the lowest and highest seed."""
    runs = pd.read_csv(RESULTS / "runs.csv")
    width = 0.8 / len(configs)
    figure, axis = plt.subplots(figsize=(6.6, 3.5))
    for i, name in enumerate(configs):
        by_signer = latest_runs(runs, name).groupby("test_signer")["test_macro_f1"]
        mean, low, high = (by_signer.agg(f).reindex(SIGNERS) for f in ["mean", "min", "max"])
        x = [s + (i - (len(configs) - 1) / 2) * width for s in range(len(SIGNERS))]
        axis.bar(x, mean, width, color=figures.COLOURS[i], edgecolor="white", linewidth=0.8,
                 label=f"{NAMES[name]}: mean {mean.mean():.3f}")
        axis.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    ticks = [f"{s}\n(left-handed)" if s in figures.LEFT_HANDED else s for s in SIGNERS]
    axis.set_xticks(range(len(SIGNERS)), ticks)
    axis.set_ylim(0, 1.0)
    axis.set_ylabel("Test macro F1", color=INK)
    figures.style(axis)
    # Legend above the plot so it never covers a bar or a gridline.
    axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, labelcolor=INK,
                columnspacing=1.2, handlelength=1.2, borderaxespad=0)
    figure.tight_layout()
    figure.savefig(path, dpi=250)
    plt.close(figure)


def training_curves(configs, round_number=1, seed=0):
    """Loss and validation macro F1 per epoch for one round, for the learning rate that round kept."""
    runs = pd.read_csv(RESULTS / "runs.csv")
    figure, axes = plt.subplots(2, len(configs), figsize=(6.6, 4.3), sharex="col")
    for col, name in enumerate(configs):
        run = latest_runs(runs, name).query("round == @round_number and seed == @seed").iloc[0]
        history = pd.read_csv(RESULTS / "history" / f"{run['run_id']}.csv")
        history = history[history["learning_rate"] == run["learning_rate"]]
        top, bottom = axes[0, col], axes[1, col]
        top.plot(history["epoch"], history["train_loss"], color=BLUE, linewidth=1.5, label="training loss")
        top.plot(history["epoch"], history["val_loss"], color=ORANGE, linewidth=1.5, label="validation loss")
        bottom.plot(history["epoch"], history["val_macro_f1"], color=BLUE, linewidth=1.5)
        for axis in (top, bottom):
            axis.axvline(run["best_epoch"], color=SOFT, linestyle="--", linewidth=0.9)
            figures.style(axis)
        top.set_title(f"{NAMES[name].replace(' (proposed)', '').replace(' (baseline)', '')}\n"
                      f"lr {run['learning_rate']:g}, epoch kept {run['best_epoch']}", color=INK)
        bottom.set_ylim(0, 1)
        bottom.set_xlabel("Epoch", color=INK)
    axes[0, 0].set_ylabel("Loss", color=INK)
    axes[1, 0].set_ylabel("Validation macro F1", color=INK)
    axes[0, 0].legend(frameon=False, loc="upper right", labelcolor=INK, handlelength=1.2)
    figure.tight_layout()
    figure.savefig(OUT / "report_training_curves.png", dpi=250)
    plt.close(figure)


def seen_unseen():
    """Exp 2: Kaggle split (seen signers) against LOSO (unseen signers)."""
    table = pd.read_csv(RESULTS / "tables" / "exp2_seen_vs_unseen.csv")
    names = {"bilstm": "BiLSTM", "transformer_conv1d": "Transformer (conv1d stem)"}
    figure, axis = plt.subplots(figsize=(5.4, 3.5))
    width = 0.36
    for i, row in table.iterrows():
        for j, (part, sd, colour, label) in enumerate([
                ("seen_macro_f1", "seen_macro_f1_sd_seeds", BLUE, "Seen signers (Kaggle split; whisker = SD over 3 seeds)"),
                ("unseen_macro_f1", "unseen_macro_f1_sd_signers", ORANGE, "Unseen signers (LOSO; whisker = SD over 7 signers)")]):
            x = i + (j - 0.5) * width
            axis.bar(x, row[part], width, color=colour, edgecolor="white", linewidth=1, label=label if i == 0 else None)
            axis.errorbar(x, row[part], yerr=row[sd], fmt="none", ecolor=INK, elinewidth=0.8, capsize=3)
            axis.text(x, row[part] + row[sd] + 0.02, f"{row[part]:.3f}", ha="center", color=INK)
        axis.annotate(f"drop {row['drop_macro_f1']:.3f}", xy=(i + width / 2, row["unseen_macro_f1"] + 0.16),
                      xytext=(i, row["seen_macro_f1"] + 0.12), ha="center", color=INK, weight="bold",
                      arrowprops={"arrowstyle": "-|>", "color": SOFT, "linewidth": 0.9})
    axis.set_xticks(range(len(table)), [names[m] for m in table["model"]])
    axis.set_ylim(0, 1.28)
    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_ylabel("Test macro F1", color=INK)
    figures.style(axis)
    axis.legend(frameon=False, loc="upper left", labelcolor=INK, handlelength=1.2)
    figure.tight_layout()
    figure.savefig(OUT / "report_seen_vs_unseen.png", dpi=250)
    plt.close(figure)


def ablations():
    """Exp 3: change in mean test macro F1 against the proposed model (seed 0), with the seed noise band."""
    runs = pd.read_csv(RESULTS / "runs.csv")
    base = latest_runs(runs, "exp1_transformer_conv1d").query("seed == 0")["test_macro_f1"].mean()
    labels = {"exp3a_no_normalise": "3a  no shoulder normalisation", "exp3b_no_augment": "3b  no augmentation",
              "exp3e_zero_fill": "3e  zero-fill only", "exp3d_velocity": "3d  + velocity features",
              "exp3f_flip": "3f  + mirroring", "exp3c_hands_only": "3c  hands only (no body points)",
              "exp3h_hands_only_flip": "3h  hands only + mirroring"}
    changes = {labels[c]: latest_runs(runs, c).query("seed == 0")["test_macro_f1"].mean() - base for c in labels}
    order = sorted(changes, key=changes.get)
    figure, axis = plt.subplots(figsize=(6.2, 3.2))
    means = latest_runs(runs, "exp1_transformer_conv1d").groupby("seed")["test_macro_f1"].mean()
    noise = means.max() - means.min()
    axis.axvspan(-noise, noise, color="#ececec", zorder=0)
    axis.text(0, len(order) - 0.4, f"seed noise ±{noise:.3f}", ha="center", fontsize=7.5, color=SOFT)
    for i, name in enumerate(order):
        value = changes[name]
        axis.barh(i, value, 0.6, color=BLUE if value > 0 else RED, edgecolor="white")
        axis.text(value + (0.006 if value > 0 else -0.006), i, f"{value:+.3f}".replace("-", "−"), va="center",
                  ha="left" if value > 0 else "right", color=INK)
    axis.axvline(0, color=SOFT, linewidth=0.9)
    axis.set_yticks(range(len(order)), order)
    axis.set_xlim(-0.2, 0.22)
    axis.set_xlabel(f"Change in mean test macro F1 (proposed model, seed 0: {base:.3f})", color=INK)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=SOFT, labelcolor=INK)
    figure.tight_layout()
    figure.savefig(OUT / "report_ablations.png", dpi=250)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exp1 = ["exp1_bilstm", "exp1_transformer_linear", "exp1_transformer_conv1d"]
    workflow()
    models()
    per_signer(exp1, OUT / "report_exp1_per_signer.png")
    per_signer(exp1 + ["exp3h_hands_only_flip"], OUT / "report_final_per_signer.png")
    training_curves(exp1)
    seen_unseen()
    ablations()
    print("Saved report figures to", OUT)


if __name__ == "__main__":
    main()
