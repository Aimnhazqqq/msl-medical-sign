"""Phase 4: train the final model on all 7 signers, for a fixed number of epochs, without early stopping.

There is no validation or test signer left, so the number of epochs and the learning rate come from the
LOSO runs of the same config: the median best epoch, and the learning rate chosen most often.
The learning-rate schedule is the same as in those runs (warm-up, then cosine over train.epochs), and
training simply stops at the chosen epoch, so the model is trained the way the LOSO models were.

Usage: python src/train_final.py --config configs/exp3h_hands_only_flip.yaml --out app/model/final_model.pt
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import config_hash, load_config
from dataset import ClipSet, load_metadata
from metrics import compute_metrics
from models import build_model, count_parameters
from train import learning_rate_factor, predict, train_one_epoch


def settings_from_loso(config):
    """Median best epoch and most often chosen learning rate of this config's LOSO runs."""
    runs = pd.read_csv(Path(config["paths"]["results"]) / "runs.csv")
    runs = runs[(runs["config"] == config["name"]) & (runs["config_hash"] == config_hash(config))]
    if runs.empty:
        raise ValueError(f"No LOSO runs of {config['name']} with these settings")
    return int(runs["best_epoch"].median()), float(runs["learning_rate"].mode().iloc[0]), len(runs)


def train_fixed(config, epochs, learning_rate, seed):
    """Train on every clip for a fixed number of epochs. Returns the model, the clips and the loss per epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    settings = config["train"]
    clips = ClipSet(load_metadata(config), config, training=True)
    n_features = clips.make_inputs().shape[2]
    model = build_model(config["model"], n_features, config["features"]["frames"], len(config["sign_numbers"]))
    loss_function = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda e: learning_rate_factor(e, settings["warmup_epochs"], settings["epochs"]))
    losses = []
    for epoch in range(1, epochs + 1):
        inputs = clips.make_inputs(rng) if config["augment"]["enabled"] else clips.make_inputs()
        losses.append(train_one_epoch(model, inputs, clips.targets, optimiser, loss_function, settings))
        scheduler.step()
        if epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch}/{epochs}  train loss {losses[-1]:.3f}", flush=True)
    return model, clips, n_features, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = load_config(args.config)
    epochs, learning_rate, n_runs = settings_from_loso(config)
    print(f"{config['name']}: {epochs} epochs (median of {n_runs} LOSO runs), learning rate {learning_rate}")

    start = time.perf_counter()
    model, clips, n_features, losses = train_fixed(config, epochs, learning_rate, args.seed)
    seconds = time.perf_counter() - start
    # The training clips are the only clips left, so this only checks that training worked.
    fit = compute_metrics(predict(model, clips.make_inputs()).numpy(), clips.targets.numpy())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": model.state_dict(), "config": config, "n_features": n_features,
                "epochs": epochs, "learning_rate": learning_rate, "seed": args.seed}, args.out)
    pd.DataFrame({"epoch": range(1, epochs + 1), "train_loss": losses}).round(5).to_csv(
        args.out.with_suffix(".history.csv"), index=False)
    print(f"Saved {args.out}: {count_parameters(model):,} parameters, {len(clips.targets)} clips, "
          f"{seconds:.0f} s, training accuracy {fit['accuracy']:.3f} (not a test score)")


if __name__ == "__main__":
    main()
