"""Train one experiment under leave-one-signer-out and log every round.

Usage: python src/train.py --config configs/subset_bilstm.yaml --rounds 1 2 3 4 5 6 7 --seeds 0
"""
import argparse
import copy
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import config_hash, load_config
from dataset import ClipSet, load_metadata
from metrics import compute_metrics
from models import build_model, count_parameters
from splits import ROUNDS, split_metadata


def learning_rate_factor(epoch, warmup, epochs):
    """Rise in a straight line during the warm-up, then fall to 0 along a cosine curve."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / (epochs - warmup)))


def train_one_epoch(model, inputs, targets, optimiser, loss_function, settings):
    """Go through the training clips once in random order. Returns the mean loss."""
    model.train()
    total = 0.0
    for batch in torch.randperm(len(targets)).split(settings["batch_size"]):
        loss = loss_function(model(inputs[batch]), targets[batch])
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
        optimiser.step()
        total += loss.item() * len(batch)
    return total / len(targets)


@torch.no_grad()
def predict(model, inputs):
    """Class scores (logits) for all clips, with dropout switched off."""
    model.eval()
    return torch.cat([model(batch) for batch in inputs.split(256)])


def fit(model, train_set, val_set, settings, augment, seed):
    """Train with early stopping on the validation signer. Returns the history and the best epoch.

    The test signer is not passed to this function, so it cannot influence training.
    """
    rng = np.random.default_rng(seed)
    loss_function = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda e: learning_rate_factor(e, settings["warmup_epochs"], settings["epochs"]))
    train_clean, val_inputs = train_set.make_inputs(), val_set.make_inputs()
    history, best, best_epoch, best_weights = [], (-1.0, 0.0), 0, None
    for epoch in range(1, settings["epochs"] + 1):
        inputs = train_set.make_inputs(rng) if augment else train_clean
        loss = train_one_epoch(model, inputs, train_set.targets, optimiser, loss_function, settings)
        scheduler.step()
        scores = predict(model, val_inputs)
        val = compute_metrics(scores.numpy(), val_set.targets.numpy())
        val_loss = nn.functional.cross_entropy(scores, val_set.targets).item()
        history.append({"epoch": epoch, "train_loss": loss, "val_loss": val_loss,
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        # Higher validation F1 wins. If it is equal, the lower validation loss wins.
        if (val["macro_f1"], -val_loss) > best:
            best, best_epoch = (val["macro_f1"], -val_loss), epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(best_weights)
    return history, best_epoch


def save_predictions(path, parts, scores, config):
    """One row per validation and test clip: the true sign, the predicted sign and all scores."""
    signs = config["sign_numbers"]
    tables = []
    for name in ("val", "test"):
        probability = torch.softmax(scores[name], dim=1).numpy()
        table = parts[name].table[["path", "signer", "sign_number"]].reset_index(drop=True)
        table.insert(0, "part", name)
        table["predicted"] = [signs[i] for i in probability.argmax(axis=1)]
        tables.append(pd.concat([table, pd.DataFrame(probability.round(5), columns=[f"p_{s}" for s in signs])], axis=1))
    pd.concat(tables).to_csv(path, index=False)


def append_run(path, row):
    """Add one line to the run log. Existing lines are never changed."""
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_round(config, metadata, round_number, seed):
    """Train, validate and finally test one round. Returns the line for the run log."""
    torch.manual_seed(seed)
    split = split_metadata(metadata, round_number, config["left_out"])  # also checks for leakage
    parts = {name: ClipSet(table, config, training=name == "train") for name, table in split.items()}
    n_features = parts["val"].make_inputs().shape[2]
    model = build_model(config["model"], n_features, config["features"]["frames"], len(config["sign_numbers"]))

    start = time.perf_counter()
    history, best_epoch = fit(model, parts["train"], parts["val"], config["train"],
                              config["augment"]["enabled"], seed)
    seconds = time.perf_counter() - start

    # The test signer is used here for the first time, once, with the chosen weights.
    scores = {name: predict(model, part.make_inputs()) for name, part in parts.items()}
    results = {name: compute_metrics(scores[name].numpy(), parts[name].targets.numpy()) for name in parts}

    now = datetime.now()
    run_id = f"{now:%Y%m%d-%H%M%S}_{config['name']}_s{seed}_r{round_number}"
    folder = Path(config["paths"]["results"])
    for name in ("predictions", "history", "checkpoints"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    save_predictions(folder / "predictions" / f"{run_id}.csv", parts, scores, config)
    pd.DataFrame(history).round(5).to_csv(folder / "history" / f"{run_id}.csv", index=False)
    torch.save({"weights": model.state_dict(), "config": config, "n_features": n_features},
               folder / "checkpoints" / f"{run_id}.pt")

    row = {"date": f"{now:%Y-%m-%d %H:%M:%S}", "run_id": run_id, "config": config["name"],
           "config_hash": config_hash(config), "model": config["model"]["name"], "seed": seed,
           "round": round_number, "test_signer": ROUNDS[round_number][0], "val_signer": ROUNDS[round_number][1],
           "n_train": len(parts["train"].targets), "n_val": len(parts["val"].targets),
           "n_test": len(parts["test"].targets), "parameters": count_parameters(model),
           "best_epoch": best_epoch, "epochs_run": len(history), "train_seconds": round(seconds, 1)}
    for name in ("train", "val", "test"):
        row.update({f"{name}_{metric}": round(value, 4) for metric, value in results[name].items()})
    append_run(folder / "runs.csv", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", required=True, help="one or more experiment files")
    parser.add_argument("--rounds", type=int, nargs="+", default=list(ROUNDS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--results", help="write to another folder (for quick tests)")
    args = parser.parse_args()
    for path in args.config:
        config = load_config(path)
        if args.results:
            config["paths"]["results"] = args.results
        torch.set_num_threads(config["train"]["threads"])
        metadata = load_metadata(config)
        print(f"{config['name']}: {len(config['sign_numbers'])} signs, {len(metadata)} clips, "
              f"chance accuracy {1 / len(config['sign_numbers']):.3f}", flush=True)
        for seed in args.seeds:
            for number in args.rounds:
                r = run_round(config, metadata, number, seed)
                print(f"  seed {seed} round {number} test={r['test_signer']:8s} params {r['parameters']:,} "
                      f"best epoch {r['best_epoch']}/{r['epochs_run']} {r['train_seconds']}s | accuracy train "
                      f"{r['train_accuracy']:.3f} val {r['val_accuracy']:.3f} test {r['test_accuracy']:.3f} | "
                      f"macro F1 val {r['val_macro_f1']:.3f} test {r['test_macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
