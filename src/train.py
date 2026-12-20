"""Train one experiment under leave-one-signer-out and log every round.

Usage: python src/train.py --config configs/exp1_bilstm.yaml --seeds 0 1 2 --workers 6 --resume
"""
import argparse
import copy
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def fit(model, train_set, val_set, settings, learning_rate, augment, seed):
    """Train with early stopping on the validation signer. Returns the history, the best epoch
    and the best validation score.

    The test signer is not passed to this function, so it cannot influence training.
    """
    rng = np.random.default_rng(seed)
    loss_function = nn.CrossEntropyLoss(label_smoothing=settings["label_smoothing"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate,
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
    return history, best_epoch, best


def fit_best_learning_rate(config, parts, seed):
    """Train once per learning rate and keep the model with the best validation score.

    Every round makes this choice with its own validation signer. One choice for all rounds would use
    the test signers, because each signer is the validation signer of another round.
    """
    rates = config["train"]["learning_rate"]
    rates = rates if isinstance(rates, list) else [rates]
    n_features = parts["val"].make_inputs().shape[2]
    histories, chosen = [], None
    for rate in rates:
        torch.manual_seed(seed)  # the same starting weights for every learning rate
        model = build_model(config["model"], n_features, config["features"]["frames"], len(config["sign_numbers"]))
        history, best_epoch, best = fit(model, parts["train"], parts["val"], config["train"], rate,
                                        config["augment"]["enabled"], seed)
        histories += [{"learning_rate": rate, **line} for line in history]
        if chosen is None or best > chosen["best"]:
            chosen = {"model": model, "learning_rate": rate, "best_epoch": best_epoch, "best": best,
                      "epochs_run": len(history), "n_features": n_features}
    return chosen, histories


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
    if not is_new and path.read_text(encoding="utf-8").splitlines()[0].split(",") != list(row):
        raise ValueError(f"The columns of {path} do not match this run")
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_round(config, round_number, seed, workers=1):
    """Train, validate and finally test one round. Returns the line for the run log."""
    torch.set_num_threads(config["train"]["threads"])
    split = split_metadata(load_metadata(config), round_number, config["left_out"])  # also checks for leakage
    parts = {name: ClipSet(table, config, training=name == "train") for name, table in split.items()}

    start = time.perf_counter()
    chosen, history = fit_best_learning_rate(config, parts, seed)
    model = chosen["model"]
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
    torch.save({"weights": model.state_dict(), "config": config, "n_features": chosen["n_features"]},
               folder / "checkpoints" / f"{run_id}.pt")

    row = {"date": f"{now:%Y-%m-%d %H:%M:%S}", "run_id": run_id, "config": config["name"],
           "config_hash": config_hash(config), "model": config["model"]["name"], "seed": seed,
           "round": round_number, "test_signer": ROUNDS[round_number][0], "val_signer": ROUNDS[round_number][1],
           "n_train": len(parts["train"].targets), "n_val": len(parts["val"].targets),
           "n_test": len(parts["test"].targets), "parameters": count_parameters(model),
           "learning_rate": chosen["learning_rate"], "best_epoch": chosen["best_epoch"],
           "epochs_run": chosen["epochs_run"], "train_seconds": round(seconds, 1),
           "threads": config["train"]["threads"], "workers": workers}
    for name in ("train", "val", "test"):
        row.update({f"{name}_{metric}": round(value, 4) for metric, value in results[name].items()})
    return row


def already_done(config, seed, round_number):
    """True if the run log has this round with exactly the same settings."""
    path = Path(config["paths"]["results"]) / "runs.csv"
    if not path.exists():
        return False
    runs = pd.read_csv(path)
    return bool(((runs["config"] == config["name"]) & (runs["config_hash"] == config_hash(config))
                 & (runs["seed"] == seed) & (runs["round"] == round_number)).any())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", required=True, help="one or more experiment files")
    parser.add_argument("--rounds", type=int, nargs="+", default=list(ROUNDS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--results", help="write to another folder (for quick tests)")
    parser.add_argument("--workers", type=int, default=1, help="rounds trained at the same time")
    parser.add_argument("--resume", action="store_true", help="skip rounds that are already in the run log")
    args = parser.parse_args()
    tasks = []
    for path in args.config:
        config = load_config(path)
        if args.results:
            config["paths"]["results"] = args.results
        Path(config["paths"]["results"]).mkdir(parents=True, exist_ok=True)
        tasks += [(config, number, seed) for seed in args.seeds for number in args.rounds
                  if not (args.resume and already_done(config, seed, number))]
    print(f"{len(tasks)} rounds to train, {args.workers} at a time", flush=True)

    failed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(run_round, *task, args.workers): task for task in tasks}
        for i, job in enumerate(as_completed(jobs), 1):
            config, number, seed = jobs[job]
            if job.exception():
                failed += 1
                print(f"FAILED {config['name']} seed {seed} round {number}: {job.exception()!r}", flush=True)
                continue
            r = job.result()
            append_run(Path(config["paths"]["results"]) / "runs.csv", r)  # only this process writes the log
            print(f"[{i}/{len(tasks)}] {r['config']} seed {seed} round {number} test={r['test_signer']} "
                  f"lr {r['learning_rate']} best epoch {r['best_epoch']}/{r['epochs_run']} {r['train_seconds']}s | "
                  f"accuracy train {r['train_accuracy']:.3f} val {r['val_accuracy']:.3f} test {r['test_accuracy']:.3f} | "
                  f"macro F1 val {r['val_macro_f1']:.3f} test {r['test_macro_f1']:.3f}", flush=True)
    if failed:
        raise SystemExit(f"{failed} rounds failed. Run again with --resume to retry them.")


if __name__ == "__main__":
    main()
