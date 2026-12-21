"""Exp 2: seen signers. Train and test on the Kaggle split, where every signer is in both parts.

The Kaggle split (677 training clips, 160 test clips) is signer-dependent. To choose the learning
rate and the best epoch without looking at the test clips, 15% of the Kaggle training clips are kept
aside as a validation set (stratified by sign, the same clips for every model and seed).
The model settings are exactly those of the Exp 1 config that is given.

Usage: python src/seen_signers.py --config configs/exp1_bilstm.yaml configs/exp1_transformer_conv1d.yaml
                                  --seeds 0 1 2 --workers 6
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from config import config_hash, load_config
from dataset import ClipSet, load_metadata
from metrics import compute_metrics
from models import count_parameters
from parse_dataset import parse_name
from train import append_run, fit_best_learning_rate, predict, save_predictions

VALIDATION_SHARE = 0.15


def kaggle_parts(metadata, kaggle_dir):
    """Split the clips into train, validation and test following the Kaggle CSV files."""
    keys = {}
    for part in ("train", "test"):
        table = pd.read_csv(Path(kaggle_dir) / f"msl_medical_{part}_kaggle_fixed.csv", header=None,
                            names=["path", "label"])  # the files have no header row
        keys[part] = {parse_name(path) for path in table["path"]}
    key = list(zip(metadata["signer"], metadata["sign_number"], metadata["take"]))
    in_part = {part: [k in keys[part] for k in key] for part in keys}
    train, test = metadata[in_part["train"]], metadata[in_part["test"]]
    train, val = train_test_split(train, test_size=VALIDATION_SHARE, stratify=train["sign_number"],
                                  random_state=0)
    assert not set(train["path"]) & set(test["path"]), "A clip is in both Kaggle parts"
    assert not set(val["path"]) & (set(train["path"]) | set(test["path"])), "A validation clip is reused"
    return {"train": train, "val": val, "test": test}


def run_seen(config, seed, kaggle_dir, workers=1):
    """Train on the Kaggle training clips, pick the epoch on the held-out 15%, test on the Kaggle test clips."""
    torch.set_num_threads(config["train"]["threads"])
    split = kaggle_parts(load_metadata(config), kaggle_dir)
    parts = {name: ClipSet(table, config, training=name == "train") for name, table in split.items()}
    start = time.perf_counter()
    chosen, history = fit_best_learning_rate(config, parts, seed)
    seconds = time.perf_counter() - start
    model = chosen["model"]
    scores = {name: predict(model, part.make_inputs()) for name, part in parts.items()}
    results = {name: compute_metrics(scores[name].numpy(), parts[name].targets.numpy()) for name in parts}

    now = datetime.now()
    run_id = f"{now:%Y%m%d-%H%M%S}_{config['name']}_s{seed}_kaggle"
    folder = Path(config["paths"]["results"])
    for name in ("predictions", "history"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    save_predictions(folder / "predictions" / f"{run_id}.csv", parts, scores, config)
    pd.DataFrame(history).round(5).to_csv(folder / "history" / f"{run_id}.csv", index=False)
    row = {"date": f"{now:%Y-%m-%d %H:%M:%S}", "run_id": run_id, "config": config["name"],
           "config_hash": config_hash(config), "model": config["model"]["name"], "seed": seed,
           "round": 0, "test_signer": "Kaggle test (all 7)", "val_signer": "15% of Kaggle train (all 7)",
           "n_train": len(parts["train"].targets), "n_val": len(parts["val"].targets),
           "n_test": len(parts["test"].targets), "parameters": count_parameters(model),
           "learning_rate": chosen["learning_rate"], "best_epoch": chosen["best_epoch"],
           "epochs_run": chosen["epochs_run"], "train_seconds": round(seconds, 1),
           "threads": config["train"]["threads"], "workers": workers}
    for name in ("train", "val", "test"):
        row.update({f"{name}_{metric}": round(value, 4) for metric, value in results[name].items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", required=True, help="Exp 1 config files to reuse")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--kaggle-dir", default="data/raw", help="folder with the two Kaggle CSV files")
    parser.add_argument("--results", help="write to another folder (for quick tests)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, help="only for quick tests")
    args = parser.parse_args()
    tasks = []
    for path in args.config:
        config = load_config(path)
        config["name"] = config["name"].replace("exp1_", "exp2_seen_")
        if args.results:
            config["paths"]["results"] = args.results
        if args.epochs:
            config["train"]["epochs"] = args.epochs
        tasks += [(config, seed) for seed in args.seeds]
    log = Path(tasks[0][0]["paths"]["results"]) / "runs.csv"
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_seen, config, seed, args.kaggle_dir, args.workers): (config["name"], seed)
                   for config, seed in tasks}
        for future in as_completed(futures):
            row = future.result()
            append_run(log, row)  # only this process writes the log
            print(f"{row['config']} seed {row['seed']}: lr {row['learning_rate']}, best epoch "
                  f"{row['best_epoch']}, test accuracy {row['test_accuracy']}, macro F1 {row['test_macro_f1']}",
                  flush=True)


if __name__ == "__main__":
    main()
