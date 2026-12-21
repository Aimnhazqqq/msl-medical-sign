"""Exp 4: size and speed on the CPU. Run it with nothing else running on the computer.

Usage: python src/efficiency.py --configs exp1_bilstm exp1_transformer_conv1d --raw data/raw
"""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import load_config
from dataset import load_metadata
from evaluate import latest_runs
from extract_keypoints import extract_clip
from extraction_stats import save_table
from models import build_model, count_parameters
from preprocess import clip_to_features
from train import run_round


def median_ms(function, warm_up=20, repeats=100):
    """Median time of one call in milliseconds, after some calls that are not counted."""
    times = []
    for i in range(warm_up + repeats):
        start = time.perf_counter()
        function()
        if i >= warm_up:
            times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def measure_model(name, runs, results, threads):
    """Parameters, file size, time per clip and training time of one model."""
    run = latest_runs(runs, name).iloc[0]
    path = results / "checkpoints" / f"{run['run_id']}.pt"
    saved = torch.load(path)
    config = saved["config"]
    model = build_model(config["model"], saved["n_features"], config["features"]["frames"], len(config["sign_numbers"]))
    model.load_state_dict(saved["weights"])
    model.eval()
    clip = load_metadata(config).iloc[0]
    raw = np.load(Path(config["paths"]["keypoints"]) / Path(clip["path"]).with_suffix(".npy").name)
    prepare = lambda: clip_to_features(raw, clip["width"], clip["height"], config["features"])
    batch = torch.from_numpy(prepare())[None]
    torch.set_num_threads(threads)
    with torch.no_grad():
        model_ms = median_ms(lambda: model(batch))
    with tempfile.TemporaryDirectory() as folder:  # train round 1 once, alone; not added to the run log
        config["paths"]["results"], config["train"]["threads"] = folder, threads
        trained = run_round(config, 1, 0)
    return {"config": name, "parameters": count_parameters(model), "file_mb": round(path.stat().st_size / 1e6, 2),
            "preprocess_ms": round(median_ms(prepare), 2), "model_ms": round(model_ms, 2), "threads": threads,
            "train_seconds_round_1": trained["train_seconds"],
            "learning_rates_tried": len(config["train"]["learning_rate"]) if isinstance(config["train"]["learning_rate"], list) else 1,
            "epochs_round_1": trained["epochs_run"]}


def measure_extraction(raw_dir, model_path, clips_per_signer=2):
    """MediaPipe time per clip, one clip at a time, for a few clips of every signer."""
    metadata = pd.read_csv("data/metadata.csv")
    sample = metadata.groupby("signer").sample(clips_per_signer, random_state=0)
    infos = [extract_clip(raw_dir / path, model_path)[1] for path in sample["path"]]
    table = pd.DataFrame(infos)
    return pd.DataFrame([{"clips": len(table), "median_seconds_per_clip": round(table["extraction_seconds"].median(), 2),
                          "ms_per_frame": round(1000 * table["extraction_seconds"].sum() / table["frames"].sum(), 1)}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--landmarker", type=Path, default=Path("data/models/holistic_landmarker.task"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    runs = pd.read_csv(args.results / "runs.csv")
    rows = []
    for name in args.configs:
        rows.append(measure_model(name, runs, args.results, args.threads))
        print(rows[-1], flush=True)
    models = pd.DataFrame(rows)
    extraction = measure_extraction(args.raw, args.landmarker)
    save_table(models, args.results / "tables" / "exp4_models")
    save_table(extraction, args.results / "tables" / "exp4_extraction")
    print(models.to_string(index=False), "\n", extraction.to_string(index=False))


if __name__ == "__main__":
    main()
