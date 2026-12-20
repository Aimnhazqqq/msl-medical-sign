"""Check the extracted keypoints and summarise them per signer and per sign.

Writes CSV and Markdown tables to <results>/tables. No training and no model is involved.

Usage: python src/extraction_stats.py --data data --results results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_WRIST, RIGHT_WRIST = 11, 12, 15, 16  # pose landmarks
LEFT_HAND, RIGHT_HAND = slice(33, 54), slice(54, 75)


def wrist_spread(points, wrist, scale):
    """How far one wrist moves around its average position, in shoulder widths."""
    return np.linalg.norm(np.nanstd(points[:, wrist], axis=0)) / scale


def clip_stats(row, keypoint_dir):
    """Measure one clip and check that its file agrees with the log."""
    keypoints = np.load(keypoint_dir / Path(row.path).with_suffix(".npy").name)
    if keypoints.shape != (row.frames, 75, 3):
        raise ValueError(f"{row.path}: shape {keypoints.shape}, log says {row.frames} frames")
    left = ~np.isnan(keypoints[:, LEFT_HAND, 0]).any(axis=1)
    right = ~np.isnan(keypoints[:, RIGHT_HAND, 0]).any(axis=1)
    points = keypoints[:, :, :2] * [row.width / row.height, 1]  # same unit for x and y
    scale = np.nanmedian(np.linalg.norm(points[:, LEFT_SHOULDER] - points[:, RIGHT_SHOULDER], axis=1))
    left_move = wrist_spread(points, LEFT_WRIST, scale)
    right_move = wrist_spread(points, RIGHT_WRIST, scale)
    return {"path": row.path, "seconds": row.frames / row.fps,
            "left_missing": 1 - left.mean(), "right_missing": 1 - right.mean(),
            "both_missing": (~left & ~right).mean(), "no_hand_clip": not (left | right).any(),
            "pose_missing": 1 - row.pose_share,
            "moving_hand_missing": 1 - (left if left_move > right_move else right).mean(),
            "left_moves_more": left_move > right_move,
            "left_move": left_move, "right_move": right_move}


def summarise(clips, column):
    """Average the clip measurements for every value of column (signer or sign)."""
    groups = clips.groupby(column, sort=False)
    table = groups.agg(clips=("path", "size"), median_seconds=("seconds", "median"),
                       left_missing=("left_missing", "mean"), right_missing=("right_missing", "mean"),
                       both_missing=("both_missing", "mean"),
                       moving_hand_missing=("moving_hand_missing", "mean"),
                       no_hand_clips=("no_hand_clip", "sum"), pose_missing=("pose_missing", "mean"),
                       left_moves_more=("left_moves_more", "mean"))
    return table.round(3).reset_index()


def save_table(table, path):
    """Save a table as CSV and as Markdown."""
    table.to_csv(path.with_suffix(".csv"), index=False)
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    tables = args.results / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(args.data / "metadata.csv")
    log = pd.read_csv(args.data / "extraction_log.csv")
    if sorted(log["path"]) != sorted(metadata["path"]):
        raise ValueError("The extraction log and the metadata do not list the same clips")
    merged = metadata.merge(log, on="path")
    stats = pd.DataFrame([clip_stats(row, args.data / "keypoints") for row in merged.itertuples()])
    clips = metadata.merge(stats, on="path").merge(
        pd.read_csv(args.data / "labels.csv")[["sign_number", "malay", "english"]], on="sign_number")

    save_table(clips.round(4), tables / "extraction_per_clip")
    per_signer = summarise(clips, "signer")
    save_table(per_signer, tables / "extraction_per_signer")
    per_sign = summarise(clips.sort_values("sign_number"), ["sign_number", "malay"])
    save_table(per_sign, tables / "extraction_per_sign")

    print(f"{len(clips)} clips checked, {int(log['frames'].sum())} frames")
    print(f"Clips with no hand in any frame: {int(clips['no_hand_clip'].sum())}")
    print(f"Clips with no pose in any frame: {int((clips['pose_missing'] == 1).sum())}, "
          f"with some missing pose: {int((clips['pose_missing'] > 0).sum())}")
    print(per_signer.to_string(index=False))
    print(per_sign.sort_values("moving_hand_missing", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
