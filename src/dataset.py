"""Load clips and turn them into batches."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from augment import augment_space, augment_time
from preprocess import make_features, prepare_clip, resample


def load_metadata(config):
    """Read the clip list for the chosen signs and add the class index used by the model."""
    table = pd.read_csv(config["paths"]["metadata"]).merge(
        pd.read_csv(config["paths"]["extraction_log"])[["path", "width", "height"]], on="path", validate="1:1")
    table = table[table["sign_number"].isin(config["sign_numbers"])]
    classes = {sign: i for i, sign in enumerate(config["sign_numbers"])}
    return table.assign(target=table["sign_number"].map(classes)).reset_index(drop=True)


class ClipSet:
    """The clips of one part of a round, cleaned once and kept in memory."""

    def __init__(self, table, config, training=False):
        self.features, self.augment, self.training = config["features"], config["augment"], training
        folder = Path(config["paths"]["keypoints"])
        clips, kept = [], []
        for row in table.itertuples():
            raw = np.load(folder / Path(row.path).with_suffix(".npy").name)
            points, present = prepare_clip(raw, row.width, row.height, self.features)
            # Clips without any detected hand are left out of training only.
            if training and not present.any():
                print(f"Left out of training (no hand detected): {row.path}")
                continue
            clips.append((points, present))
            kept.append(row.Index)
        self.clips, self.table = clips, table.loc[kept]
        self.targets = torch.tensor(self.table["target"].to_numpy())

    def make_inputs(self, rng=None):
        """Model inputs for all clips. With rng (training only), every clip is changed at random."""
        assert rng is None or self.training, "Only training clips may be augmented"
        inputs = []
        for points, present in self.clips:
            if rng is not None:
                points, present = augment_time(points, present, self.augment, rng)
            points, present = resample(points, present, self.features["frames"])
            if rng is not None:
                points, present = augment_space(points, present, self.augment, rng)
            inputs.append(make_features(points, present, self.features))
        return torch.from_numpy(np.stack(inputs))
