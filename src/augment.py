"""Random changes to TRAINING clips, so the model sees more variety. Never used for testing."""
import numpy as np

from preprocess import HANDS, LEFT_SHOULDER, N_POSE, RIGHT_SHOULDER, shoulder_width

# MediaPipe pose landmarks that come in left/right pairs (the nose, 0, has no partner).
POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]


def augment_time(points, present, settings, rng):
    """Keep a random 80 to 100% of the clip, then drop up to 10% of the frames.

    Resampling to a fixed length afterwards turns this into small changes of speed.
    """
    length = len(points)
    keep = max(2, round(length * rng.uniform(settings["min_crop"], 1)))
    start = rng.integers(0, length - keep + 1)
    frames = np.arange(start, start + keep)
    n_drop = min(int(keep * rng.uniform(0, settings["max_drop"])), keep - 2)
    frames = np.sort(rng.choice(frames, keep - n_drop, replace=False))
    return points[frames], present[frames]


def flip_left_right(points, present):
    """Mirror the signer: negate x, then swap the left and right landmarks."""
    flipped = points.copy()
    flipped[:, :, 0] *= -1
    order = np.arange(points.shape[1])
    for left, right in POSE_PAIRS:
        order[[left, right]] = right, left
    order[HANDS[0]], order[HANDS[1]] = np.arange(54, 75), np.arange(33, 54)
    return flipped[:, order], present[:, ::-1]


def augment_space(points, present, settings, rng):
    """Rotate, scale and move the whole clip once, then add small noise to detected points."""
    if settings["flip"] and rng.random() < 0.5:
        points, present = flip_left_right(points, present)
    unit = shoulder_width(points)  # 1 when the clip is normalised
    centre = points[:, [LEFT_SHOULDER, RIGHT_SHOULDER], :2].mean(axis=(0, 1))
    angle = np.deg2rad(rng.uniform(-settings["rotation"], settings["rotation"]))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    scale = rng.uniform(1 - settings["scale"], 1 + settings["scale"])
    shift = rng.uniform(-settings["shift"], settings["shift"], size=2) * unit

    changed = points.copy()
    changed[:, :, :2] = (points[:, :, :2] - centre) @ rotation.T * scale + centre + shift
    changed[:, :, 2] *= scale
    # Missing points are NaN, and NaN plus noise is still NaN, so only detected points change.
    changed += rng.normal(0, settings["jitter"] * unit, size=points.shape)
    return changed, present
