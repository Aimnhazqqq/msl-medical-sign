"""Turn the raw keypoints of one clip into the numbers the models read.

This file is deterministic. Training, testing and the Flask app all use it:
    prepare_clip  -> clean and normalise the clip (any length)
    resample      -> 32 frames
    make_features -> one row of numbers per frame
Missing hand points stay NaN until make_features, so no step mistakes a 0 for a real position.
"""
import numpy as np

N_POSE = 33
HANDS = [slice(33, 54), slice(54, 75)]  # left hand, right hand
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12


def interpolate_short_gaps(hand, max_gap):
    """Fill gaps of at most max_gap frames that have a detected frame on both sides."""
    filled = hand.copy()
    seen = np.flatnonzero(~np.isnan(hand[:, 0, 0]))
    for before, after in zip(seen[:-1], seen[1:]):
        if 1 <= after - before - 1 <= max_gap:
            for t in range(before + 1, after):
                weight = (t - before) / (after - before)
                filled[t] = (1 - weight) * hand[before] + weight * hand[after]
    return filled


def fill_pose(pose):
    """Interpolate any missing pose frame. At the ends, repeat the nearest detected frame."""
    seen = np.flatnonzero(~np.isnan(pose[:, 0, 0]))
    if len(seen) == 0:
        raise ValueError("No pose was detected in any frame")
    if len(seen) == len(pose):
        return pose
    flat = pose.reshape(len(pose), -1)
    frames = np.arange(len(pose))
    columns = [np.interp(frames, seen, flat[seen, c]) for c in range(flat.shape[1])]
    return np.stack(columns, axis=1).reshape(pose.shape)


def shoulder_width(points):
    """Median distance between the shoulders in the x-y plane."""
    return np.median(np.linalg.norm(points[:, LEFT_SHOULDER, :2] - points[:, RIGHT_SHOULDER, :2], axis=1))


def normalise(points):
    """Put the middle of the shoulders at 0 and use the shoulder width as the unit."""
    origin = (points[:, LEFT_SHOULDER] + points[:, RIGHT_SHOULDER]) / 2
    moved = points.copy()
    moved[:, :N_POSE] -= origin[:, None]
    # MediaPipe measures the depth (z) of a hand from its own wrist, so only x and y are moved.
    moved[:, N_POSE:, :2] -= origin[:, None, :2]
    return moved / shoulder_width(points)


def prepare_clip(keypoints, width, height, settings):
    """Clean one raw clip (T, 75, 3). Returns the points and a presence flag per hand and frame."""
    points = keypoints.astype(np.float64)
    # MediaPipe divides x by the width and y by the height. Use the height as the unit for all axes
    # (z has about the same scale as x).
    points[:, :, [0, 2]] *= width / height
    points[:, :N_POSE] = fill_pose(points[:, :N_POSE])
    if settings["interpolate_gaps"]:
        for hand in HANDS:
            points[:, hand] = interpolate_short_gaps(points[:, hand], settings["max_gap"])
    present = np.stack([~np.isnan(points[:, hand.start, 0]) for hand in HANDS], axis=1)
    if settings["normalise"]:
        points = normalise(points)
    return points, present


def resample(points, present, n_frames):
    """Change the clip to n_frames. Linear for coordinates, nearest frame for the flags.

    If a hand is missing in one of the two neighbouring frames, the nearest frame is copied,
    so a real position is never mixed with a missing one.
    """
    position = np.linspace(0, len(points) - 1, n_frames)
    low, high = np.floor(position).astype(int), np.ceil(position).astype(int)
    nearest = np.rint(position).astype(int)
    weight = (position - low)[:, None, None]
    mixed = (1 - weight) * points[low] + weight * points[high]
    return np.where(np.isnan(mixed), points[nearest], mixed), present[nearest]


def make_features(points, present, settings):
    """Build the model input (frames, features). Missing points become 0 here."""
    first_point = N_POSE if settings["points"] == "hands_only" else 0
    axes = 3 if settings["use_z"] else 2
    used = points[:, first_point:, :axes].reshape(len(points), -1)
    parts = [np.nan_to_num(used)]
    if settings["use_velocity"]:
        # NaN minus anything is NaN, so the velocity is 0 if the point is missing in either frame.
        parts.append(np.nan_to_num(np.diff(used, axis=0, prepend=used[:1])))
    if settings["use_flags"]:
        parts.append(present)
    return np.concatenate(parts, axis=1).astype(np.float32)


def clip_to_features(keypoints, width, height, settings):
    """The complete path from raw keypoints to model input, without augmentation."""
    points, present = prepare_clip(keypoints, width, height, settings)
    points, present = resample(points, present, settings["frames"])
    return make_features(points, present, settings)
