"""Checks with known answers. Run: python tests/test_pipeline.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from augment import augment_space, augment_time, flip_left_right
from config import load_config
from dataset import ClipSet, load_metadata
from evaluate import confused_pairs
from metrics import compute_metrics
from models import build_model, count_parameters
from preprocess import clip_to_features, interpolate_short_gaps, make_features, prepare_clip, resample
from splits import ROUNDS, check_no_leakage, split_metadata

CONFIG = load_config(ROOT / "configs/subset_transformer_conv1d.yaml")
SETTINGS = CONFIG["features"]


def fake_clip(frames=40, seed=0):
    """A made-up clip. The left hand is missing in frames 10-12 (short) and 20-25 (long)."""
    rng = np.random.default_rng(seed)
    clip = rng.uniform(0.4, 0.6, size=(1, 75, 3)) + rng.normal(0, 0.01, size=(frames, 75, 3))
    clip[:, 11, :2], clip[:, 12, :2] = [0.6, 0.4], [0.4, 0.4]
    clip[10:13, 33:54] = np.nan
    clip[20:26, 33:54] = np.nan
    return clip


def test_gap_rules():
    hand = np.arange(12.0)[:, None, None] * np.ones((12, 21, 3))
    hand[[0, 3, 4, 5, 11]] = np.nan                   # first frame, gap of 3, last frame
    filled = interpolate_short_gaps(hand, 3)
    assert np.allclose(filled[3:6, 0, 0], [3, 4, 5])  # a straight line is restored exactly
    assert np.isnan(filled[[0, 11]]).all()            # no detected frame on both sides
    assert np.isnan(interpolate_short_gaps(hand, 2)[3:6]).all()


def test_presence_flags():
    _, present = prepare_clip(fake_clip(), 1920, 1080, SETTINGS)
    assert present[10:13, 0].all() and not present[20:26, 0].any() and present[:, 1].all()


def test_position_and_size_do_not_matter():
    clip = fake_clip()
    moved = clip * 0.7
    moved[:, :33] += [0.1, 0.2, 0.3]                  # pose: moved along x, y and z
    moved[:, 33:, :2] += [0.1, 0.2]                   # hands: z is measured from the wrist
    a, b = (clip_to_features(c, 1920, 1080, SETTINGS) for c in (clip, moved))
    assert np.allclose(a, b, atol=1e-4)


def test_resample_never_mixes_missing_points():
    points, present = prepare_clip(fake_clip(), 1920, 1080, SETTINGS)
    for length in (16, 32, 64):
        new_points, new_present = resample(points, present, length)
        assert new_points.shape == (length, 75, 3)
        assert (np.isnan(new_points[:, 33, 0]) == ~new_present[:, 0]).all()
        assert not np.isnan(new_points[:, 54:]).any()


def test_feature_sizes_and_velocity():
    points, present = resample(*prepare_clip(fake_clip(), 1920, 1080, SETTINGS), 32)
    size = lambda **changes: make_features(points, present, {**SETTINGS, **changes}).shape[1]
    assert size() == 227 and size(use_velocity=True) == 452 and size(use_flags=False) == 225
    assert size(points="hands_only") == 128 and size(use_z=False) == 152
    velocity = make_features(points, present, {**SETTINGS, "use_velocity": True})[:, 225:450].reshape(32, 75, 3)
    missing = ~present[:, 0]
    assert missing.any() and (velocity[0] == 0).all()
    assert (velocity[missing, 33:54] == 0).all() and (velocity[1:][missing[:-1], 33:54] == 0).all()


def test_augmentation():
    rng = np.random.default_rng(0)
    points, present = prepare_clip(fake_clip(), 1920, 1080, SETTINGS)
    for _ in range(50):
        p, f = augment_time(points, present, CONFIG["augment"], rng)
        assert 0.8 * 0.9 * 40 - 2 <= len(p) <= 40
        p, f = resample(p, f, 32)
        q, g = augment_space(p, f, CONFIG["augment"], rng)
        assert (np.isnan(p) == np.isnan(q)).all() and (f == g).all()
    twice = flip_left_right(*flip_left_right(points, present))
    assert np.allclose(twice[0], points, equal_nan=True) and (twice[1] == present).all()


def test_rounds_have_no_leakage():
    metadata = load_metadata(CONFIG)
    assert sorted(test for test, _ in ROUNDS.values()) == sorted(metadata["signer"].unique())
    for number in ROUNDS:
        parts = split_metadata(metadata, number)
        assert sum(len(p) for p in parts.values()) == len(metadata)
    parts["train"] = pd.concat([parts["train"], parts["test"]])
    try:
        check_no_leakage(parts)
    except AssertionError:
        return
    raise RuntimeError("Leakage was not detected")


def test_one_code_path_and_no_test_augmentation():
    table = load_metadata(CONFIG).head(3)
    inputs = ClipSet(table, CONFIG).make_inputs()
    for row, x in zip(table.itertuples(), inputs):
        raw = np.load(ROOT / "data/keypoints" / row.path.replace(".mp4", ".npy"))
        assert np.array_equal(x.numpy(), clip_to_features(raw, row.width, row.height, SETTINGS))
    try:
        ClipSet(table, CONFIG).make_inputs(np.random.default_rng(0))
    except AssertionError:
        return
    raise RuntimeError("A test clip could be augmented")


def test_models():
    for settings in (load_config(ROOT / "configs/subset_bilstm.yaml")["model"], CONFIG["model"],
                     {**CONFIG["model"], "stem": "linear"}):
        model = build_model(settings, 227, 32, 40)
        loss = model(torch.randn(4, 32, 227)).sum()
        loss.backward()
        assert all(p.grad is not None for p in model.parameters()) and count_parameters(model) < 1_000_000
        print(f"   {settings['name']} {settings.get('stem', '')}: {count_parameters(model):,} parameters (40 signs)")


def test_metrics():
    scores = np.eye(4)[[0, 0, 1, 2]]                  # class 3 is absent; one clip of class 1 is read as 0
    result = compute_metrics(scores, np.array([0, 1, 1, 2]), k=1)
    assert result["accuracy"] == 0.75 and np.isclose(result["macro_f1"], (2 / 3 + 2 / 3 + 1) / 3)
    pairs = confused_pairs(np.array([[5, 2, 0], [1, 4, 0], [0, 1, 6]]), ["a", "b", "c"])
    assert pairs.iloc[0].tolist() == ["a", "b", 2, 1, 3]


def test_app_track_record():
    """The app's track record must agree with the evaluation code's own most-confused pairs."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "app" / "app.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)  # loads the final model and the LOSO result tables
    pairs = pd.read_csv(ROOT / "results/tables/exp3h_exp3h_hands_only_flip_confused_pairs.csv")
    top = pairs.iloc[0]  # Hidung (11) and Lidah (12), 27 confusions
    first, second = demo.sign_number(top.sign_a), demo.sign_number(top.sign_b)
    assert (second, int(top.total)) in demo.TRACK_RECORD[first]["partners"]
    # A close call needs the confused sign in the top 3 with at least half the first answer's confidence.
    near = [{"sign_number": first, "confidence": 0.40}, {"sign_number": second, "confidence": 0.25}]
    far = [{"sign_number": first, "confidence": 0.90}, {"sign_number": second, "confidence": 0.05}]
    assert demo.confusion_hint(near)["partners"][0]["close"]
    assert not demo.confusion_hint(far)["partners"][0]["close"]


def test_not_sure_threshold_uses_validation_only():
    """The "not sure" threshold is chosen on validation signers, and the app uses the saved value."""
    from confidence_check import choose_threshold, load_predictions
    table = load_predictions(ROOT / "results")
    validation = table[table["part"] == "val"]
    saved = __import__("json").loads((ROOT / "results/tables/confidence_threshold.json").read_text())
    assert choose_threshold(validation) == saved["threshold"]
    try:
        choose_threshold(table[table["part"] == "test"])
    except ValueError:
        return
    raise RuntimeError("A threshold could be chosen on test clips")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name)
