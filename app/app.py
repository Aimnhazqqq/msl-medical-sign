"""Flask prototype: upload a short .mp4 of one sign and get the 3 most likely signs.

The clip goes through exactly the same code as in training: MediaPipe extraction (src/extract_keypoints.py),
then preprocessing (src/preprocess.py), then the final model (app/model/final_model.pt).
This is an isolated-sign recognition demo for a course project, not a clinical tool.

Besides the top 3 signs, the result page shows three things that come from the project's own work:
  - a track record: how well each sign was recognised on unseen signers in the LOSO tests of the final
    setup, and which signs it was most often confused with (read from results/tables/);
  - a keypoint view: the landmarks MediaPipe found, drawn over the clip, and a timeline of the frames
    in which each hand was found;
  - a consultation list: the user confirms the right sign, and the page collects the confirmed signs
    for the health worker. The list is kept in the browser only; nothing about it is stored on the server;
  - a "not sure" message when the top sign's probability is below a threshold that was chosen on the
    validation signers of the LOSO runs (src/confidence_check.py, results/tables/confidence_threshold.json).

Run from the project folder:  python app/app.py   then open http://127.0.0.1:5000
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flask import Flask, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # use the same code as training

from extract_keypoints import LEFT_HAND, POSE, RIGHT_HAND, extract_clip  # noqa: E402
from models import build_model  # noqa: E402
from preprocess import clip_to_features  # noqa: E402

MODEL_PATH = ROOT / "app" / "model" / "final_model.pt"
LANDMARKER_PATH = ROOT / "data" / "models" / "holistic_landmarker.task"
LABELS_PATH = ROOT / "data" / "labels.csv"
# LOSO test results of the final setup (hands only + mirroring), pooled over 7 unseen signers x 3 seeds
CONFUSION_PATH = ROOT / "results" / "tables" / "exp3h_exp3h_hands_only_flip_confusion.csv"
PER_SIGN_PATH = ROOT / "results" / "tables" / "exp3h_exp3h_hands_only_flip_per_sign.csv"
# "Not sure" threshold, chosen on the validation signers by src/confidence_check.py
THRESHOLD_PATH = ROOT / "results" / "tables" / "confidence_threshold.json"
UPLOADS = ROOT / "app" / "uploads"
HAND_WARNING = 0.5  # warn if a hand is seen in fewer than half of the frames
PARTNERS = 2  # how many often-confused signs to show for the first answer
CLOSE_CALL = 0.5  # a confused sign with at least half the first answer's confidence is a close call

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB is far more than a few seconds of video


def load_model(path):
    """Load the final model and the settings it was trained with."""
    saved = torch.load(path, map_location="cpu")
    config = saved["config"]
    model = build_model(config["model"], saved["n_features"], config["features"]["frames"],
                        len(config["sign_numbers"]))
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, config


def sign_number(label):
    """Turn a result-table label such as 'Hidung (11)' into the sign number 11."""
    return int(label.rsplit("(", 1)[1].rstrip(")"))


def load_track_record(confusion_path, per_sign_path, partners=PARTNERS):
    """Per-sign F1 and the most-confused other signs, from the LOSO tests of the final setup.

    These numbers come from testing on people the model had never seen, so they tell the user how far
    to trust each answer. They are only displayed; they never change the prediction.
    Returns {sign_number: {"f1", "weak", "partners"}} and the average F1 over the 40 signs.
    """
    confusion = pd.read_csv(confusion_path, index_col=0)
    confusion = confusion.loc[:, confusion.index]  # rows = true sign, columns = predicted sign, same order
    numbers = [sign_number(label) for label in confusion.index]
    counts = confusion.to_numpy()
    mixed_up = counts + counts.T  # confusions in either direction
    np.fill_diagonal(mixed_up, 0)
    f1 = {sign_number(row.sign): float(row.f1) for row in pd.read_csv(per_sign_path).itertuples()}
    average = float(np.mean(list(f1.values())))
    record = {}
    for i, sign in enumerate(numbers):
        closest = np.argsort(mixed_up[i])[::-1][:partners]
        record[sign] = {"f1": f1[sign], "weak": f1[sign] < average,
                        "partners": [(numbers[j], int(mixed_up[i, j])) for j in closest if mixed_up[i, j] > 0]}
    return record, average


MODEL, CONFIG = load_model(MODEL_PATH)
LABELS = pd.read_csv(LABELS_PATH).set_index("sign_number")
TRACK_RECORD, AVERAGE_F1 = load_track_record(CONFUSION_PATH, PER_SIGN_PATH)
CONFIDENCE = json.loads(THRESHOLD_PATH.read_text())  # threshold and what it did on the unseen test signers
SIGN_LIST = [{"sign_number": int(n), "malay": row.malay, "english": row.english}
             for n, row in LABELS.loc[CONFIG["sign_numbers"]].iterrows()]  # for the "none of these" menu
torch.set_num_threads(4)


def names(sign):
    """Sign number with its Malay and English names."""
    return {"sign_number": int(sign), "malay": LABELS.loc[sign, "malay"], "english": LABELS.loc[sign, "english"]}


def hand_share(keypoints):
    """Share of frames in which MediaPipe found at least one hand (before any gap filling)."""
    left = ~np.isnan(keypoints[:, LEFT_HAND, 0]).any(axis=1)
    right = ~np.isnan(keypoints[:, RIGHT_HAND, 0]).any(axis=1)
    return float((left | right).mean())


def confusion_hint(top):
    """Which signs the first answer was most often confused with on unseen signers.

    A confused sign is marked as a close call when it is also in the top 3 with at least half the
    confidence of the first answer: the model is then torn between two signs it is known to mix up,
    so the user should check both. A partner far behind (for example 1% against 95%) is not marked.
    """
    confidence = {sign["sign_number"]: sign["confidence"] for sign in top}
    first = top[0]
    record = TRACK_RECORD[first["sign_number"]]
    partners = [{**names(sign), "times": times,
                 "close": confidence.get(sign, 0.0) >= CLOSE_CALL * first["confidence"]}
                for sign, times in record["partners"]]
    return {"weak": record["weak"], "f1": record["f1"], "partners": partners}


def keypoints_for_display(keypoints, decimals=3):
    """x and y of every landmark in every frame, for drawing over the clip.

    Coordinates are MediaPipe's: 0 to 1 across the picture's width and height. A part that was not
    detected in a frame is None, so the page can show exactly where the hands were missed.
    """
    frames = []
    for frame in keypoints:
        parts = {}
        for key, part in (("pose", POSE), ("left", LEFT_HAND), ("right", RIGHT_HAND)):
            points = frame[part, :2]
            parts[key] = None if np.isnan(points).any() else np.round(points, decimals).tolist()
        frames.append(parts)
    return frames


def recognise(video_path):
    """Extract keypoints, preprocess, run the model. Returns everything the result page shows."""
    keypoints, info = extract_clip(video_path, LANDMARKER_PATH)
    start = time.perf_counter()
    features = clip_to_features(keypoints, info["width"], info["height"], CONFIG["features"])
    with torch.no_grad():
        probabilities = torch.softmax(MODEL(torch.from_numpy(features)[None]), dim=1)[0].numpy()
    model_ms = 1000 * (time.perf_counter() - start)
    top = []
    for rank, index in enumerate(probabilities.argsort()[::-1][:3], start=1):
        sign = CONFIG["sign_numbers"][index]
        record = TRACK_RECORD[sign]
        top.append({**names(sign), "rank": rank, "confidence": float(probabilities[index]),
                    "f1": record["f1"], "weak": record["weak"]})
    hands = hand_share(keypoints)
    return {"top": top, "hint": confusion_hint(top), "extraction_seconds": info["extraction_seconds"],
            "model_ms": model_ms, "frames": info["frames"], "fps": info["fps"], "hand_share": hands,
            "left_share": info["left_hand_share"], "right_share": info["right_hand_share"],
            "pose_share": info["pose_share"], "warning": hands < HAND_WARNING,
            "not_sure": top[0]["confidence"] < CONFIDENCE["threshold"],
            "keypoints": keypoints_for_display(keypoints)}


def page(status=200, **values):
    """Render the page; the sign list and the average F1 are needed in every view."""
    return render_template("index.html", signs=SIGN_LIST, average_f1=AVERAGE_F1,
                           confidence=CONFIDENCE, **values), status


@app.route("/", methods=["GET", "POST"])
def index():
    """Show the upload form; after an upload, also show the result."""
    if request.method == "GET":
        return page()
    upload = request.files.get("video")
    if upload is None or not upload.filename.lower().endswith(".mp4"):
        return page(400, error="Please choose an .mp4 file.")
    UPLOADS.mkdir(exist_ok=True)
    name = f"{uuid.uuid4().hex}.mp4"  # our own file name: never trust the uploaded one
    path = UPLOADS / name
    upload.save(path)
    try:
        result = recognise(path)
    except ValueError as problem:  # unreadable video or no frames
        path.unlink(missing_ok=True)
        return page(400, error=f"Could not read this video ({problem}).")
    return page(result=result, video=name, original=upload.filename)


@app.route("/uploads/<name>")
def uploaded(name):
    """Play back an uploaded clip."""
    return send_from_directory(UPLOADS, name)


if __name__ == "__main__":
    if not LANDMARKER_PATH.exists():
        sys.exit(f"MediaPipe model not found: {LANDMARKER_PATH}. See README.md for the download link.")
    port = int(os.environ.get("PORT", 5000))  # another port can be chosen if 5000 is already in use
    app.run(host="127.0.0.1", port=port, debug=False)
