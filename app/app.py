"""Flask prototype: upload a short .mp4 of one sign and get the 3 most likely signs.

The clip goes through exactly the same code as in training: MediaPipe extraction (src/extract_keypoints.py),
then preprocessing (src/preprocess.py), then the final model (app/model/final_model.pt).
This is an isolated-sign recognition demo for a course project, not a clinical tool.

Run from the project folder:  python app/app.py   then open http://127.0.0.1:5000
"""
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

from extract_keypoints import LEFT_HAND, RIGHT_HAND, extract_clip  # noqa: E402
from models import build_model  # noqa: E402
from preprocess import clip_to_features  # noqa: E402

MODEL_PATH = ROOT / "app" / "model" / "final_model.pt"
LANDMARKER_PATH = ROOT / "data" / "models" / "holistic_landmarker.task"
LABELS_PATH = ROOT / "data" / "labels.csv"
UPLOADS = ROOT / "app" / "uploads"
HAND_WARNING = 0.5  # warn if a hand is seen in fewer than half of the frames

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


MODEL, CONFIG = load_model(MODEL_PATH)
LABELS = pd.read_csv(LABELS_PATH).set_index("sign_number")
torch.set_num_threads(4)


def hand_share(keypoints):
    """Share of frames in which MediaPipe found at least one hand (before any gap filling)."""
    left = ~np.isnan(keypoints[:, LEFT_HAND, 0]).any(axis=1)
    right = ~np.isnan(keypoints[:, RIGHT_HAND, 0]).any(axis=1)
    return float((left | right).mean())


def recognise(video_path):
    """Extract keypoints, preprocess, run the model. Returns everything the result page shows."""
    keypoints, info = extract_clip(video_path, LANDMARKER_PATH)
    start = time.perf_counter()
    features = clip_to_features(keypoints, info["width"], info["height"], CONFIG["features"])
    with torch.no_grad():
        probabilities = torch.softmax(MODEL(torch.from_numpy(features)[None]), dim=1)[0].numpy()
    model_ms = 1000 * (time.perf_counter() - start)
    top = []
    for index in probabilities.argsort()[::-1][:3]:
        sign = CONFIG["sign_numbers"][index]
        top.append({"sign_number": sign, "malay": LABELS.loc[sign, "malay"],
                    "english": LABELS.loc[sign, "english"], "confidence": float(probabilities[index])})
    hands = hand_share(keypoints)
    return {"top": top, "extraction_seconds": info["extraction_seconds"], "model_ms": model_ms,
            "frames": info["frames"], "fps": info["fps"], "hand_share": hands,
            "pose_share": info["pose_share"], "warning": hands < HAND_WARNING}


@app.route("/", methods=["GET", "POST"])
def index():
    """Show the upload form; after an upload, also show the result."""
    if request.method == "GET":
        return render_template("index.html")
    upload = request.files.get("video")
    if upload is None or not upload.filename.lower().endswith(".mp4"):
        return render_template("index.html", error="Please choose an .mp4 file."), 400
    UPLOADS.mkdir(exist_ok=True)
    name = f"{uuid.uuid4().hex}.mp4"  # our own file name: never trust the uploaded one
    path = UPLOADS / name
    upload.save(path)
    try:
        result = recognise(path)
    except ValueError as problem:  # unreadable video or no frames
        path.unlink(missing_ok=True)
        return render_template("index.html", error=f"Could not read this video ({problem})."), 400
    return render_template("index.html", result=result, video=name, original=upload.filename)


@app.route("/uploads/<name>")
def uploaded(name):
    """Play back an uploaded clip."""
    return send_from_directory(UPLOADS, name)


if __name__ == "__main__":
    if not LANDMARKER_PATH.exists():
        sys.exit(f"MediaPipe model not found: {LANDMARKER_PATH}. See README.md for the download link.")
    app.run(host="127.0.0.1", port=5000, debug=False)
