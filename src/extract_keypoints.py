"""Run MediaPipe Holistic on every clip once and save the raw keypoints.

Each clip becomes data/keypoints/<clip>.npy with shape (T, 75, 3): T frames, 75 landmarks
(pose 0-32, left hand 33-53, right hand 54-74) and x, y, z. Parts that were not detected are NaN.
Frame size, fps, detection rates and time go to data/extraction_log.csv.
The script is resumable: clips that are already saved and logged are skipped.

Usage: python src/extract_keypoints.py --raw data/raw --data data --model data/models/holistic_landmarker.task
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

POSE = slice(0, 33)
LEFT_HAND = slice(33, 54)
RIGHT_HAND = slice(54, 75)
N_POINTS = 75
LOG_COLUMNS = ["path", "frames", "fps", "width", "height", "left_hand_share",
               "right_hand_share", "pose_share", "extraction_seconds", "workers"]


def fill_part(frame_points, part, landmarks):
    """Copy detected landmarks into one part of the frame. Leave NaN if there are none."""
    if landmarks:
        frame_points[part] = [(p.x, p.y, p.z) for p in landmarks]


def extract_clip(video_path, model_path):
    """Return the raw keypoints (T, 75, 3) of one video and a dict of clip information.

    A new landmarker is made for every clip, so tracking never carries over between videos.
    """
    start = time.perf_counter()
    video = cv2.VideoCapture(str(video_path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or fps <= 0:
        raise ValueError(f"Cannot read video: {video_path}")
    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO)
    frames = []
    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, image = video.read()
            if not ok:
                break
            height, width = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                round(len(frames) * 1000 / fps))
            points = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
            fill_part(points, POSE, result.pose_landmarks)
            fill_part(points, LEFT_HAND, result.left_hand_landmarks)
            fill_part(points, RIGHT_HAND, result.right_hand_landmarks)
            frames.append(points)
    video.release()
    if not frames:
        raise ValueError(f"No frames in video: {video_path}")
    keypoints = np.stack(frames)
    info = {"frames": len(frames), "fps": round(fps, 3), "width": width, "height": height,
            "left_hand_share": detected_share(keypoints, LEFT_HAND),
            "right_hand_share": detected_share(keypoints, RIGHT_HAND),
            "pose_share": detected_share(keypoints, POSE),
            "extraction_seconds": round(time.perf_counter() - start, 3)}
    return keypoints, info


def detected_share(keypoints, part):
    """Share of frames in which this part was detected."""
    return round(float((~np.isnan(keypoints[:, part, 0]).any(axis=1)).mean()), 4)


def process_clip(video_path, model_path, out_path):
    """Extract one clip and save it. The temporary file prevents half-written results."""
    keypoints, info = extract_clip(video_path, model_path)
    temporary = out_path.with_suffix(".tmp")
    with open(temporary, "wb") as f:
        np.save(f, keypoints)
    temporary.replace(out_path)
    return info


def read_done(log_path, keypoint_dir):
    """Return the clips that are both in the log and saved on disk."""
    if not log_path.exists():
        return set()
    logged = pd.read_csv(log_path)["path"]
    return {p for p in logged if (keypoint_dir / Path(p).with_suffix(".npy").name).exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="folder with the videos")
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder for the outputs")
    parser.add_argument("--metadata", type=Path, help="default: <data>/metadata.csv")
    parser.add_argument("--model", type=Path, required=True, help="holistic_landmarker.task file")
    parser.add_argument("--workers", type=int, default=1, help="clips processed at once")
    parser.add_argument("--clips", nargs="*", help="only these file names (for a quick test)")
    args = parser.parse_args()

    keypoint_dir = args.data / "keypoints"
    keypoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.data / "extraction_log.csv"
    clips = args.clips or pd.read_csv(args.metadata or args.data / "metadata.csv")["path"].tolist()
    done = read_done(log_path, keypoint_dir)
    todo = [c for c in clips if c not in done]
    print(f"{len(clips)} clips, {len(clips) - len(todo)} already done, {len(todo)} to do", flush=True)

    new_log, failed = not log_path.exists(), []
    with open(log_path, "a", newline="") as f, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(f, LOG_COLUMNS)
        if new_log:
            writer.writeheader()
        jobs = {pool.submit(process_clip, args.raw / c, args.model,
                            keypoint_dir / Path(c).with_suffix(".npy").name): c for c in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            clip = jobs[job]
            if job.exception():
                failed.append(clip)
                print("FAILED", clip, job.exception(), flush=True)
                continue
            writer.writerow({"path": clip, **job.result(), "workers": args.workers})
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} clips failed: {failed}")


if __name__ == "__main__":
    main()
