# MSL Medical sign recognition (CSC649, group 5C-05)

An **isolated-sign recognition benchmark** on the MSL Medical dataset: 40 word-level Malaysian Sign
Language (BIM) medical signs, 7 signers, 837 videos. The models read MediaPipe Holistic keypoints
(body and both hands), and every model is tested on a person it never saw in training
(leave-one-signer-out, LOSO). This is a course project, not a clinical tool.

- Course: CSC649 Special Topics in Computer Science, UiTM. Lecturer: Dr Zaaba Ahmad.
- Results and what we learned: [`results/SUMMARY.md`](results/SUMMARY.md)
- Every design decision, with reasons and alternatives: [`docs/decisions.md`](docs/decisions.md)
- Project rules: [`CLAUDE.md`](CLAUDE.md). Full brief: `CSC649_MSL_Project_Brief.md`

## Main results (test macro F1 on unseen signers, mean ± SD over the 7 signers, 3 seeds)

| Model | Macro F1 |
|---|---|
| BiLSTM (baseline) | 0.380 ± 0.072 |
| Transformer, linear stem | 0.483 ± 0.153 |
| Transformer, conv1d stem (proposed) | 0.462 ± 0.085 |
| **Conv1d Transformer, hands only + mirroring (final model)** | **0.635 ± 0.082** |

The same models score about 0.84 when the test signers are also in training (Kaggle split, Exp 2).
Chance is 0.025.

## Setup (Windows, Python 3.10 or newer; tested with 3.14)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The MediaPipe model file (13.7 MB) goes in `data/models/`:

```powershell
New-Item -ItemType Directory -Force data/models
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task -OutFile data/models/holistic_landmarker.task
```

## Run the demo (Phase 4)

The trained final model is in the repository (`app/model/final_model.pt`), so the demo needs only the
setup above, not the dataset.

```powershell
.venv\Scripts\python.exe app/app.py
```

Open http://127.0.0.1:5000, upload a short `.mp4` of one sign, and the page shows:
- the clip, with the keypoints MediaPipe found drawn over it and a timeline of the frames with each hand
- the 3 most likely signs in Malay and English, with confidence bars and each sign's F1 on unseen signers
- a track record for the first answer: its F1 in the LOSO tests, the signs it was most often confused with,
  and a prompt to check with the patient when one of those signs is also a likely answer
- a consultation list of the signs the user confirms, with a summary to copy or print (kept in the
  browser only; nothing is stored on the server)
- the time for MediaPipe extraction and for the model, shown separately
- a warning if hands were found in fewer than 50% of the frames
- a "not sure" message when the top sign is less than 45% likely; the threshold was chosen on the
  validation signers by `src/confidence_check.py` and is read from `results/tables/confidence_threshold.json`

The track record is read at start-up from `results/tables/exp3h_exp3h_hands_only_flip_confusion.csv`
and `..._per_sign.csv` (the final setup's LOSO results). If port 5000 is busy, set another one first,
for example `$env:PORT = "5050"` in PowerShell.

Expect about 5 to 10 seconds per clip on a laptop CPU; almost all of it is MediaPipe.

## Reproduce the experiments

All paths come from `configs/base.yaml` or the command line. Each experiment is one YAML file in
`configs/`, which lists only what it changes. Every run is appended to `results/runs.csv`.

```powershell
# Phase 1: data (6.1 GB download, about 1 hour of keypoint extraction)
.venv\Scripts\python.exe src/download_dataset.py --out data/raw
.venv\Scripts\python.exe src/parse_dataset.py --raw data/raw --data data --results results
.venv\Scripts\python.exe src/extract_keypoints.py --raw data/raw --data data --model data/models/holistic_landmarker.task --workers 2
.venv\Scripts\python.exe src/extraction_stats.py --data data --results results
.venv\Scripts\python.exe src/splits.py --metadata data/metadata.csv --labels data/labels.csv --results results

# Tests
.venv\Scripts\python.exe tests/test_pipeline.py

# Exp 1: three models, 7 LOSO rounds, 3 seeds (about 2 hours with 6 workers)
.venv\Scripts\python.exe src/train.py --config configs/exp1_bilstm.yaml configs/exp1_transformer_linear.yaml configs/exp1_transformer_conv1d.yaml --seeds 0 1 2 --workers 6 --resume
.venv\Scripts\python.exe src/evaluate.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d --out exp1
.venv\Scripts\python.exe src/stats.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d --out exp1
.venv\Scripts\python.exe src/error_analysis.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d --out exp1
.venv\Scripts\python.exe src/figures.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d --out exp1

# Exp 2: seen signers (Kaggle split) against unseen signers
.venv\Scripts\python.exe src/seen_signers.py --config configs/exp1_bilstm.yaml configs/exp1_transformer_conv1d.yaml --seeds 0 1 2 --workers 6
.venv\Scripts\python.exe src/seen_vs_unseen.py --models bilstm transformer_conv1d --out exp2

# Exp 3: ablations (seed 0) and the family check
.venv\Scripts\python.exe src/train.py --config configs/exp3a_no_normalise.yaml configs/exp3b_no_augment.yaml configs/exp3c_hands_only.yaml configs/exp3d_velocity.yaml configs/exp3e_zero_fill.yaml configs/exp3f_flip.yaml configs/exp3h_hands_only_flip.yaml --seeds 0 --workers 6 --resume
.venv\Scripts\python.exe src/ablation.py --ablations exp3a_no_normalise exp3b_no_augment exp3c_hands_only exp3d_velocity exp3e_zero_fill exp3f_flip --out exp3
.venv\Scripts\python.exe src/train.py --config configs/family_r6_no_sue_mum.yaml --rounds 6 --seeds 0 1 2 --workers 3 --resume
.venv\Scripts\python.exe src/train.py --config configs/family_r7_no_sue.yaml --rounds 7 --seeds 0 1 2 --workers 3 --resume
.venv\Scripts\python.exe src/ablation.py --family family_r6_no_sue_mum family_r7_no_sue --out family

# Exp 4: size and speed (run with nothing else on the computer)
.venv\Scripts\python.exe src/efficiency.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d exp3h_hands_only_flip --raw data/raw --threads 4

# Phase 4: final model on all 7 signers
.venv\Scripts\python.exe src/train_final.py --config configs/exp3h_hands_only_flip.yaml --out app/model/final_model.pt
```

## Repository layout

```text
configs/     one YAML file per experiment; base.yaml holds the shared settings
src/         the pipeline (parse, extract, preprocess, augment, splits, models, train, evaluate, ...)
tests/       checks for gap filling, normalisation, leakage and one shared preprocessing path
results/     runs.csv (every run), tables/, figures/, predictions/, history/, SUMMARY.md
app/         Flask prototype and the final model
docs/        decisions.md
data/        not in git, except labels.csv (sign names); created by the Phase 1 scripts
```

## Dataset

MSL Medical by arkuuu21 on Kaggle (CC0): https://www.kaggle.com/datasets/arkuuu21/msl-medical.
Only the 40 word-level signs are used; the 10 sentence clips are left out.
