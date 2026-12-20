# CLAUDE.md: MSL Medical sign recognition (CSC649, group 5C-05)

Instructions for Claude Code. Read this file at the start of every session.

Full background is in `docs/CSC649_MSL_Project_Brief.md`, including the lecturer's requirements word for word. Where the two files disagree, **this file wins**. It is newer: it includes decisions made after an external review on 21 December 2026.

---

## 1. What we are building

An **isolated-sign recognition benchmark** on the MSL Medical dataset: 40 word-level Malaysian Sign Language (BIM) medical signs, 7 signers, 835 videos.

- **Input:** MediaPipe Holistic keypoints (body and both hands).
- **Main test:** leave-one-signer-out (LOSO). The model is always tested on a person it never saw in training.
- **Models compared:**
  - a keypoint BiLSTM (baseline)
  - a plain keypoint Transformer
  - a keypoint Transformer with a 1D-CNN stem (the proposed hybrid)
- **Also:** ablation experiments, efficiency measurements, a targeted error analysis, and a small Flask demo.

This is a university course project (CSC649 Special Topics in Computer Science, UiTM; lecturer Dr Zaaba Ahmad). The lecturer grades thinking more than accuracy: justified decisions, meaningful comparisons, honest analysis and negative results with explanations. The students must be able to explain every line of code.

---

## 2. Non-negotiable rules (from the lecturer's review)

1. **Keep the scope small.** Build the keypoint BiLSTM and the keypoint Transformers only. The raw-video CNN–LSTM is stretch work: do not start it unless the user asks.
2. **Start with a subset** of signs that every signer recorded. Expand to all 40 signs only after the pipeline works end to end.
3. **Use LOSO with a separate validation signer.** The test signer is never used for training, early stopping, choosing settings or fitting any statistic.
4. **Report clip counts per sign for every round**, and document how missing keypoints and absent classes are handled.
5. **Augment training clips only.**
6. **Report macro F1 for each held-out signer**, the mean and the spread, and examples of confused similar signs.
7. **Describe results as an isolated-sign recognition benchmark on this dataset**, never as a clinical tool.
8. **A working prototype is a required deliverable.** Build it last, but protect time for it (Phase 4).

---

## 3. Dataset facts (verify each on first run; do not assume)

- **Kaggle:** https://www.kaggle.com/datasets/arkuuu21/msl-medical (CC0, 2023).
  - Paths seen in a public notebook: `/kaggle/input/msl-medical/msl_medical_train_kaggle_fixed.csv` (676 rows), `/kaggle/input/msl-medical/msl_medical_test_kaggle_fixed.csv` (159 rows), and videos at `/kaggle/input/msl-medical/dataset_2/dataset_2/*.mp4`.
  - Print the CSV columns and a few rows before relying on any column name.
- **Classes:** 50 in total, 40 word-level signs and 10 sentences. **Use sign numbers 1 to 40 only.** The label is the sign number minus 1. The video folder also contains sentence clips (sign numbers 41 to 50): filter them out.
- **File names:** `<Signer>_<SignNumber>_<Take>.mp4`, with takes a, b and c.
  - Parse from the right with `rsplit("_", 2)`, because the signer `Sue_mum` contains an underscore.
  - Lower-case the take: at least one file uses an uppercase letter (`Albert_24_C`).
- **Signers (7):** Amy, Albert, Choo, Ernest, Joel, Sue, Sue_mum. Sue_mum is presumably Sue's mother. Treat her as a separate signer.
- **Expected size:** 835 clips. 7 signers x 3 takes x 40 signs = 840, so about 5 clips are probably missing. Confirm with the coverage table.
- **The Kaggle train/test split has the same signers in both parts.** It is signer-dependent and is used only for Exp 2.
- **Sign names:** read them from the dataset (CSV or folder names). The GitHub repo has no label map. Do not invent names or English translations. Write `data/labels.csv` with the columns `sign_number, label, malay, english` and leave `english` blank for the team to fill. A known confusable pair is *Perut* (stomach) and *Sakit Perut* (stomach ache), if both are among the 40 signs.
- **Ask the user where the data is** (downloaded locally or on Kaggle) before running anything heavy.

---

## 4. Environment

- **Packages:** Python 3.10 or newer, PyTorch, mediapipe, opencv-python, numpy, pandas, scikit-learn, scipy, matplotlib, pyyaml, tqdm. Add Flask in Phase 4.
- **Pin the working versions** in `requirements.txt`.
- **MediaPipe API:** check whether the installed version provides `mp.solutions.holistic` or only the Tasks Holistic Landmarker, and use whichever works. Record the choice in `docs/decisions.md`.
- **Where it runs:** locally (CPU is fine for these small models) and on Kaggle Notebooks.
  - All paths come from a config file or command-line arguments. Never hard-code them.
  - Provide `notebooks/kaggle_run.ipynb`, which installs the requirements, imports `src/`, and writes outputs to `/kaggle/working`.

---

## 5. Pipeline specification (`src/`)

### 5.1 `parse_dataset.py`
- Write `data/metadata.csv` with the columns: `path, signer, sign_number, take, label`.
- Write `results/coverage.csv` (a signer x sign count table) and `results/missing_clips.csv`. Print a summary.
- Write `data/labels.csv` as described in section 3.

### 5.2 `extract_keypoints.py`
- Run MediaPipe Holistic on every frame. Keep pose (33), left hand (21) and right hand (21): 75 landmarks with x, y and z. Do not keep face landmarks.
- Save the raw, variable-length array per clip as `data/keypoints/<clip>.npy` with shape `(T, 75, 3)`. Use `NaN` where a part was not detected.
- Also save the frame size (W, H) and fps.
- Write `data/extraction_log.csv`: frames, fps, width, height, the share of frames with a left hand, a right hand and a pose, and the extraction time.
- Make it resumable: skip clips already extracted. Run it once; everything else reads the cache.

### 5.3 `preprocess.py`
This must be deterministic. Training, testing and the Flask app all use the same code path.

1. **Aspect ratio:** convert to aspect-correct units (`x * W/H`) before any geometry.
2. **Missing hands**, on the variable-length sequence:
   - Linearly interpolate gaps of 3 frames or fewer that have a detected frame on both sides.
   - Leave longer gaps, and leading or trailing gaps, missing.
   - Keep a presence flag per hand per frame: 1 if the hand was detected or interpolated, 0 if not.
3. **Missing pose:** interpolate any gap, or forward/back fill. A clip with no pose at all is invalid: log it.
4. **Normalisation:**
   - The origin in each frame is the midpoint of the shoulders (pose landmarks 11 and 12).
   - The scale is the median shoulder width over the clip.
   - Set missing hand points to 0 after normalisation.
5. **Fixed length:** resample to T = 32 frames. Use linear interpolation for coordinates and nearest frame for the flags.
6. **Features per frame (default):** 225 coordinates (75 x 3) plus 2 hand-presence flags, 227 values.
   - Config option `use_velocity`: add frame-to-frame differences of the coordinates (452 values). Velocity is 0 for the first frame and wherever the point is missing in either frame.
   - Config option `use_z`: false gives x and y only. z is noisier than x and y.
   - Config option `points`: `hands_body` (default) or `hands_only` (42 points).
7. **Clips where no hand is detected in any frame:**
   - Exclude them from **training only**, and log them.
   - **Keep them in validation and test sets**, where the model predicts from the pose. Dropping them from testing would make the results look better than they are.
   - Report how many there are.

### 5.4 `augment.py` (training only, applied on the fly)
- **Temporal**, on the variable-length sequence before resampling: a random crop keeping 80 to 100% of the frames, then random frame dropping of up to 10%. Resampling to 32 frames afterwards gives speed variation.
- **Spatial**, after normalisation, with one transform per clip:
  - rotation in the x–y plane of up to ±15°
  - scaling by 0.9 to 1.1
  - translation of up to ±0.05 shoulder widths
  - Gaussian jitter (σ = 0.01) on detected points only
- **No horizontal mirroring by default.** It swaps the signing hand, and some medical signs point to one side of the body. There is an optional flag, `flip`, used only in ablation 3f. It negates x and swaps the left and right hands and the left/right pose landmark pairs.

### 5.5 `splits.py`: fixed LOSO rounds
Save the rounds to `results/folds.json` and the clip counts per sign for every round to `results/fold_class_counts.csv`. Assert in code that the test signer and the validation signer never appear in the training set.

| Round | Test | Validation | Train |
|---|---|---|---|
| 1 | Amy | Albert | Choo, Ernest, Joel, Sue, Sue_mum |
| 2 | Albert | Choo | Amy, Ernest, Joel, Sue, Sue_mum |
| 3 | Choo | Ernest | Amy, Albert, Joel, Sue, Sue_mum |
| 4 | Ernest | Joel | Amy, Albert, Choo, Sue, Sue_mum |
| 5 | Joel | Sue | Amy, Albert, Choo, Ernest, Sue_mum |
| 6 | Sue | Amy | Albert, Choo, Ernest, Joel, Sue_mum |
| 7 | Sue_mum | Amy | Albert, Choo, Ernest, Joel, Sue |

**Family check (optional, cheap):** rerun rounds 6 and 7 with the other family member removed from training (round 6 without Sue_mum, round 7 without Sue). Report these two rounds separately as well as in the 7-signer average.

### 5.6 `models/`
- **`bilstm.py` (baseline):**
  1. Linear(in, 128) + GELU + dropout
  2. a 2-layer bidirectional LSTM (hidden size 128)
  3. mean and max pooling over time
  4. dropout, then a linear classifier
- **`transformer.py`**, with the config option `stem`:
  - `linear`: Linear(in, d). The plain pose Transformer, in the SPOTER style.
  - `conv1d` (proposed hybrid): Conv1d(in, d, k=5) + BatchNorm + GELU, then Conv1d(d, d, k=3) + BatchNorm + GELU. This captures local motion before attention.
  - Then a learned position embedding, a CLS token, and 2 pre-norm encoder layers (d = 128, 4 heads, feed-forward 256, dropout 0.2), followed by LayerNorm and a linear head.
- Keep each model under about 1M parameters and print the count.

### 5.7 `train.py` (driven by config)
- **Defaults** (tune on the validation signer only):
  - AdamW, learning rate 1e-3 (try 5e-4 for the Transformers), weight decay 0.01
  - batch size 32, up to 200 epochs, cosine schedule with a 10-epoch warm-up
  - label smoothing 0.1, gradient clipping 1.0
  - early stopping on validation macro F1, patience 30
- Use seeds 0, 1 and 2 for the final Exp 1 runs if time allows, and seed 0 elsewhere.
- Save the best checkpoint per round.
- **Append** every run to `results/runs.csv`: date, config name, config hash, model, seed, round, test signer, best epoch, and the validation and test metrics. Never overwrite.

### 5.8 `evaluate.py` and error analysis
- **Per round:**
  - accuracy
  - macro F1 over the signs present in that signer's test set (`f1_score(..., labels=np.unique(y_true), average="macro")`)
  - top-5 accuracy
  - F1 per sign
  - confusion matrix (saved)
- **Aggregated:**
  - a per-signer table (models x signers, plus mean and standard deviation)
  - an aggregated confusion matrix
  - the **10 most confused sign pairs**, with counts
  - the hardest signs
- **Missing hands vs errors:** the mean missing-hand rate of correct and wrong predictions, and the missing rate per signer.
- **Hardest signers:** explain why, using the missing-hand rate, clip duration and the signs involved.
- Report rounds 6 and 7 separately, together with the family check.

### 5.9 `efficiency.py` and `stats.py`
- **Efficiency:**
  - parameter count and model file size
  - CPU time per clip at batch size 1 (20 warm-up runs, then the median of 100)
  - MediaPipe extraction time per clip, taken from the extraction log and reported separately
  - training time per round
- **Statistics:** a Wilcoxon signed-rank test on the per-signer macro F1 scores of two models (`scipy.stats.wilcoxon`). With 7 pairs, the smallest possible two-sided p-value is about 0.016. Report the result honestly either way.

---

## 6. Experiments (one YAML config per run in `configs/`)

| ID | What | Notes |
|---|---|---|
| Exp 1 | BiLSTM vs Transformer (`stem=linear`) vs Transformer (`stem=conv1d`), all under LOSO | Same features (227), same budget. 3 seeds if time allows. The core result |
| Exp 2 | Seen signers (the Kaggle 676/159 split) vs unseen signers (LOSO), for the BiLSTM and the best Transformer | Measures the drop for new people |
| Exp 3a | Proposed model without shoulder normalisation | Ablation |
| Exp 3b | Without augmentation | Ablation |
| Exp 3c | `hands_only` vs `hands_body` | Ablation |
| Exp 3d | With `use_velocity` | Ablation: do motion features help on new signers? |
| Exp 3e | Zero-fill only (no interpolation, no presence flags) | Ablation of missing-hand handling |
| Exp 3f (optional) | With `flip` | Does mirroring help or hurt? |
| Exp 3g (optional) | 16 or 64 frames instead of 32; `use_z=false` | Configuration |
| Exp 4 | Efficiency for all models | Section 5.9 |
| Family check | Rounds 6 and 7 without the other family member | Section 5.5 |
| Stretch (ask first) | CNN–LSTM on raw frames | Not started without permission |

Ablations run on the best model from Exp 1, with seed 0. Say so in the results.

---

## 7. Phases and "done when"

**Phase 1: data (no training)**
- Tasks: parse the files, build the coverage table, write `labels.csv`, get the video statistics, and extract the keypoints for all clips.
- **Choose the starting subset:** about 10 signs with all 7 signers. Include Perut and Sakit Perut if both qualify. Save it in `configs/subset.yaml`.
- Done when:
  - `metadata.csv` has 835 rows, or the difference is explained
  - the coverage and missing-clip files exist
  - the extraction log is complete
  - the Phase 1 section of `results/SUMMARY.md` is written

**Phase 2: core pipeline on the subset**
- Tasks: preprocessing, augmentation, the rounds, the BiLSTM and the Transformer (`stem=conv1d`), all 7 rounds.
- Done when:
  - every round has run for both models, with metrics and clip counts saved
  - training accuracy rises well above chance, and validation accuracy is above chance
  - the leakage assertions pass
  - `SUMMARY.md` is updated

**Phase 3: all 40 signs and the experiments**
- Tasks: Exp 1 to 4, the family check, the error analysis and the statistics.
- Done when: the tables and figures in section 9 exist, and `SUMMARY.md` states the findings, including negative ones.

**Phase 4: prototype and final model.** Start no later than one week before the final deadline: ______.
- Final model: train the best configuration on all 7 signers for the median best-epoch count from Exp 1, with no early stopping.
- Flask app (section 8), plus run instructions in `README.md`.
- Done when: `python app/app.py` runs locally, and an uploaded clip from a real signer returns the top 3 signs, the timing and any warning.

**Stretch:** only when the user asks.

---

## 8. Prototype specification (`app/`)

- **Upload:** a short `.mp4` of one sign.
- **Processing:** the same extraction and preprocessing as training, then the final model.
- **Show:**
  - the uploaded clip
  - the **top 3 signs** in Malay and English, with confidence bars
  - CPU time for extraction and for the model, shown separately
  - a **warning** if hands were detected in fewer than 50% of frames
- Keep it simple and reliable. Real-time webcam input is future work.

---

## 9. Outputs for the report

Save tables as both CSV and Markdown in `results/tables/`, and figures as PNG in `results/figures/`.
- **Dataset:** the coverage table, missing clips, extraction statistics, clips with no hands, and clip counts per sign per round.
- **Exp 1:** macro F1 per signer for each model, with mean ± SD; accuracy and top-5; the Wilcoxon result; a bar chart per signer.
- **Exp 2:** a seen vs unseen table.
- **Exp 3:** an ablation table (the change in mean macro F1 against the proposed model).
- **Exp 4:** an efficiency table.
- **Error analysis:** the 10 most confused pairs, the hardest signs, missing hands vs errors, notes on each signer, and the family check.
- **Training curves** for one representative round per model.

---

## 10. Working rules for Claude Code

- **Ask before:** downloading data, installing heavy packages, any run longer than about 10 minutes, changing the evaluation protocol, or starting stretch work.
- **No leakage:** split by signer only, and never fit, tune or early-stop on the test signer.
- **One code path** for preprocessing in training, evaluation and the app.
- **Same budget and seeds** across the models being compared.
- **Logging:** log every run and never overwrite results.
- **Readable code:** short functions, docstrings and plain comments. The students must explain it in a presentation.
- **Decisions:** record every design decision in `docs/decisions.md` (date, decision, reason, alternatives considered). The lecturer asks "why this approach?" and "what alternatives did you consider?".
- **No invented facts:** do not make up dataset facts, sign names or results. If something is unknown, write a TODO.
- **Phase summaries:** after each phase, update `results/SUMMARY.md` with what was run, the key numbers and any problems.
- **Git:** commit at the end of each phase with a clear message. Do not push without asking. The GitHub repository is a required deliverable.

---

## 11. Out of scope (do not build unless asked)

- skeleton graph networks (ST-GCN and similar)
- face landmarks
- continuous or sentence recognition
- sign generation
- webcam real-time mode
- the CNN–LSTM on raw video (stretch only)
- random clip-level splits for the main results
- mirroring by default

---

## 12. Suggested repository layout

```text
msl-medical-sign/
  CLAUDE.md
  README.md
  requirements.txt
  docs/
    CSC649_MSL_Project_Brief.md   # full background and lecturer requirements
    decisions.md                  # design decisions with reasons
  configs/                        # YAML per experiment, subset.yaml
  data/                           # gitignored: metadata, labels, keypoints, logs
  src/
    parse_dataset.py
    extract_keypoints.py
    preprocess.py
    augment.py
    splits.py
    models/bilstm.py
    models/transformer.py
    train.py
    evaluate.py
    efficiency.py
    stats.py
  notebooks/kaggle_run.ipynb
  app/                            # Flask prototype (Phase 4)
  results/                        # runs.csv, tables/, figures/, SUMMARY.md
```
