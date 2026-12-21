# Design decisions

Each entry gives the date, the decision, the reason and the alternatives considered.

## 2026-12-21: Download only the word clips
- **Decision:** download the 837 clips of signs 1 to 40 and the two CSV files (6.1 GB).
- **Reason:** the project recognises isolated word signs only.
- **Alternatives:** the full dataset (9.2 GB, adds 203 sentence clips); running extraction on Kaggle.

## 2026-12-21: The dataset has 837 word clips, not 835
- **Finding:** the Kaggle file list has 837 word clips out of 840 possible. Missing: `Joel_31_c`,
  `Sue_12_c` and `Sue_mum_25_c`.
- **Reason for the difference:** the two Kaggle CSV files have no header row. They hold 677 and
  160 rows. Reading them with a default header loses one row each, which gives 676 + 159 = 835.
- **Decision:** read both CSV files with `header=None` and use all 837 clips.

## 2026-12-21: Sign names are not in the dataset files

**Superseded the same day:** the full list was found on Kaggle. See "All 40 sign names" below.

- **Finding:** the CSV files hold only a path and a label number. The authors' web page and GitHub
  repository have no list of sign names either.
- **Decision:** leave `malay` and `english` blank in `data/labels.csv`. Do not guess.
- **TODO (team):** find the names, for example in the authors' paper, by asking the authors, or by
  asking someone who knows BIM to watch one clip per sign.

## 2026-12-21: Use the MediaPipe Tasks HolisticLandmarker
- **Finding:** MediaPipe 1.5.0 on Python 3.14.8 has no `mp.solutions`, so `mp.solutions.holistic`
  cannot be used. The Tasks `HolisticLandmarker` runs correctly on real clips from the dataset.
- **Decision:** use `HolisticLandmarker` in VIDEO mode with its default confidence thresholds (0.5)
  and a new landmarker for every clip, so tracking never carries over between videos.
- **Model file:** Google's `holistic_landmarker.task` (float16), 13.7 MB, SHA-256
  `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8`.
- **Checks:** the detected left and right hands lie on the matching pose wrists (2 clips tested).
  Two separate runs on 8 clips gave identical keypoints.
- **Alternatives:** an older MediaPipe release that still has `mp.solutions` (needs an older Python);
  IMAGE mode, which treats each frame separately and does not use tracking.

## 2026-12-21: Sign names for signs 1 and 23 to 32
- **Finding:** a team member supplied a screenshot of a numbered Malay/English list for signs 23 to
  32. Sign 1 (Badan / Body) comes from a sample on the authors' project page, `albert_body_badan.gif`,
  whose frames match `Albert_1_a.mp4`.
- **Check:** we looked at the middle frame of signs 23 to 32 for Amy and Ernest. The clearest ones
  (cough, vomit, flu, fever, headache, stomach) match the list, so the list numbers are the sign
  numbers in the file names. This is a visual check, not a confirmation by a BIM signer.
- **Decision:** copy these names into `data/labels.csv` exactly as written in the source.
- **TODO (team):** add the names of signs 2 to 22 and 33 to 40, and record where the list comes from.

## 2026-12-21: All 40 sign names
- **Source:** the numbered list of 40 glosses in the dataset's text on its Kaggle page
  (https://www.kaggle.com/datasets/arkuuu21/msl-medical), copied by a team member. This completes the
  TODO in the entry above.
- **Check:** the list agrees with the 11 names saved earlier. We also looked at the middle frame of
  16 signs outside 23 to 32, for one or two signers, and each fits its name. This is a visual check,
  not a confirmation by a BIM signer.
- **Changes to the source text:** sign 3 is written as "Nurse / Jururawat", the other way round from
  the rest, so we swapped it. The English name of sign 31 was also changed (next point).
- **English name of sign 31:** the source lists both Sakit perut (31) and Perut (40) as "Stomach". The
  team agreed to use "Stomach ache" for sign 31, so the app does not show one word for two signs.

## 2026-12-21: Starting subset of 10 signs
- **Decision:** signs 3, 8, 24, 27, 28, 29, 30, 31, 35 and 40 (`configs/subset.yaml`), 209 clips.
- **Reason:** every signer recorded all ten. Only `Joel_31_c` is missing. The set mixes signs made in
  similar places, which should be hard to tell apart, with clearly different ones:
  - stomach: Perut (40) and Sakit perut (31)
  - forehead and side of the head: Demam (29), Sakit Kepala (30) and Jururawat (3)
  - mouth and nose: Batuk (24) and Selesema (28)
  - two hands or large body movement: Doktor (8), Kecemasan (35) and Muntah (27)
- **Fairness:** chosen from the names, clip counts and a few video frames, before training any model.
- **Alternatives:** the first 10 signs (mostly body parts, without the Perut pair); a random 10 (might
  leave out the similar signs we want to study).

## 2026-12-21: Extract two clips at a time
- **Decision:** run the extraction with 2 worker processes.
- **Reason:** in a test on 8 clips it was faster overall (47 ms per frame against 74 ms) and gave
  identical keypoints. The laptop had only about 2 GB of free memory, so 4 workers were not tried.
- **Consequence:** each clip takes longer when two run together, so these times are not used for
  Exp 4. Exp 4 will time a sample of clips one at a time.
- **Alternative:** one clip at a time (about 96 minutes instead of 61, estimated).

## 2026-12-21: Keep labels.csv in Git
- **Decision:** Git ignores everything in `data/` except `data/labels.csv`.
- **Reason:** the sign names came from the Kaggle page and were checked by hand, so no script can
  rebuild them. Teammates and the Flask app need the file. It is also very small.
- **Alternative:** ignore all of `data/`, as first planned. A new copy of the repository would then have
  no sign names.

## 2026-12-21: Missing points stay empty (NaN) until the last step
- **Decision:** missing hand points become 0 only when the model input is built. When a clip is resampled
  and one of the two neighbouring frames has no hand, the nearest frame is copied.
- **Reason:** averaging a real position with a 0 would invent a position near the middle of the shoulders.
- **Alternative:** set missing points to 0 right after normalisation, then interpolate.

## 2026-12-21: Depth (z) of the hands is not moved
- **Decision:** the middle of the shoulders is subtracted from x, y and z of the pose, but only from x and
  y of the hands. z is multiplied by width / height like x, because MediaPipe gives both about the same scale.
- **Reason:** MediaPipe measures the z of a hand from its own wrist, not from the body.
- **Alternative:** leave out z completely (`use_z: false`, optional ablation 3g).

## 2026-12-21: How the best epoch is chosen
- **Decision:** the highest validation macro F1 wins. If two epochs are equal, the lower validation loss wins.
- **Reason:** the validation signer has few clips (30 in the subset), so equal F1 scores are common.
- **Alternative:** validation loss only. Macro F1 is the score we report, so we select on it.

## 2026-12-21: Same settings for both models in Phase 2
- **Decision:** learning rate 0.001 and all other default settings for both models, without tuning.
- **Reason:** this phase checks the pipeline. Tuning comes before Exp 1 and uses validation scores only.
- **Alternative:** 0.0005 for the Transformer, as suggested in the plan. To be compared in Phase 3.

## 2026-12-21: Every round chooses its own learning rate
- **Decision:** in Exp 1, every model is trained with learning rates 0.001 and 0.0005 in every round. The
  round keeps the one with the better score on its own validation signer. Only then is the test signer used.
- **Reason:** each signer is the validation signer of another round. Choosing one learning rate from the
  average over all rounds would let the test signers influence the choice. All models get the same two
  learning rates, so the budget is equal.
- **Alternatives:** one learning rate for all rounds (leaks, see above); no tuning (may favour one model).

## 2026-12-21: Six rounds side by side, one thread each
- **Decision:** Phase 3 trains 6 rounds at the same time with 1 thread each.
- **Reason:** measured on all 40 signs, 4, 6 and 8 rounds at once gave 1.12, 1.46 and 1.72 epochs per second.
  Eight left only 1.3 GB of memory free, so six is the safer choice.
- **Consequence:** `train_seconds` in these runs is slower than normal. Exp 4 measures training time with
  nothing else running.
- **Run log:** the columns `learning_rate`, `threads` and `workers` were added to `results/runs.csv`. The
  other values of the 14 Phase 2 lines were not changed. Their round 1 was repeated with the new code and
  gave exactly the same results.

## 2026-12-21: Which model the ablations and Exp 2 use
- **Decision:** the ablations (Exp 3) and Exp 2 use the Transformer with the conv1d stem.
- **Reason:** CLAUDE.md says "the best model from Exp 1". On the validation signers the two Transformers
  are equal (mean validation macro F1 0.565 and 0.564). The linear stem is ahead only on the test signers
  (0.483 against 0.462, p = 0.69). Choosing a model because of its test score would use the test signers
  to choose settings, which the protocol forbids. Without a validation difference, we keep the proposed
  model, which CLAUDE.md already names as the reference for the ablation table (for example 3a). It is
  also the more even of the two across signers (SD 0.085 against 0.153).
- **Alternatives:** the linear Transformer (higher test mean, but chosen on test data); running every
  ablation on both Transformers (double the time for a difference that is not significant).

## 2026-12-21: Validation set for Exp 2 (Kaggle split)
- **Decision:** keep 15% of the Kaggle training clips aside (stratified by sign, `random_state=0`, the same
  clips for every model and seed) to choose the learning rate and the best epoch. The 160 Kaggle test
  clips are used only for the final score.
- **Reason:** the Kaggle split has only train and test. Early stopping on the test clips would make the
  seen-signer score too high and the comparison with LOSO unfair.
- **Alternatives:** a fixed number of epochs with no validation (the right number is unknown); one take
  per sign as validation (3 takes are not always present, and one take per sign gives the same signers anyway).

## 2026-12-21: Extra ablation 3h (hands only + mirroring)
- **Decision:** test 3c and 3f together, which the plan did not list.
- **Reason:** they helped different signers (3c the right-handed, 3f the left-handed), so it was unclear
  whether the gains add up. This decides the configuration of the final model.
- **Note for the report:** this setup was chosen after looking at LOSO test results, so its LOSO score is
  slightly optimistic. The validation signers agree with the test signers for 3c, 3f and 3h.

## 2026-12-21: Configuration and length of the final model (proposed for Phase 4)
- **Decision:** the final model uses the 3h setup (conv1d Transformer, hands only, mirroring), trained on all
  7 signers for 66 epochs with the learning rate that most of its LOSO runs chose (0.0005, 12 of 21 runs), and no early stopping.
- **Reason:** 3h is the best setup on both the validation signers and the test signers, for all 3 seeds.
  CLAUDE.md says "the median best-epoch count from Exp 1"; we take the median of the 21 3h runs instead,
  because those runs used exactly the setup of the final model.
- **Alternatives:** the Exp 1 conv1d model as in the original plan (0.462, clearly worse); the median best epoch
  of the Exp 1 conv1d runs (55), which belongs to a different input.

## 2026-12-21: How speed was measured (Exp 4)
- **Decision:** 4 PyTorch threads, batch size 1, median of 100 runs after 20 warm-up runs, nothing else running.
  Training time is one round trained alone. MediaPipe is timed on 14 clips, one at a time.
- **Reason:** the Flask prototype handles one clip at a time on a normal laptop. The training times in
  `runs.csv` come from 6 runs at once, so they are not used for Exp 4.

## 2026-12-21: How the final model is trained
- **Decision:** keep the LOSO learning-rate schedule (warm-up 10, cosine over 200 epochs) and stop at
  epoch 66, instead of a schedule that ends at epoch 66.
- **Reason:** in the LOSO runs, the median best epoch of 66 was reached with this schedule, when the
  learning rate had not fallen to zero yet. Stopping at the same point repeats those conditions. A
  schedule squeezed into 66 epochs would anneal fully and was never tested.
- **Alternative:** cosine over 66 epochs (untested); an ensemble of the 7 LOSO models (7 times slower in
  the app and harder to explain).

## 2026-12-21: The final model file is kept in git
- **Decision:** `app/model/final_model.pt` (1.65 MB) is committed. Uploaded clips (`app/uploads/`) are not.
- **Reason:** the repository is a deliverable, and the demo should run without the 6 GB dataset or
  retraining. The MediaPipe model file (13.7 MB, Google's) is downloaded with the command in README.md.

## 2026-12-21: When the app shows a missing-hands warning
- **Decision:** warn if neither hand is detected in at least 50% of the frames, counted on the raw
  MediaPipe output before gap filling.
- **Reason:** CLAUDE.md asks for a warning below 50%. Counting before gap filling reports what the camera
  really showed. Many signs use one hand, so "both hands" would warn far too often.

## 2026-12-21: Three prototype features based on the results
- **Decision:** the result page also shows (1) a track record for the first answer: its F1 on unseen
  signers and the signs it was most often confused with, from the final setup's LOSO results, with a
  prompt to check when one of those signs is also a likely answer; (2) the MediaPipe keypoints drawn over
  the clip, with a timeline of the frames in which each hand was found; (3) a consultation list of the
  signs the user confirms.
- **Reason:** each feature comes from a finding, not from appearance. Errors are concentrated in a few
  signs and pairs (mainly face signs), missed hands are the second main cause of errors, and the tool is
  meant to suggest, not decide, so the user confirms the sign. It also sets the prototype apart from
  existing products: none of the recognition products we found says how far to trust an answer.
- **Details:** the track record is only displayed and never changes the prediction. A confused sign counts
  as a close call when it is in the top 3 with at least half the first answer's confidence, so a sign far
  behind (1% against 95%) does not trigger the prompt. A sign is "weaker than average" when its F1 is below
  the mean over the 40 signs (0.677). The consultation list is kept in the browser's localStorage, so no
  patient information is stored on the server.
- **Alternatives:** live webcam recognition (out of scope in CLAUDE.md, and high risk this late); accounts
  and a server-side history (would store patient data); changing the prediction using the confusion
  pairs (would mix test results into the model's output, and could not be checked without new data).

## 2026-12-21: A "not sure" message, with the threshold chosen on the validation signers
- **Decision:** when the top sign's probability is below 0.45, the app still shows the top three but says
  it is not sure and asks for the sign to be recorded again or confirmed with the patient. 0.45 is the
  lowest threshold (steps of 0.05) at which plain answers were right at least 85% of the time on the
  validation signers of the final setup's LOSO runs (`src/confidence_check.py`).
- **Reason:** the model is wrong on about a third of clips from new people, and its confidence is well
  calibrated (calibration error 0.03 to 0.04), so a low confidence is a useful sign that the answer may be
  wrong. On the test signers the unsure answers were right only 27% of the time, against 79% for the rest.
  Choosing the threshold on validation signers keeps the test signers untouched.
- **Alternatives:** a fixed 0.5 ("more likely than not"; simple, but not based on our data); choosing the
  threshold on the test signers (would make the reported numbers optimistic); refusing to show any answer
  when unsure (hides the top three, which contain the right sign 56% of the time); calibrating the
  probabilities first with temperature scaling (not needed, since the calibration error is already small).
- **Note:** the 85% target was not reached on the test signers (79%), which is reported as it is.
