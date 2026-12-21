# Results summary

This project is an isolated-sign recognition benchmark on the MSL Medical dataset. It is not a clinical tool.

## Phase 1: data (21 December 2026)

No model has been trained yet.

### What was run
1. `src/download_dataset.py`: downloaded the clips of signs 1 to 40 and the two Kaggle CSV files.
2. `src/parse_dataset.py`: metadata, coverage table and missing clips.
3. `src/extract_keypoints.py`: MediaPipe 1.5.0 `HolisticLandmarker` on every frame, two clips at a time.
4. `src/extraction_stats.py`: checked every keypoint file against the log and made the tables.

### Dataset
- **837 word clips**, not the expected 835: 7 signers, 40 signs, up to 3 takes each.
- **Missing clips (3 of 840):** `Joel_31_c`, `Sue_12_c`, `Sue_mum_25_c`.
- **Why not 835:** the Kaggle CSV files have no header row. They hold 677 and 160 rows, not 676 and
  159. Reading the first row as a header loses one clip per file. The two files do not overlap.
- All videos are 1920 x 1080 at 29.97 fps. Clips last 1.5 to 6.3 seconds (median 3.0).
- All 40 sign names are in `data/labels.csv` (source and checks in `docs/decisions.md`).

### Keypoint extraction
- 837 of 837 clips, 77,884 frames. The pose was found in every frame.
- **Clips with no hand in any frame: 0.** No clip has to be left out of training for this reason.

Mean share of frames with a missing hand, per signer. The "moving hand" is the one whose wrist moves
more in that clip.

| Signer | Clips | Left missing | Right missing | Both missing | Moving hand missing |
|---|---|---|---|---|---|
| Albert | 120 | 30.7% | 19.3% | 14.5% | 18.1% |
| Amy | 120 | 4.2% | 3.4% | 0.5% | 4.2% |
| Choo | 120 | 14.7% | 12.5% | 2.5% | 12.9% |
| Ernest | 120 | 3.0% | 3.5% | 0.1% | 2.8% |
| Joel | 119 | 4.1% | 10.3% | 1.1% | 11.3% |
| Sue | 119 | 2.9% | 10.5% | 1.1% | 9.6% |
| Sue_mum | 119 | 4.4% | 17.3% | 2.2% | 17.7% |

Tables per signer, per sign and per clip are in `results/tables/`.

### Findings that matter for the next phases
1. **Amy and Ernest sign with the left hand, the other five with the right.** In clearly one-handed
   clips (one wrist moves at least 3 times more than the other), the left hand is used in 95% of Amy's
   and 100% of Ernest's clips, but in 0 to 10% of the others'.
   - When Amy or Ernest is the test signer, at most one left-handed signer is in training.
   - Expectation, not yet tested: these two rounds may be harder. Ablation 3f (mirroring) tests this.
2. **Albert's hands are missed most often.** Only 7% of his missed hands had the wrist outside the
   picture, so framing does not explain it. The cause is not known yet.
3. **10 clips have the moving hand missing in more than half of the frames:** Sue_mum 5, Choo 3, Albert 2.

### Starting subset
Signs 3, 8, 24, 27, 28, 29, 30, 31, 35 and 40 (209 clips, all 7 signers), in `configs/subset.yaml`.
It includes Perut (40) and Sakit perut (31). It was chosen before training any model.

### Problems and limits
- The extraction times in the log were measured with two clips running at once (median 6.1 s per clip).
  In a test on 8 clips this was about 24% slower per clip than one at a time. Exp 4 must time clips
  one at a time.
- Sign names were checked by eye on a few frames, not by a BIM signer.

## Phase 2: core pipeline on the 10-sign subset (21 December 2026)

This phase checks that the pipeline works. It is **not** the main result: it has 10 signs, one seed
and untuned default settings.

### What was run
- BiLSTM (693,770 parameters) and Transformer with the 1D-CNN stem (466,058 parameters).
- All 7 leave-one-signer-out rounds, seed 0, 209 clips, the same features (227 per frame), the same
  augmentation and the same training budget. Guessing would give an accuracy of 0.10.
- Every run is in `results/runs.csv`. Clips per sign for every round (all 40 signs) are in
  `results/fold_class_counts.csv`. Each test set here has 3 clips per sign, except 2 for sign 31 of Joel.

### Test macro F1 for each held-out signer

| Model | Amy | Albert | Choo | Ernest | Joel | Sue | Sue_mum | Mean | SD |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.326 | 0.183 | 0.602 | 0.426 | 0.730 | 0.567 | 0.801 | 0.519 | 0.221 |
| Transformer (conv1d) | 0.526 | 0.436 | 0.675 | 0.306 | 0.325 | 0.699 | 0.861 | 0.547 | 0.207 |

Mean test accuracy: BiLSTM 0.580 (121 of 209 clips correct), Transformer 0.626 (131 of 209).

### Checks
- Accuracy on the training clips is 0.73 to 0.98 (BiLSTM) and 0.83 to 1.00 (Transformer). Validation
  accuracy is 0.60 to 0.93. Both are far above 0.10, so the models do learn.
- The leakage checks passed in every round, and the tests in `tests/test_pipeline.py` pass.
- Repeating round 1 with the same seed gave exactly the same results for both models.
- No clip had to be left out of training for missing hands.

### What we see
1. **No clear winner.** The Transformer is ahead by 0.028 on average, but the signers differ by about
   0.21 (SD). It is better for 5 signers and worse for Ernest and Joel.
2. **Left-handed signers are harder in this run.** Mean macro F1 for Amy and Ernest is 0.376 (BiLSTM)
   and 0.416 (Transformer), against 0.576 and 0.599 for the five right-handed signers. This is only two
   people, so it suggests a cause but does not prove it. Ablation 3f (mirroring) will test it.
3. **Albert is also hard** (0.183 and 0.436), although he is right-handed. His hands are missed most
   often. The BiLSTM read 18 of his 30 clips as Kecemasan. The reason is not known yet.
4. **Missing hands go together with errors.** Both hands are missing in 8.3% of the frames of wrong clips
   against 1.7% of correct clips (BiLSTM), and 6.7% against 3.1% (Transformer). Much of this may come
   from Albert, so it is not proof that missing hands cause the errors.
5. **Perut and Sakit perut were not the main problem.** The Transformer mixed them up 4 times. Signs made
   near the face were confused more:

| Pair | BiLSTM | Transformer |
|---|---|---|
| Batuk / Muntah | 9 | 14 |
| Jururawat / Demam | 13 | 12 |
| Batuk / Selesema | 13 | 10 |

### Limits
- With about 30 test clips per signer, one clip changes the accuracy by about 3 points.
- Validation macro F1 is higher than test macro F1 (0.145 for the BiLSTM, 0.214 for the Transformer),
  because the best epoch is chosen on the validation signer. Only test scores should be reported.
- The two models were trained at the same time, so `train_seconds` in these rows must not be used in Exp 4.

## Phase 3, Exp 1: three models on all 40 signs (LOSO, 3 seeds)

### What was run
- BiLSTM, Transformer with a linear stem, Transformer with a conv1d stem (the proposed hybrid).
- All 40 signs, all 837 clips, the 7 LOSO rounds, seeds 0, 1 and 2: 63 runs, no failures. Each run tried
  learning rates 0.001 and 0.0005 and kept the better one on its own validation signer.
- Same features (227 per frame, 32 frames), same augmentation, same budget for all three models.
- 6 runs at a time, 2 h 9 min in total (21 December 2026, 03:22 to 05:31).
- Commands: `src/train.py --config configs/exp1_*.yaml --seeds 0 1 2 --workers 6`, then `src/evaluate.py`,
  `src/stats.py`, `src/error_analysis.py` and `src/figures.py` with `--out exp1`.

### Test macro F1 per held-out signer (mean of 3 seeds)
Chance is 1/40 = 0.025.

| Model | Amy | Albert | Choo | Ernest | Joel | Sue | Sue_mum | Mean | SD |
|---|---|---|---|---|---|---|---|---|---|
| BiLSTM | 0.293 | 0.323 | 0.479 | 0.380 | 0.318 | 0.457 | 0.409 | 0.380 | 0.072 |
| Transformer (linear) | 0.297 | 0.470 | 0.598 | 0.284 | 0.524 | 0.709 | 0.496 | **0.483** | 0.153 |
| Transformer (conv1d) | 0.393 | 0.424 | 0.546 | 0.379 | 0.471 | 0.606 | 0.416 | 0.462 | 0.085 |

Mean accuracy: 0.452, 0.547 and 0.523. Mean top-5 accuracy: 0.812, 0.814 and 0.786.
Mean over the 7 signers for each seed: BiLSTM 0.379 / 0.369 / 0.393; linear 0.478 / 0.477 / 0.493;
conv1d 0.475 / 0.453 / 0.458. The order of the models is the same for every seed.
Tables: `results/tables/exp1_*`. Figures: `results/figures/exp1_per_signer_macro_f1.png`,
`results/figures/exp1_training_curves.png`.

### Wilcoxon signed-rank test (per-signer macro F1, 7 pairs; smallest possible p = 0.016)

| Comparison | Mean difference | Signers better / worse | p |
|---|---|---|---|
| conv1d vs BiLSTM | +0.082 | 6 / 1 | 0.031 |
| linear vs BiLSTM | +0.103 | 6 / 1 | 0.078 |
| conv1d vs linear | −0.020 | 2 / 5 | 0.688 |

### What we see
1. **Both Transformers beat the BiLSTM** on 6 of the 7 signers. Only the conv1d difference reaches
   p < 0.05, and with 7 signers and 3 tests this is weak evidence, not proof.
2. **The proposed conv1d stem did not beat the plain Transformer.** The linear stem is 0.020 higher on
   average (p = 0.69: no real difference). This is a negative result for the hybrid. On the validation
   signers the two are equal (mean validation macro F1 0.565 and 0.564).
3. **The conv1d stem is more even across signers.** Its SD is 0.085 against 0.153, and its worst signer
   scores 0.379 against 0.284. Its seeds also agree more closely (see the whiskers in the figure).
4. **Left-handed signers are hard for the plain Transformer.** Mean macro F1 for Amy and Ernest against the
   five right-handed signers: BiLSTM 0.336 / 0.397, linear 0.290 / 0.559, conv1d 0.386 / 0.493. The linear
   model loses most on the two left-handed people. Training has one left-handed signer in rounds 1, 4, 6
   and 7 (Amy is the test or validation signer there), and two in rounds 2, 3 and 5. Ablation 3f (mirroring) tests this directly.
5. **The hardest signs are made at the face:** Pil, Hidung, Gigi, Bibir, Mata, Lidah, Mulut (per-sign F1
   0.09 to 0.23 for conv1d). They differ mainly in which part of the face the finger touches. The model
   has no face landmarks, only the few face points of the pose. This is a likely cause, not a proven one.
6. **Most confused pairs** (counts summed over 3 seeds): Jururawat / Demam (BiLSTM 50, linear 40,
   conv1d 29), Kulit / Tulang (47, 34, 41), Bengkak / Krim (linear 33, conv1d 26), Jantung / Asma
   (BiLSTM 40). **Perut / Sakit perut** was confused 14, 12 and 3 times: not among the top 10.
7. **Missing hands go with errors for Albert and Sue_mum.** For conv1d, the moving hand is missing in
   20.5% of the frames of Albert's wrong clips against 15.4% of his correct ones, and 22.3% against 12.2%
   for Sue_mum. For the other signers the rates are almost equal, so missing hands explain only part of
   the errors.
8. **Overfitting to the training signers:** training accuracy is 0.88 (BiLSTM) and 0.93 to 0.94
   (Transformers), against 0.45 to 0.55 on new signers. The validation loss stops falling after about
   20 to 40 epochs while the training loss keeps falling (training curves figure). The best epochs had a
   median of 55, 67 and 55 (BiLSTM, linear, conv1d).

### Limits
- Each test signer has about 120 clips (3 per sign), so per-sign F1 for one signer is very noisy. The
  per-sign and confusion tables add up all 7 signers and 3 seeds.
- The validation signer is one person, and its macro F1 jumps by up to 0.1 between epochs, so the epoch
  that is kept is partly luck. This adds to the spread between seeds.
- `train_seconds` comes from 6 runs at once and includes both learning rates. Exp 4 measures speed alone.
- The 3 tests above are not corrected for multiple comparisons.

## Phase 3, Exp 3: ablations on the proposed model (seed 0)

### What was run
- The conv1d Transformer from Exp 1 with one change at a time, all 7 LOSO rounds, seed 0, the same
  two learning rates and the same budget. 42 runs, no failures (21 December 2026, 06:08 to 08:13,
  6 at a time; this includes the family check below).
- The reference is the Exp 1 conv1d run with the same seed (mean test macro F1 0.475). The same model
  trained with seeds 0, 1 and 2 gives means of 0.475, 0.453 and 0.458, so a change in the mean
  smaller than about **0.02 is within seed noise**.
- Commands: `src/train.py --config configs/exp3*.yaml --seeds 0 --workers 6`, then
  `src/ablation.py --ablations ... --out exp3`. Table: `results/tables/exp3_ablation.md`.

### Test macro F1 per held-out signer

| Setup | Amy | Albert | Choo | Ernest | Joel | Sue | Sue_mum | Mean | Change | Better / worse | p | Val change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Proposed (conv1d, seed 0) | 0.407 | 0.424 | 0.530 | 0.391 | 0.501 | 0.666 | 0.402 | 0.475 | | | | |
| 3a no shoulder normalisation | 0.290 | 0.350 | 0.396 | 0.211 | 0.445 | 0.429 | 0.302 | 0.346 | **−0.128** | 0 / 7 | 0.016 | −0.100 |
| 3b no augmentation | 0.285 | 0.464 | 0.498 | 0.445 | 0.443 | 0.520 | 0.419 | 0.439 | −0.035 | 3 / 4 | 0.375 | −0.031 |
| 3c hands only (no body) | 0.436 | 0.480 | 0.709 | 0.382 | 0.685 | 0.795 | 0.648 | 0.591 | **+0.116** | 6 / 1 | 0.031 | +0.101 |
| 3d plus velocity | 0.425 | 0.348 | 0.595 | 0.336 | 0.601 | 0.582 | 0.422 | 0.473 | −0.002 | 4 / 3 | 1.000 | +0.039 |
| 3e zero-fill only | 0.404 | 0.431 | 0.517 | 0.314 | 0.464 | 0.650 | 0.446 | 0.461 | −0.014 | 2 / 5 | 0.375 | −0.008 |
| 3f mirroring (flip) | 0.480 | 0.538 | 0.539 | 0.627 | 0.536 | 0.675 | 0.454 | 0.550 | **+0.075** | 7 / 0 | 0.016 | +0.109 |

"Val change" is the change in mean validation macro F1. It is computed without the test signers, so it
shows whether the validation signers would have pointed the same way.

### What we see
1. **Shoulder normalisation matters most** (3a: −0.128, worse for all 7 signers). Without it, the
   model sees where each person stands in the picture and how big they are, which says nothing
   about the sign.
2. **Mirroring fixes the left-handed problem** (3f: +0.075, better for all 7 signers). Mean macro F1
   for the two left-handed signers rises from 0.399 to 0.553 and for the five right-handed signers
   from 0.505 to 0.548: the gap between them disappears. Ernest gains the most (0.391 to 0.627). This
   supports the Exp 1 idea that handedness caused part of the errors.
3. **Leaving out the body points helps** (3c: +0.116, better for 6 of 7 signers), which we did not
   expect. The hands are still placed relative to the shoulders, so the model still knows where the
   hands are. A likely reason: the 33 body points (posture, arms, face points) differ from person to
   person and let the model learn the training signers instead of the signs. This is an explanation,
   not a proof. The gain is mostly for right-handed signers (0.505 to 0.664); the left-handed ones
   stay at 0.409. So 3c and 3f seem to fix different problems.
4. **Augmentation helps a little** (3b: −0.035 without it, but only 4 of 7 signers worse, p = 0.38).
   Without augmentation, training accuracy rises to 0.98, so the model overfits more.
5. **Velocity features do nothing for new signers** (3d: −0.002). They helped on the validation
   signers (+0.039), but not on the test signers. A negative result.
6. **Interpolation and presence flags make almost no difference** (3e: −0.014, within seed noise). After
   Phase 1 we know hands are missing in only about 10% of frames, and most gaps are short, so there
   is little to repair.

### Limits
- One seed per ablation. 3a, 3c and 3f are far beyond the seed noise and agree with the validation
  signers. 3b, 3d and 3e are not, so we report them as "no clear effect".
- Six tests, not corrected for multiple comparisons. With 7 signers the smallest possible p is 0.016.
- The changes were tested one at a time; 3c and 3f together are tested in 3h below.

## Phase 3, family check (rounds 6 and 7, conv1d, seeds 0 to 2)
Sue and Sue_mum are presumably daughter and mother. If family members sign alike, having one in
training could make the other look easier. Each was tested with the other removed from training.

| Test signer | Removed from training | With (mean of 3 seeds) | Without | Change | Change per seed |
|---|---|---|---|---|---|
| Sue | Sue_mum | 0.606 | 0.554 | −0.053 | −0.118, +0.055, −0.095 |
| Sue_mum | Sue | 0.416 | 0.456 | +0.040 | +0.063, +0.021, +0.036 |

- **No consistent family effect.** Sue scores a little lower without her mother, but one of the
  three seeds goes the other way. Sue_mum scores slightly higher without her daughter.
- Removing a signer also removes 119 to 120 training clips (598 to 479), so a drop could come from
  less data rather than from the family link. The two effects cannot be separated with these runs.
- Conclusion: the family link does not make the 7-signer average look clearly better. Rounds 6 and 7
  are reported both ways in `results/tables/family_check.md`.

## Phase 3, extra ablation 3h: hands only + mirroring (seed 0)
Added after Exp 3 showed that 3c and 3f help different signers. Config `configs/exp3h_hands_only_flip.yaml`,
7 runs, 21 December 2026, 09:29 to 09:56.

| Setup | Amy | Albert | Choo | Ernest | Joel | Sue | Sue_mum | Mean | Change | Better / worse | p | Val change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Proposed (conv1d, seed 0) | 0.407 | 0.424 | 0.530 | 0.391 | 0.501 | 0.666 | 0.402 | 0.475 | | | | |
| 3c hands only | 0.436 | 0.480 | 0.709 | 0.382 | 0.685 | 0.795 | 0.648 | 0.591 | +0.116 | 6 / 1 | 0.031 | +0.101 |
| 3f mirroring | 0.480 | 0.538 | 0.539 | 0.627 | 0.536 | 0.675 | 0.454 | 0.550 | +0.075 | 7 / 0 | 0.016 | +0.109 |
| **3h hands only + mirroring** | 0.628 | 0.503 | 0.737 | 0.609 | 0.640 | 0.754 | 0.606 | **0.640** | **+0.165** | 7 / 0 | 0.016 | +0.172 |

- **The two gains mostly add up:** +0.165 against +0.116 and +0.075 alone. Mean accuracy 0.687, top-5
  accuracy 0.903. Every signer improves, and the validation signers agree (+0.172).
- Left-handed signers 0.619, right-handed 0.648: the handedness gap is almost gone.
- Albert gains least (0.503). He has the most missing hands, which neither change addresses.
- The setup was found by looking at LOSO test results (the ablations), so its score is a little optimistic
  as an estimate for new people. The validation signers point the same way, which makes a pure test-set
  accident unlikely.

### 3h with seeds 0, 1 and 2 (21 more runs: seeds 1 and 2 added on 21 December 2026)

| Model (3 seeds) | Amy | Albert | Choo | Ernest | Joel | Sue | Sue_mum | Mean | SD |
|---|---|---|---|---|---|---|---|---|---|
| Transformer conv1d (Exp 1) | 0.393 | 0.424 | 0.546 | 0.379 | 0.471 | 0.606 | 0.416 | 0.462 | 0.085 |
| **3h hands only + mirroring** | 0.581 | 0.521 | 0.691 | 0.632 | 0.693 | 0.755 | 0.574 | **0.635** | 0.082 |

- Mean over the signers per seed: 0.640, 0.641 and 0.626, so the result is not one lucky seed.
- Accuracy 0.686 (Exp 1 conv1d 0.523), top-5 accuracy 0.903 (0.786).
- Wilcoxon against the Exp 1 conv1d model: +0.173, better for 7 of 7 signers, p = 0.016 (the smallest
  possible with 7 signers). Against the Exp 1 linear Transformer: +0.153, 7 of 7, p = 0.016.
- Left-handed signers 0.606, right-handed 0.647 (Exp 1 conv1d: 0.386 and 0.493).
- Median best epoch 66 (range 38 to 148) over the 21 runs.
- **Still hard: signs made at the face.** Per-sign F1: Gigi 0.05, Mulut 0.18, Hidung 0.27, Mata 0.40,
  Lidah 0.40, Bibir 0.41. Most confused pairs: Hidung / Lidah 27, Hidung / Mulut 23, Bengkak / Krim 23,
  Bibir / Mulut 22, Kulit / Tulang 21 (3 seeds added). Hands-only input has no face points at all, so
  these signs can only be told apart by the hand position relative to the shoulders. Face landmarks
  are out of scope (CLAUDE.md), so this is a known limit. Perut / Sakit perut: 12 confusions.
- Tables: `results/tables/exp3h_*`.

## Phase 3, Exp 2: seen signers (Kaggle split) against unseen signers (LOSO)

### What was run
- The BiLSTM and the conv1d Transformer with exactly the Exp 1 settings, trained on the Kaggle split,
  where all 7 signers are in both training and test. Seeds 0 to 2, 6 runs, 21 December 2026.
- The Kaggle split has no validation part. 15% of the Kaggle training clips (stratified by sign, the same
  clips for every run) were kept aside to choose the learning rate and the epoch: 575 training, 102
  validation and 160 test clips. The Kaggle test clips are used only once, at the end.
- Commands: `src/seen_signers.py --config configs/exp1_bilstm.yaml configs/exp1_transformer_conv1d.yaml
  --seeds 0 1 2 --workers 6`, then `src/seen_vs_unseen.py --models bilstm transformer_conv1d --out exp2`.

### Results (test macro F1)

| Model | Seen signers (Kaggle split, mean of 3 seeds) | Unseen signers (LOSO, mean of 7 signers) | Drop |
|---|---|---|---|
| BiLSTM | 0.837 (seed SD 0.015) | 0.380 (signer SD 0.072) | **−0.457** |
| Transformer (conv1d) | 0.846 (seed SD 0.012) | 0.462 (signer SD 0.085) | **−0.384** |

Accuracy: 0.846 against 0.452 (BiLSTM), 0.854 against 0.523 (Transformer).
Accuracy per signer: `results/tables/exp2_accuracy_per_signer.md`. Each signer has only 15 to 28 Kaggle
test clips, so these numbers are rough.

### What we see
1. **New people are much harder.** Both models lose about 0.4 to 0.46 macro F1 when the signer was not
   in training. A random clip split like the Kaggle one gives a far too optimistic picture of how a
   model would work for a new person. This is why LOSO is the main test.
2. **On seen signers the two models are equal** (0.837 and 0.846). The Transformer's advantage appears
   only on new signers (0.462 against 0.380), so the difference between the models is about
   generalising to new people, not about learning the signs.
3. In the Kaggle split, the other takes of the same sign by the same person are usually in training, so
   the test clips are close copies of training clips. Training accuracy reaches 0.99 to 1.00.

## Phase 3, Exp 4: size and speed (CPU)

### What was run
- `src/efficiency.py --configs exp1_bilstm exp1_transformer_linear exp1_transformer_conv1d
  exp3h_hands_only_flip --raw data/raw --threads 4`, with nothing else running.
- Laptop: AMD Ryzen 7 7435HS (8 cores), PyTorch 2.16 on the CPU, 4 threads.
- Time per clip: median of 100 runs at batch size 1, after 20 warm-up runs. Training time: round 1
  (test Amy) trained alone, both learning rates included, as in every other run.
- MediaPipe: 14 clips (2 per signer) extracted one at a time.

### Results

| Model | Parameters | File (MB) | Preprocessing (ms per clip) | Model (ms per clip) | Training round 1 (s, 2 learning rates) | Epochs in round 1 |
|---|---|---|---|---|---|---|
| BiLSTM | 709,160 | 2.85 | 0.87 | 2.51 | 487 | 128 |
| Transformer (linear) | 303,912 | 1.23 | 0.87 | 1.25 | 357 | 73 |
| Transformer (conv1d) | 469,928 | 1.90 | 0.87 | 1.85 | 363 | 96 |
| 3h conv1d, hands only + mirroring | 406,568 | 1.65 | 0.88 | 1.86 | 303 | 65 |

**MediaPipe keypoint extraction:** median 5.5 s per clip, 60 ms per frame (1 clip at a time). In
Phase 1 (2 clips at a time) it was 6.1 s per clip.

### What we see
1. **All models are small and fast:** under 1M parameters, under 3 MB, and 1 to 2.5 ms per clip.
2. **MediaPipe is the bottleneck.** Extracting the keypoints takes about 5.5 s per clip, roughly 2,000
   to 4,000 times longer than the model. A 3-second clip (90 frames at 30 fps) takes about 5.5 s to
   process, so the full pipeline runs at about half real-time speed on this laptop. This matters for the
   prototype: the user will wait about 5 to 10 seconds per clip, almost all of it for MediaPipe.
3. The BiLSTM is the largest and slowest model and also the least accurate. The linear Transformer is
   the smallest and fastest. The difference between the Transformers (0.6 ms) is too small to matter
   next to MediaPipe.
4. Training times depend on how many epochs early stopping allows, so they are only a rough guide.

## Phase 3 conclusions
1. **Unseen signers are the real difficulty.** Seen signers: about 0.84 macro F1. Unseen signers:
   0.38 to 0.46 for the Exp 1 models (Exp 2).
2. **Transformers beat the BiLSTM on unseen signers** (Exp 1), but the proposed **conv1d stem was
   not better than a plain linear stem** (0.462 against 0.483, p = 0.69). It was more even across
   signers. We report this as a negative result.
3. **The input matters more than the architecture.** Shoulder normalisation (−0.128 without it),
   mirroring (+0.075) and hands-only input (+0.116) each change the score more than the choice of
   model. Together, mirroring and hands only raise the conv1d model to **0.635 ± 0.082** (3 seeds).
4. **No clear effect** from velocity features, interpolation with presence flags, or the family link.
5. **Remaining weaknesses:** signs at the face (no face landmarks), Albert (most missing hands), and
   MediaPipe speed.
6. **Proposed final model for Phase 4:** the 3h setup (conv1d Transformer, hands only, mirroring),
   trained on all 7 signers for 66 epochs (the median best epoch of its 21 LOSO runs) with learning
   rate 0.0005 (chosen in 12 of the 21 runs).

## Phase 4: final model and prototype

### Final model
- Setup 3h (conv1d Transformer, hands only, mirroring), trained on all 837 clips of all 7 signers.
- 66 epochs (median best epoch of the 21 LOSO runs of 3h), learning rate 0.0005 (chosen in 12 of the 21
  runs), seed 0, same schedule as the LOSO runs (10-epoch warm-up, cosine over 200 epochs), stopped at
  epoch 66. No early stopping, because no signer is left over for validation.
- `src/train_final.py --config configs/exp3h_hands_only_flip.yaml --out app/model/final_model.pt`:
  208 s on 4 threads, 406,568 parameters, 1.65 MB. Training accuracy 0.925: this only shows that
  training worked. **The expected score on a new signer is the LOSO estimate, 0.635 ± 0.082 macro F1.**

### Prototype (`app/app.py`, Flask 3.1.3)
- `python app/app.py`, then http://127.0.0.1:5000. Upload one `.mp4`. The page shows the clip, the top 3
  signs in Malay and English with confidence bars, the MediaPipe time and the model time separately,
  and a warning if a hand was found in fewer than 50% of the frames.
- It uses the training code itself: `extract_clip` from `src/extract_keypoints.py` and `clip_to_features`
  from `src/preprocess.py`. Checked on Ernest_9_c: a fresh extraction in the app gives exactly the
  cached training keypoints and exactly the same model input.

### Checks (21 December 2026)

| Clip | Correct sign | App's top sign | Confidence | Warning | MediaPipe | Model |
|---|---|---|---|---|---|---|
| Amy_31_a | Sakit perut | Sakit perut | 97.1% | no | 5.4 s | 9 ms |
| Albert_40_b | Perut | Perut | 94.6% | no | 5.8 s | 5 ms |
| Ernest_9_c | Bibir | Gigi (Bibir 3rd, 19.0%) | 22.5% | no | 5.0 s | 10 ms |
| Sue_mum_31_a (in the browser) | Sakit perut | Sakit perut | 97.2% | no | 6.8 s | 12 ms |
| Albert_24_C | Batuk | Batuk | 92.6% | **yes** | | |
| Albert_35_c | Kecemasan | Kecemasan | 96.6% | no | | |

- A non-.mp4 upload is refused with a message (HTTP 400).
- **These clips were part of the final model's training data,** so they show that the app works, not how
  accurate it is. Even so, the face sign Bibir was not recognised, which matches the LOSO finding.
- The model time in the app (5 to 12 ms) includes preprocessing and the first-call overhead of a web
  request; Exp 4 measured 1.9 ms for the model alone.

### New-signer test (21 December 2026)
A team member, who is not one of the 7 dataset signers, recorded 6 clips with a phone and uploaded them
to the app: three of *Tulang* (bone, sign 16), two of *Lidah* (tongue, sign 12) and one of *Jantung*
(heart, sign 20). The team member confirmed which sign each clip shows.

| Clip | Correct sign | Top 3 from the app | Hands seen | Top 1 / top 3 |
|---|---|---|---|---|
| 1 | Tulang (bone) | Kulit 43.7%, **Tulang 18.9%**, Batuk 14.7% | 36% (warning) | no / yes |
| 2 | Lidah (tongue) | Gigi 54.0%, Pil 12.0%, Sakit tekak 9.5% | 25% (warning) | no / no |
| 3 | Lidah (tongue) | **Lidah 37.0%**, Mata 24.9%, Hidung 19.7% | 100% | yes / yes |
| 4 | Tulang (bone) | Kulit 57.4%, **Tulang 34.7%**, Jari 0.8% | 99% | no / yes |
| 5 | Tulang (bone) | Kulit 75.2%, **Tulang 19.0%**, Sakit Kepala 0.4% | 100% | no / yes |
| 6 | Jantung (heart) | **Jantung 86.1%**, Bahu 5.9%, Sakit Pinggang 0.8% | 100% | yes / yes |

- **2 of 6 correct as the top sign, 5 of 6 in the top 3.** Six clips of three signs from one person are far
  too few to estimate accuracy; the LOSO estimate (0.635 macro F1, 0.903 top-5 accuracy) remains the measure.
- **All three bone clips were read as Kulit (skin), with Tulang second.** Kulit / Tulang is one of the most
  confused pairs in every LOSO experiment (for example 41 confusions for conv1d in Exp 1, 21 for 3h), so
  the app fails in the way the benchmark predicts.
- **Tongue was recognised when the hands were visible** (clip 3), although Lidah is one of the weakest
  signs in LOSO (per-sign F1 0.40 for 3h). The other choices were also face signs (Mata, Hidung).
- **The only complete miss (clip 2) had a hand in just 25% of the frames,** and the app warned about it.
  Both warned clips (1 and 2) came out wrong at the top, and the only top-3 miss is one of them.
- The phone clips differ from the dataset: portrait 464 x 832 instead of landscape 1920 x 1080, 60 fps
  instead of 30, and 4.5 to 7 s long instead of about 3 s. Preprocessing corrects for the picture shape and
  frame rate. A longer clip with rest before or after the sign leaves fewer of the 32 frames for the
  sign itself; trimming clips to the sign is a likely improvement (not tested). In portrait, the hands
  leave the picture more easily, which probably explains the two warnings.

### New-signer test, second session (21 December 2026)
The same team member recorded more clips in landscape, with the whole upper body and the resting hands in
the picture (832 x 464 or 1280 x 720, 60 fps, 2.3 to 4.2 s), and confirmed the sign of each. Run with the
app's own `recognise()` on the current final model. A 15.6 s clip with no single clean sign was left out.

| Clip | Correct sign | Top 3 from the app | Hands seen | Top 1 / top 3 |
|---|---|---|---|---|
| 7 | Hidung (nose) | Mulut 21.2%, **Hidung 19.9%**, Pil 14.7% (not sure) | 100% | no / yes |
| 8 | Lidah (tongue) | **Lidah 66.6%**, Hidung 6.2%, Mulut 5.5% | 100% | yes / yes |
| 9 | Kulit (skin) | **Kulit 63.4%**, Tulang 16.1%, Gatal-Gatal 9.9% | 100% | yes / yes |
| 10 | Kecemasan (emergency) | **Kecemasan 66.1%**, Mengandung 6.5%, Kesakitan 6.3% | 100% | yes / yes |
| 11 | Hidung (nose) | Sakit tekak 75.9%, Gigi 3.7%, Pil 2.3% | 100% | no / no |
| 12 | Lidah (tongue) | Sakit tekak 69.3%, Gigi 11.6%, Bibir 4.4% | 100% | no / no |

- Second session: 3 of 6 top 1, 4 of 6 top 3. Both sessions together: **5 of 12 top 1, 9 of 12 top 3**.
- Signs away from the face (Jantung, Kulit, Kecemasan) were right at 63% or more. Of 6 face-sign clips
  (Lidah, Hidung), 2 were right at the top. Clips 11 and 12 were wrong with high confidence (Sakit tekak),
  so the "not sure" rule did not catch them; the final model reads only the hands.
- "Not sure" flagged 3 of the 12 clips (one right, two with the right sign second); 4 of the 9 plain
  answers were right.
- Hands were found in every frame of every second-session clip, against 25% and 36% for the two warned
  clips of the first session: filming the whole upper body helps.
- Cropping the bottom 15 to 22% of first-session clips moved the resting hands out of the picture and
  changed the answers (Jantung became Sakit perut, Lidah became Pil): the whole upper body must be in view.

### "Not sure" message (21 December 2026)
- `src/confidence_check.py` reads the saved validation and test predictions of the final setup's LOSO
  runs (7 rounds x 3 seeds; 2,514 validation and 2,511 test clips). Nothing is retrained.
- Rule: the app answers plainly only if the top sign's probability is at least a threshold. The threshold
  is the lowest value (steps of 0.05) at which plain answers are right at least 85% of the time on the
  **validation** signers: **0.45**. The test signers are used only to report the result.
- On the unseen test signers at 0.45: 79.8% of clips are answered plainly and 79.0% of those are right
  (68.6% for all clips). The "not sure" clips are right 27.4% of the time, and the right sign is in their
  top three 56.2% of the time.
- The 85% target is **not** reached on the test signers (79%): the validation signers are easier than
  the test signers (accuracy 76% against 69%). We report this rather than move the threshold, because
  changing it after looking at the test signers would be tuning on them.
- The model's confidence is already well calibrated: expected calibration error 0.042 (validation) and
  0.033 (test).
- Caveat: the threshold comes from the LOSO models; the final model is trained on all 7 signers and may be
  somewhat more confident on new people.
- On the 6 phone clips of the new-signer test, the rule flags 2 clips as not sure (one wrong, one right).
  Of the 4 plain answers, 1 is right, so it does not fix the gap for this signer.
- Outputs: `results/tables/confidence_check.{csv,md}`, `results/tables/confidence_threshold.json`,
  `results/figures/confidence_check.png`. Test: `test_not_sure_threshold_uses_validation_only`.

### Manual test of the full app by a team member (21 December 2026)
- A team member ran the current app (`python app/app.py`) and uploaded a new phone clip (60 fps, 172
  frames). The top answer was Mulut at 21.2%, with Hidung 19.9% and Pil 14.7%; extraction took about 11 s
  and the model about 11 ms.
- All five checks worked: the "Not sure" box appeared above the top three (21% is below the 0.45
  threshold); the track record flagged Hidung as a close call; "This one" added the sign to the
  consultation list; Copy summary put the summary on the clipboard; Print showed only the consultation
  list; Clear list asked for confirmation and emptied the list.
- With this, every part of the prototype has been tested at least once.
- Note: three old copies of the app were still listening on port 5000 at first, and the browser reached
  the oldest one, so the first upload showed the old page. They were stopped and the app restarted.
