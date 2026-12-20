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
