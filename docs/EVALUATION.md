# Evaluation protocol and results

Every number here was read from a file in [`results/`](results/). Results of different kinds (held-out, leave-one-clip-out, in-sample) are never mixed.

## 1. Data splits and leakage prevention

| Step | Rule |
|---|---|
| Exact duplicates | SHA-256 of each video file; duplicates removed (2 found in the new classes) |
| Near-duplicates | Grouped if dHash ≤ 6 bits on 3 sampled frames, or mean CNN-feature cosine ≥ 0.985; a group never straddles train/test |
| Label conflicts | A clip whose near-duplicate group contains another class is excluded and reported |
| Split | Group-aware, stratified: ~20 % of groups → TEST (used once per seed), 80 % → DEV |
| Epoch choice | 5-fold group cross-validation on DEV only; 52 epochs selected (CV balanced accuracy 0.609) |
| Own clips | Leave-one-clip-out (13 folds × 3 seeds = 39 training runs); a clip is never in its own training set |
| Pre-registration | Protocol and pass/fail gates written before training; file hash recorded in [`prereg_hashes.txt`](results/prereg_hashes.txt) |
| Too little pose | Clips with < 15 valid pose frames dropped (10 clips) |

Data audit output: [`data_audit.json`](results/data_audit.json). Protocol: [`PROTOCOL_five_class_v1.md`](results/PROTOCOL_five_class_v1.md).

## 2. Pre-registered gates for the final model (`five_class_v1`)

| Gate | Threshold | Result | Pass |
|---|---|---|---|
| Own clips, leave-one-clip-out | ≥ 9 / 13 | 10 / 13 | yes |
| Public TEST, 5-class balanced accuracy | ≥ 0.55 | 0.616 (95 % CI 0.54–0.69) | yes |
| Public TEST recall, straight drive | ≥ 0.5 | 0.65 | yes |
| Public TEST recall, defensive shot | ≥ 0.5 | 0.77 | yes |

## 3. Public held-out TEST (n = 165, 3-seed mean)

Accuracy 0.618 · balanced accuracy 0.616 · macro-F1 0.618. Per seed: 0.555 / 0.617 / 0.550 balanced accuracy — seed variance is large, which is why the app averages three seeds.

| True \ Predicted | cover | pull | square cut | straight | defense |
|---|---|---|---|---|---|
| cover (34) | **20** | 1 | 5 | 3 | 5 |
| pull (32) | 3 | **18** | 5 | 2 | 4 |
| square cut (31) | 3 | 2 | **16** | 2 | 8 |
| straight (34) | 5 | 1 | 2 | **22** | 4 |
| defense (34) | 1 | 0 | 3 | 4 | **26** |

Main confusion: square cut → defensive shot (8 of 31). A likely reason: the dataset's defensive class mixes front- and back-foot blocks, and a back-foot block resembles a short square cut in pose alone.

**Uncertainty rule** (top score < 0.5 or seeds disagree): 73 / 165 clips flagged. Accuracy 0.75 on unflagged clips vs 0.45 on flagged ones; the rule removes 40 of 63 wrong answers. The app withholds shot-specific advice for flagged clips.

## 4. Own phone clips (n = 13, leave-one-clip-out)

10 / 13 correct (per seed 9, 11, 10). Only cover, pull and square cut exist on this camera, so **this is not a five-class accuracy**. Recording format is partly confounded with class (3 of 5 covers are 30 fps 1080p; every pull and square cut is 60 fps 4K).

## 5. Earlier models (kept for honesty)

| Model | Result | Type |
|---|---|---|
| Phase-1 Random Forest, single frames | 61.8 % | Frame-level random split — leaky |
| CNN (MobileNetV2) + LSTM + SVC fusion | 16 / 17 (94.1 %) | Held-out split of the same 51 broadcast videos |
| Same model on own clips | 5 / 13, all predicted "cover", balanced accuracy 0.33 | Own footage, never trained on |
| Same model on public test | balanced accuracy 0.30 | Held-out public |
| 3-class pose LSTM (own_domain_v2), own clips | 10 / 13, balanced accuracy 0.78 (CI 0.53–1.0) | Leave-one-clip-out |

Details: [`SHOT_EXPERIMENTS_20261026.md`](results/SHOT_EXPERIMENTS_20261026.md), [`OWN_DOMAIN_V2_REPORT_20261027.md`](results/OWN_DOMAIN_V2_REPORT_20261027.md).

## 6. Movement timing

Seven own clips were annotated by hand (one annotator) for four events. Tolerance 100 ms. Source: [`timing_validation_v21.txt`](results/timing_validation_v21.txt).

| Event | Deployed v1 detector | Final (stabilisation + identity filter) |
|---|---|---|
| Peak hand speed | 2 / 7, MAE 550 ms | **4 / 7, MAE 167 ms** |
| Stride complete | 0 / 7 (2 detected) | 3 / 7 (4 detected), MAE 92 ms |
| Stride start | 0 / 7 (2 detected) | 2 / 7 (5 detected), MAE 307 ms |
| Downswing onset | 0 / 7 (4 detected) | 1 / 7 (6 detected), MAE 211 ms |

Only peak hand speed is used in coaching text. One annotation (pull2 stride complete at frame 202 of 203) looks wrong; 6 clips are not annotated.

## 7. Kalman / RTS smoothing

On the 13 own clips: jitter −9 %, acceleration −17 %, jerk −21 %. Against a semi-synthetic reference, joint-angle error fell for lead elbow (13 / 13 clips), front knee (13 / 13) and back knee (12 / 13), but rose for the back elbow on 4 clips (up to +18 %), so that angle stays unfiltered. The shot model, timing and balance all use the raw pose.

## 8. Processing time (Intel i5-1135G7 laptop, 7.7 GB RAM, CPU only)

| Clip | Before single-pass refactor | After |
|---|---|---|
| pull2 (4K, 60 fps, 3.4 s) | 78.6 s | 47.3 s |
| pull1 (4K, 60 fps, 3.9 s) | 76.7 s | 52.3 s |
| cover3 (1080p, 30 fps, 1.7 s) | 10.7 s | 13.6 s (slower) |

Decoding 4K video dominates. Source: [`benchmark_pc_20261116.txt`](results/benchmark_pc_20261116.txt).

## 9. Not yet validated

- A second annotator for timing; annotations for the 6 remaining clips.
- Balance verdicts against a qualified coach.
- Any webcam footage (the quick-capture path works end-to-end but its accuracy is unknown).
- A user study of the feedback wording.
- No training/validation loss curves were logged for the final model — only per-epoch CV balanced accuracy ([`cv_epochs.json`](results/cv_epochs.json)).
