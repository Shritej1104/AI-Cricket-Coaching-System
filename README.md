# AI Cricket Coaching System

Pose-based cricket batting analysis from a single video: MediaPipe pose estimation, an LSTM shot classifier, movement-timing and balance measurements, and rule-based coaching feedback that states how much each finding can be trusted.

M.Tech project, Automation and Robotics, DIAT-DRDO Pune (2026). Author: Shritej Magare.

<p align="center">
  <img src="docs/images/demo_cover1_skeleton.gif" width="240" alt="Pose skeleton tracked through a cover drive recorded in a net session">
  &nbsp;&nbsp;
  <img src="docs/images/timing_estimate_cover1.png" width="520" alt="Hand-speed curve with the detected peak and its error band">
</p>

**What it does today:** record a shot (or load a clip) → analyse it offline → get the shot type, a movement-timing estimate, a balance check against your own previous shots, and written + spoken feedback in an HTML report.
**What it does not do:** live coaching while you bat, ball tracking, or early/late judgement of bat–ball contact. These were explored and are either not implemented or not validated (see [Limitations](#limitations)).

---

## Results at a glance

| Measurement | Result | How it was measured |
|---|---|---|
| Shot type, 5 classes, public broadcast clips | **Balanced accuracy 0.616** (95 % CI 0.54–0.69), macro-F1 0.618, n = 165, chance = 0.20 | Held-out test set, group-aware split, used once |
| Shot type, own phone clips (cover / pull / square cut) | **10 / 13 correct** (per seed: 9, 11, 10) | Leave-one-clip-out, 39 training runs |
| Uncertainty flag | Accuracy 0.75 on unflagged vs 0.45 on flagged clips (73 / 165 flagged) | Public test set |
| Movement timing (peak hand speed) | 4 / 7 within 100 ms, mean absolute error 167 ms | 7 hand-annotated own clips, one annotator |
| Unit tests | 18 / 18 pass (`pytest`), no models or video needed | This repository |
| End-to-end system tests | 29 / 29 pass on the target laptop (24–25 Nov 2026) | `tests/integration`, needs local models and clips |

Small numbers, stated honestly: the own-camera data is **13 clips of one batter from one session**. See [docs/EVALUATION.md](docs/EVALUATION.md) for the full protocol and every number's source file.

---

## Problem and motivation

Club and school cricketers rarely get frame-by-frame feedback. A phone on a tripod can record every net session, but turning that video into useful feedback needs: (1) robust body tracking on low-quality footage, (2) recognising which shot was played, (3) measuring *when* and *how* the body moved, and (4) wording feedback a player can act on — without claiming more certainty than the measurement supports.

## System architecture

```mermaid
flowchart LR
    A[Video file or<br/>webcam recording] --> B[Single decoding pass<br/>OpenCV, decoder timestamps]
    B --> C[MediaPipe BlazePose<br/>33 landmarks per frame]
    C --> D[Camera-motion stabilisation<br/>+ identity filter]
    D --> E[Shot model<br/>30x66 pose windows<br/>3-seed LSTM + mirror TTA]
    D --> F[Timing<br/>hand-speed peak, VFR resampling]
    D --> G[Balance<br/>follow-through sway vs<br/>personal baseline]
    D --> H[Kalman / RTS smoother<br/>descriptive trajectories only]
    E --> I[Coach rules<br/>evidence-tagged facts]
    F --> I
    G --> I
    H --> I
    I --> J[Written + spoken feedback<br/>HTML report, Gradio app]
```

| Stage | Module | Key details |
|---|---|---|
| Decoding | [`cricket_final/video_pass.py`](src/cricket_final/video_pass.py) | One pass; real frame timestamps (`CAP_PROP_POS_MSEC`) |
| Pose | `video_pass.py` | MediaPipe BlazePose 0.10.9, model complexity 1, video mode |
| Clean-up | [`cricket_final/pipeline.py`](src/cricket_final/pipeline.py) | Shi–Tomasi + Lucas–Kanade camera-motion estimate (RANSAC similarity); drops frames where the tracked person jumps |
| Features | [`cricket_v2/pose_features.py`](src/cricket_v2/pose_features.py) | Hip-centred, torso-scaled pixel coordinates (30 frames × 66 values), so zoom and framing do not matter; left/right mirror for handedness |
| Shot model | [`cricket_final/shot_models.py`](src/cricket_final/shot_models.py) | LSTM(64) → Dropout → LSTM(32) → Dense(32) → BN → Dense(5); 3 seeds averaged; "uncertain" if top score < 0.5 or seeds disagree |
| Timing | [`cricket_final/timing_v3.py`](src/cricket_final/timing_v3.py) | Hand-speed peak with robust (MAD) threshold; variable-frame-rate clips resampled to an even grid |
| Balance | [`cricket_final/balance.py`](src/cricket_final/balance.py) | Hip sway after the peak, compared with the player's own clips (leave-one-out by file hash) |
| Smoothing | [`cricket_final/pose_filter.py`](src/cricket_final/pose_filter.py) | Constant-velocity Kalman filter + RTS smoother; used only where it measurably helped |
| Coaching | [`cricket_final/coach.py`](src/cricket_final/coach.py), [`coach_phrasing.py`](src/cricket_final/coach_phrasing.py) | Observation → Mistake → Why → Correction → Cue; every sentence tagged MEASURED, ESTIMATE or COACHING CONVENTION |
| Interface | [`cricket_final/gradio_app.py`](src/cricket_final/gradio_app.py) | Three tabs: video analysis, quick capture (record then analyse), session history |

<p align="center"><img src="docs/images/coach_feedback_cover1.png" width="720" alt="Coach feedback section of the generated report, with evidence tags"></p>

## Model development: what changed and why

The project's most useful lesson was an evaluation failure, found and fixed:

1. **Phase 1 (Apr 2026):** Random Forest on single-frame landmarks — 61.8 % accuracy, but on a random *frame-level* split, so frames of the same video sat in both train and test (leaky).
2. **CNN + LSTM fusion (mid-2026):** reported 16 / 17 (94 %) on a held-out split — of the *same 51 broadcast videos*.
3. **Reality check (Oct 2026):** on 13 clips recorded with my own phone, that model predicted "cover" for all 13 (balanced accuracy 0.33 = chance). A read-only provenance audit found visually near-identical clips (edits of the same broadcast footage) on both sides of the split, an LSTM whose output had collapsed to a near-constant, and a camera-domain gap between broadcast and phone footage.
4. **Fix:** group-aware splits with SHA-256 and perceptual-hash duplicate grouping, camera-independent pose normalisation, a pre-registered evaluation protocol with pass/fail gates fixed before training, leave-one-clip-out on own footage, and bootstrap confidence intervals.
5. **Final model (`five_class_v1`, Nov 2026):** passed all pre-registered gates (results above).

## Evaluation

<p align="center">
  <img src="docs/images/confusion_matrix_public_test.png" width="430" alt="Confusion matrix on the public held-out test set">
  <img src="docs/images/confusion_matrix_own_clips_loco.png" width="430" alt="Confusion matrix on own clips, leave-one-clip-out">
</p>

Per-class results, public held-out test set (3-seed mean, n = 165):

| Class | n | Precision | Recall | F1 |
|---|---|---|---|---|
| Cover drive | 34 | 0.63 | 0.59 | 0.61 |
| Pull | 32 | 0.82 | 0.56 | 0.67 |
| Square cut | 31 | 0.52 | 0.52 | 0.52 |
| Straight drive (incl. lofted) | 34 | 0.67 | 0.65 | 0.66 |
| Defensive shot | 34 | 0.55 | 0.76 | 0.64 |

Protocol, data audit and raw outputs: [docs/EVALUATION.md](docs/EVALUATION.md) · [docs/results/](docs/results/).

## Dataset

| Source | Use | Size |
|---|---|---|
| Public broadcast clips ([CricShot10](https://github.com/ascuet/CricShot10) via [rokmr/cricket-shot](https://huggingface.co/datasets/rokmr/cricket-shot)) | Training and held-out test | DEV 651 / TEST 165 clips after de-duplication, 5 classes |
| Earlier broadcast compilation pool | Training only | 3 classes |
| Own phone recordings (net session, front-on, 30/60 fps) | Training + leave-one-clip-out test | 13 clips: 5 cover, 4 pull, 4 square cut |

The videos are **not** included: the public footage is broadcast material licensed for research use only, and the own clips show a person. See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) and [docs/RECORDING_PROTOCOL.md](docs/RECORDING_PROTOCOL.md).

## Setup

### Run the unit tests (any OS, Python 3.10+, no models needed)
```bash
git clone https://github.com/Shritej1104/AI-Cricket-Coaching-System.git
cd AI-Cricket-Coaching-System
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest tests -q                               # 18 passed
```

### Run the application (Windows 11 tested; Python 3.10)
```bash
conda create -n cricket python=3.10 -y && conda activate cricket
pip install -r requirements.txt -c env/constraints.txt
set CRICKET_V2_ROOT=%CD%
set PYTHONPATH=%CD%\src
python -m cricket_final.gradio_app                      # opens http://127.0.0.1:7860
```
The app needs trained weights in `models/candidates/five_class_v1/seed{0,1,2}/lstm.keras`. They are not published yet — see [models/README.md](models/README.md).

### Re-run the experiments
`scripts/extract_public_dataset.py` (pose extraction) → `scripts/run_shot_experiments.py` (3-class baselines with group CV) → `scripts/benchmark_pipeline.py` (stage timings). Each script's docstring lists its inputs.

## Repository layout
```
src/cricket_final/    final application: pipeline, shot models, timing, balance, Kalman filter, coach, Gradio app
src/cricket_v2/       shared modules: pose features, timing events, technique measures, report, experimental ball tracking
scripts/              data extraction, experiments, benchmarks
tests/                pytest unit tests (+ integration suites that need local models and clips)
docs/                 evaluation protocol, results files, figures, data sources
models/               model card; weights not included
```

## Limitations

- **Small own-camera data:** 13 clips, one batter, one session; recording format (30 vs 60 fps) is partly confounded with class. Straight drive and defensive shot have never been recorded on my camera.
- **Not real-time:** the app records first and analyses afterwards (≈ 10–15 s for a short 1080p clip on an i5 laptop; 4K 60 fps clips take ≈ 50 s). A live design is written up but not built.
- **Timing is a proxy:** the hand-speed peak marks the fastest part of the swing, not bat–ball contact. Early/late is never judged.
- **Balance has no ground truth:** it is compared only with the player's own shots and not yet validated by a coach.
- **Scores are not calibrated probabilities.**
- **Ball detection** (RF-DETR, YOLO) and a second camera were explored and removed: the detector locked onto the ground on Camera 1, and audio sync between cameras was inconsistent.

## Roadmap

1. **Version 1 — technique evaluation in controlled practice** *(current)*: record a format-balanced session with several batters; add straight-drive and defensive clips; coach-validated balance labels; second timing annotator.
2. **Version 2 — ball detection, tracking and shot selection**: bat–ball contact from audio onsets, validated against hand-annotated frames; calibrated pitch markers for line and length.
3. **Version 3 — performance analytics and player reports**: per-player history, trends across sessions.

## Earlier prototype

Phase 1 (April 2026) was a webcam demo with an elbow-angle "form score". Its thresholds had no biomechanical source and it was replaced; screenshots are kept in [docs/images/phase1](docs/images/phase1) for the record.

## License

Code: MIT (see [LICENSE](LICENSE)). Data and trained weights are not covered — see above.
