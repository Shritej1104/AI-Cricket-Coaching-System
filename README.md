# AI Cricket Coaching System

**Pose-based cricket batting analysis in Python.** From a single video clip, the system tracks the batter's body with MediaPipe, recognises the shot with an LSTM sequence model, measures movement timing and balance, and writes coaching feedback that says how confident each finding is.

M.Tech project, Automation and Robotics, DIAT-DRDO Pune (2026) · Shritej Magare

<p align="center">
  <img src="docs/images/demo_cover1_skeleton.gif" width="230" alt="MediaPipe pose skeleton tracked through a cover drive recorded in a net session">
  &nbsp;&nbsp;
  <img src="docs/images/coach_feedback_cover1.png" width="560" alt="Coach feedback generated for the same cover drive, each sentence tagged as measured, estimate or coaching convention">
</p>

## Highlights

| | Result | Test set |
|---|---|---|
| Shot recognition on my own camera | **10 of 13 clips correct** (cover drive, pull, square cut) | Leave-one-clip-out: each clip tested by a model that never saw it |
| 3-shot recognition, broadcast footage | **0.72 balanced accuracy** | 97 held-out clips, de-duplicated, group-aware split (3-shot pose LSTM, the previous version) |
| 5-shot recognition, broadcast footage | **0.62 balanced accuracy** (chance 0.20) | 165 held-out clips |
| Confident predictions | **75 % correct** on the 92 clips the model did not flag as uncertain | Same 165 clips |
| Movement timing | Fastest point of the swing found to within **167 ms** on average | 7 hand-annotated clips |
| Engineering | 40 Python modules, 18 unit tests passing, CI on every push | This repository |

The own-camera numbers come from 13 clips of one batter in one session, so they show the method works on real phone footage, not that it generalises yet. Full protocol, confidence intervals and every source file: [docs/EVALUATION.md](docs/EVALUATION.md).

## How it works

<p align="center"><img src="docs/images/architecture.svg" width="900" alt="Architecture: video, MediaPipe pose, pose clean-up, then shot recognition, movement timing, balance and joint trajectories feed the coach rules and the report"></p>

**1. Pose estimation and landmark extraction.** Each frame passes through MediaPipe BlazePose, which returns 33 body landmarks (x, y, z). The clip is decoded once with real frame timestamps, so variable-frame-rate phone video keeps correct timing.

**2. Pose clean-up.** Camera shake is removed by tracking background corners (Shi–Tomasi + Lucas–Kanade, RANSAC similarity fit). Frames where the tracked person jumps implausibly — another player crossing the frame — are dropped.

**3. Temporal features.** The final model uses 30-frame windows of the 2-D landmarks (30 × 66 values), centred on the hips and scaled by torso length so that zoom, distance and portrait/landscape framing don't matter. Mirroring the skeleton turns a right-hander's shot into a left-hander's, which doubles the training data and is used again at test time.

**4. Shot recognition.** A stacked LSTM (64 → 32 units, dropout, dense head) classifies each window into cover drive, pull, square cut, straight drive or defensive shot. Three models trained with different seeds are averaged. If their top score is below 0.5 or they disagree, the result is flagged *uncertain* and the coach holds back shot-specific advice.

**5. Movement analysis.** Hand speed over time gives the fastest point of the swing with an error band; hip sway after that point is compared with the player's own previous shots to judge balance. A Kalman filter with RTS smoothing produces cleaner joint-angle curves where tests showed it helps.

**6. Coaching feedback.** Rules turn these measurements into Observation → Mistake → Why it matters → Correction → Cue. Each sentence is tagged *measured*, *estimate* or *coaching convention*, and the wording varies between shots. A Gradio app shows the analysis, an HTML report, and reads the summary aloud.

| Module | What it does |
|---|---|
| [`cricket_final/video_pass.py`](src/cricket_final/video_pass.py) | Decoding, timestamps, MediaPipe pose |
| [`cricket_final/pipeline.py`](src/cricket_final/pipeline.py) | Clean-up, analysis orchestration, report |
| [`cricket_v2/pose_features.py`](src/cricket_v2/pose_features.py) | Window extraction, normalisation, mirroring |
| [`cricket_final/shot_models.py`](src/cricket_final/shot_models.py) | LSTM seed ensemble, uncertainty rule |
| [`cricket_final/timing_v3.py`](src/cricket_final/timing_v3.py) | Hand-speed timing, frame-rate resampling |
| [`cricket_final/balance.py`](src/cricket_final/balance.py) | Personal balance baseline |
| [`cricket_final/pose_filter.py`](src/cricket_final/pose_filter.py) | Kalman filter and RTS smoother |
| [`cricket_final/coach.py`](src/cricket_final/coach.py), [`coach_phrasing.py`](src/cricket_final/coach_phrasing.py) | Coaching rules and varied wording |
| [`cricket_final/gradio_app.py`](src/cricket_final/gradio_app.py) | Web interface: analyse a clip, record-then-analyse, session history |

## Model development

| Stage | Model | Input | Result | What I learned |
|---|---|---|---|---|
| Baseline (Apr 2026) | Random Forest, 100 trees | Single frames, 99 values (33 landmarks × x, y, z) | 61.8 % frame accuracy | Frames of one video landed in both train and test, so this overstates accuracy |
| Sequence model | LSTM | 30 × 99 landmark sequences | 70 % (2 shots), 58 % (4 shots), tested within one dataset | Motion over time carries the shot; single frames don't |
| Fusion | MobileNetV2 CNN + LSTM + SVC | Frames + pose | 94 % on its own test split; **chance level on my own clips** | Near-identical broadcast clips sat on both sides of the split, and the LSTM had collapsed |
| Final (Nov 2026) | 3-seed pose LSTM ensemble | 30 × 66 normalised windows | Results in the table above | Group-aware de-duplicated splits and a protocol fixed before training make results trustworthy |

The fusion model's failure was found by testing on my own phone recordings and then auditing the data: SHA-256 and perceptual-hash duplicate checks, and a read-only provenance audit. Fixing the evaluation mattered more than any architecture change.

## Evaluation

<p align="center">
  <img src="docs/images/confusion_matrix_public_test.png" width="420" alt="Confusion matrix, five shots, 165 held-out broadcast clips">
  <img src="docs/images/timing_estimate_cover1.png" width="450" alt="Hand-speed curve for one cover drive with the detected peak and its error band">
</p>

- **Splits:** exact duplicates removed by file hash; near-duplicates grouped (perceptual hash on 3 frames, CNN-feature similarity) so a group never straddles train and test; ~20 % of groups held out and used once.
- **Model selection:** 5-fold grouped cross-validation on the training data only (52 epochs chosen).
- **Own footage:** leave-one-clip-out over 13 clips × 3 seeds (39 training runs).
- **Pre-registration:** the protocol and pass/fail thresholds were written and hashed before training. The final model passed all four.

Per-class precision, recall and F1, the own-clip confusion matrix and timing details are in [docs/EVALUATION.md](docs/EVALUATION.md).

## Completed and planned

| Feature | Status |
|---|---|
| Pose estimation, clean-up, landmark features | Done |
| Shot recognition (5 shots) with uncertainty flag | Done |
| Movement-timing estimate (hand-speed peak) | Done, validated on 7 clips |
| Balance check against the player's own shots | Done, not yet validated by a coach |
| Coaching text and voice, HTML report, Gradio app | Done |
| Record-then-analyse from a webcam | Done; accuracy on webcam footage not yet measured |
| Live coaching while batting | Planned — design written, not built |
| Ball tracking and bat–ball contact timing (early/late) | Explored (RF-DETR, second camera), not reliable yet |
| Multi-session player reports | Planned |

## Roadmap towards an intelligent AI cricket coach

1. **Version 1 — technique evaluation in controlled practice** *(current)*: more batters and sessions, all five shots on my own camera, coach-validated balance labels.
2. **Version 2 — ball and shot selection**: bat–ball contact from the audio onset, validated against hand-marked frames; ball tracking with calibrated pitch markers for line and length.
3. **Version 3 — performance analytics**: per-player history, trends across sessions, personalised drills.

## Run it

**Unit tests** (any OS, Python 3.10+, no models needed):
```bash
git clone https://github.com/Shritej1104/AI-Cricket-Coaching-System.git
cd AI-Cricket-Coaching-System
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest tests -q                               # 18 passed
```

**Application** (tested on Windows 11, Python 3.10, CPU only):
```bash
conda create -n cricket python=3.10 -y && conda activate cricket
pip install -r requirements.txt -c env/constraints.txt
run_app.bat                                              # opens http://127.0.0.1:7860
```
The app needs the trained weights in `models/candidates/five_class_v1/`. They are not published because part of the training data is licensed for research use only — see [models/README.md](models/README.md). A short clip on an i5 laptop takes about 10–15 s to analyse (1080p); 4K 60 fps clips take about 50 s.

## Data

Public broadcast clips from [CricShot10](https://github.com/ascuet/CricShot10) (via [Hugging Face](https://huggingface.co/datasets/rokmr/cricket-shot)) and my own net-session recordings. No video is included: the public footage is research-use only and my clips show a person. Details: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Limitations

- Own-camera data: 13 clips, one batter, one session; frame rate partly confounded with shot type.
- Analysis runs after recording, not live.
- The timing point is the fastest part of the swing, not bat–ball contact; early/late is never judged.
- Balance has no expert ground truth yet. Scores are not calibrated probabilities.

## Repository layout
```
src/cricket_final/   final application
src/cricket_v2/      shared modules (pose features, timing events, technique measures, report)
scripts/             data extraction, experiments, benchmarks
tests/               unit tests; integration suites need local models and clips
docs/                evaluation, data sources, figures, result files
models/              model card (weights not included)
```

Earlier Phase-1 webcam prototype screenshots: [docs/images/phase1](docs/images/phase1).

Code licensed under MIT ([LICENSE](LICENSE)). Data and trained weights are not covered.
