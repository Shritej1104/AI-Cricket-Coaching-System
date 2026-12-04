"""EXPERIMENTAL shot recogniser (candidate, NOT deployed): same architecture family and the same 0.5/0.5 probability fusion
as production, different inputs and weights.
  * LSTM: production architecture (LSTM64 -> LSTM32 -> Dense32 -> BN -> Dense3) on camera-independent pose (pose_features:
    hip-centred, torso-scaled pixel coordinates, 66-d) over training-like windows (30 consecutive frames at ~30 fps,
    stride 5), averaged over windows and over a mirrored copy (handedness).
  * CNN: production MobileNetV2 + GAP unchanged (frozen); only the final Dense(3) is retrained; input = batter-centred
    square crop (pose box x 1.8), mean of per-frame probabilities over the production window frames.
  * fused = 0.5 CNN + 0.5 LSTM (the production fusion rule).
Two folder layouts are supported:
  * single model  (own_domain_v1):  <folder>/lstm.keras + cnn_head.keras
  * seed ensemble (own_domain_v2):  <folder>/seed*/lstm.keras + cnn_head.keras; the fused probabilities of the seeds are
    averaged (this is exactly what was evaluated) and seed agreement is reported.
Confidence rule (fixed in advance, not tuned): a prediction is 'uncertain' if the fused score is below 0.5 or, for an
ensemble, the seed models disagree.
Selected only with --shot-model candidate/experimental; files live in models\\candidates\\<name>\\ and never replace production.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from . import shot_inference as si
from .pose_features import normalise, windows_from_clip

CLASS_NAMES = si.CLASS_NAMES
UNCERTAIN_BELOW = 0.5


def crop_square(img, pts_xy, scale=1.8):
    H, W = img.shape[:2]; x0, y0 = np.nanmin(pts_xy, 0); x1, y1 = np.nanmax(pts_xy, 0)
    side = max(scale * (y1 - y0), 1.2 * scale * (x1 - x0), 32.0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(round(cx - side / 2)), int(round(cy - side / 2)); s = int(round(side))
    pad = np.zeros((s, s, 3), img.dtype)
    xa, ya, xb, yb = max(a, 0), max(b, 0), min(a + s, W), min(b + s, H)
    pad[ya - b:yb - b, xa - a:xb - a] = img[ya:yb, xa:xb]
    return pad


def load_candidate_meta(folder) -> dict:
    """candidate.json, completed from app_evaluation.json when the evaluation/training-clip fields are missing or in another
    format (own_domain_v2 stores them as text). Returned keys used by the app: name, evaluation.fused, training_data.own_clips."""
    folder = Path(folder); meta = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
    extra = folder / "app_evaluation.json"
    if extra.exists():
        ev = json.loads(extra.read_text(encoding="utf-8"))
        if not isinstance(meta.get("evaluation"), dict) or "fused" not in meta.get("evaluation", {}):
            meta["evaluation"] = ev["evaluation"]
        if not isinstance(meta.get("training_data"), dict):
            meta["training_data_text"] = meta.get("training_data"); meta["training_data"] = ev["training_data"]
    meta.setdefault("name", folder.name)
    return meta


def own_training_clips(meta) -> list:
    td = meta.get("training_data") if isinstance(meta, dict) else None
    return list(td.get("own_clips", [])) if isinstance(td, dict) else []


def model_dirs(folder) -> list:
    folder = Path(folder)
    seeds = sorted(p for p in folder.glob("seed*") if (p / "lstm.keras").exists() and (p / "cnn_head.keras").exists())
    if seeds: return seeds
    if (folder / "lstm.keras").exists() and (folder / "cnn_head.keras").exists(): return [folder]
    raise FileNotFoundError(f"no candidate model files (lstm.keras + cnn_head.keras, or seed*/...) in {folder}")


class CandidateShotRecognizer:
    def __init__(self, folder):
        import tensorflow as tf
        self.folder = Path(folder); self.meta = load_candidate_meta(self.folder)
        self.members = [(d.name, tf.keras.models.load_model(d / "lstm.keras", compile=False), tf.keras.models.load_model(d / "cnn_head.keras", compile=False))
                        for d in model_dirs(self.folder)]
        for name, l, h in self.members:
            if tuple(l.input_shape[1:]) != (30, 66) or tuple(h.input_shape[1:]) != (1280,):
                raise ValueError(f"candidate member {name}: unexpected input shapes {l.input_shape} / {h.input_shape}")
        base = tf.keras.models.load_model(si.ShotModelPaths().cnn, compile=False)          # production CNN, read-only
        self.cnn_fx = tf.keras.Model(base.input, base.layers[-3].output)
        self._tf = tf

    def predict_video(self, video_path, pose_full, fps, W, H, pose_tuple):
        tf = self._tf
        ws = windows_from_clip(pose_full, fps)
        if not ws:
            raise ValueError("too few valid pose frames for the candidate LSTM (needs >= 15 at ~30 fps)")
        F = np.stack([normalise(w, W, H) for w in ws]); Fm = np.stack([normalise(w, W, H, mirror=True) for w in ws])
        nums, lms, total, _, _ = pose_tuple
        idx, _ = si.select_window(nums, lms)
        frames = si.read_rgb_frames(video_path, idx)
        crops = [tf.image.resize(np.asarray(crop_square(f, np.stack([pose_full[i, :, 0] * W, pose_full[i, :, 1] * H], 1)), np.float32)[None], (224, 224))[0]
                 for f, i in zip(frames, idx)]
        feats = self.cnn_fx.predict(tf.stack(crops), verbose=0)                            # backbone once, shared by all members
        per = []
        for name, lstm, head in self.members:
            lp = ((lstm.predict(F, verbose=0) + lstm.predict(Fm, verbose=0)) / 2).mean(0); cp = head.predict(feats, verbose=0).mean(0)
            fu = 0.5 * cp + 0.5 * lp; per.append((name, cp, lp, fu / fu.sum()))
        cnn_p = np.mean([p[1] for p in per], 0); lstm_p = np.mean([p[2] for p in per], 0)
        fused = np.mean([p[3] for p in per], 0); fused = fused / fused.sum()
        k = int(np.argmax(fused)); member_pred = [CLASS_NAMES[int(np.argmax(p[3]))] for p in per]
        agree = len(set(member_pred)) == 1
        reasons = ([f"fused score {fused[k]:.2f} is below {UNCERTAIN_BELOW}"] if fused[k] < UNCERTAIN_BELOW else []) + \
                  ([f"the {len(per)} seed models disagree ({', '.join(member_pred)})"] if not agree else [])
        return dict(shot=CLASS_NAMES[k], class_index=k, classes=CLASS_NAMES, probabilities=fused.tolist(), cnn_probabilities=cnn_p.tolist(),
                    lstm_probabilities=lstm_p.tolist(), fusion_method="weighted_probability_average", fusion_weights=dict(cnn=0.5, lstm=0.5),
                    model="candidate:" + self.folder.name, ensemble_size=len(per),
                    member_predictions={p[0]: CLASS_NAMES[int(np.argmax(p[3]))] for p in per},
                    member_probabilities={p[0]: [round(float(x), 4) for x in p[3]] for p in per},
                    members_agree=agree, uncertain=bool(reasons), uncertain_reasons=reasons,
                    windows=len(ws), window_frames=[int(i) for i in idx])
