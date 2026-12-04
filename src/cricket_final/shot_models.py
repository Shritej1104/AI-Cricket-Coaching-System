"""Shot-model loaders for the final demonstration (new module; the v2.2 modules are reused unchanged, never edited).

Supported model folders (models\\candidates\\<name>\\):
  * pose-only seed ensemble (five_class_v1):  seed*/lstm.keras only; classes are read from candidate.json
  * pose + crop CNN seed ensemble (own_domain_v2, 3 classes): handled by cricket_v2.shot_candidate.CandidateShotRecognizer
  * production (3 classes): cricket_v2.shot_inference.ShotRecognizer
Uncertainty rule (fixed in advance, unchanged): 'uncertain' if the seed-mean top score is below 0.5 or the seed models disagree.
The score is the model's softmax output averaged over windows, mirror copies and seeds. It is NOT a calibrated probability.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from cricket_v2.pose_features import normalise, windows_from_clip

UNCERTAIN_BELOW = 0.5
LOAD_LOG = []          # which file each model was actually loaded from (shown in tests / reports)


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_keras(path):
    """Load a .keras model. Keras 2.15 builds the weight-group paths inside .keras files with the OS path separator, so a file
    saved on Linux cannot restore its weights on Windows ("Layer 'lstm_cell' expected 3 variables, but received 0").
    In that case only, load the verified legacy-HDF5 export of the SAME weights from models\\compat_windows_h5\\
    (made by scripts\\make_compat_h5.py; its COMPAT_REPORT.json records the source file's sha256, which is checked here,
    and that weights and fixed-input predictions are identical). The original .keras files are never modified."""
    import tensorflow as tf
    path = Path(path)
    try:
        m = tf.keras.models.load_model(path, compile=False); LOAD_LOG.append(dict(file=str(path), loaded_from="original .keras")); return m
    except ValueError as e:
        if "variables during loading" not in str(e):
            raise
        first_error = str(e)
    cand = path.parent.parent if path.parent.name.startswith("seed") else path.parent
    comp_root = cand.parent.parent / "compat_windows_h5"
    rel = path.relative_to(cand.parent)                     # <candidate>\\seedN\\file.keras
    h5 = (comp_root / rel).with_suffix(".h5")
    rep = json.loads((comp_root / "COMPAT_REPORT.json").read_text(encoding="utf-8"))
    entry = next((f for f in rep["files"] if Path(f["source"].replace("\\", "/")) == Path(*rel.parts)), None)
    if entry is None or not h5.exists():
        raise ValueError(f"{first_error}\nNo Windows compatibility export for {rel} in {comp_root}") from None
    if _sha(path) != entry["source_sha256"] or _sha(h5) != entry["export_sha256"]:
        raise ValueError(f"compatibility export for {rel} does not match the original weights (sha256 check failed)")
    m = tf.keras.models.load_model(h5, compile=False)
    LOAD_LOG.append(dict(file=str(path), loaded_from=str(h5), reason="Linux-saved .keras cannot restore weights on Windows (Keras 2.15)"))
    return m


DISPLAY = {"cover": "Cover drive", "pull": "Pull shot", "square_cut": "Square cut",
           "straight": "Straight drive (incl. lofted)", "defense": "Defensive shot"}


class PoseEnsembleRecognizer:
    """Pose-only LSTM seed ensemble (five_class_v1)."""
    kind = "pose_ensemble"

    def __init__(self, folder):
        import tensorflow as tf
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "candidate.json").read_text(encoding="utf-8"))
        self.classes = list(self.meta["classes"])
        dirs = sorted(p for p in self.folder.glob("seed*") if (p / "lstm.keras").exists())
        if not dirs:
            raise FileNotFoundError(f"no seed*/lstm.keras in {self.folder}")
        self.members = []
        for d in dirs:
            m = load_keras(d / "lstm.keras")
            if tuple(m.input_shape[1:]) != (30, 66) or m.output_shape[-1] != len(self.classes):
                raise ValueError(f"{d}: unexpected model shape {m.input_shape} -> {m.output_shape} for classes {self.classes}")
            self.members.append((d.name, m))

    def predict_video(self, video_path, pose_full, fps, W, H, pose_tuple=None):
        ws = windows_from_clip(pose_full, fps)
        if not ws:
            raise ValueError("too few valid pose frames for shot recognition (needs at least 15 at ~30 fps)")
        F = np.stack([normalise(w, W, H) for w in ws]); Fm = np.stack([normalise(w, W, H, mirror=True) for w in ws])
        per = []
        for name, m in self.members:
            p = ((m.predict(F, verbose=0) + m.predict(Fm, verbose=0)) / 2).mean(0); per.append((name, p / p.sum()))
        mean = np.mean([p for _, p in per], 0); k = int(np.argmax(mean))
        member_pred = {n: self.classes[int(np.argmax(p))] for n, p in per}
        agree = len(set(member_pred.values())) == 1
        reasons = ([f"top score {mean[k]:.2f} is below {UNCERTAIN_BELOW}"] if mean[k] < UNCERTAIN_BELOW else []) + \
                  ([f"the {len(per)} seed models disagree ({', '.join(member_pred.values())})"] if not agree else [])
        return dict(shot=self.classes[k], class_index=k, classes=self.classes, probabilities=mean.tolist(),
                    model=self.meta.get("name", self.folder.name), ensemble_size=len(per), member_predictions=member_pred,
                    member_probabilities={n: [round(float(x), 4) for x in p] for n, p in per}, members_agree=agree,
                    uncertain=bool(reasons), uncertain_reasons=reasons, windows=len(ws), inputs="pose only (30x66 normalised pose windows)")


class V2Recognizer:
    """own_domain_v2 (3 classes, pose LSTM + batter-crop CNN, 3 seeds) through the unchanged v2.2 class."""
    kind = "v2_fused"

    def __init__(self, folder):
        import tensorflow as tf
        from cricket_v2 import shot_candidate as sc, shot_inference as si
        # Same object as cricket_v2.shot_candidate.CandidateShotRecognizer (its predict_video is used unchanged); only the
        # model loading goes through load_keras() so that the Windows compatibility exports can be used.
        r = object.__new__(sc.CandidateShotRecognizer)
        r.folder = Path(folder); r.meta = sc.load_candidate_meta(r.folder)
        r.members = [(d.name, load_keras(d / "lstm.keras"), load_keras(d / "cnn_head.keras")) for d in sc.model_dirs(r.folder)]
        for name, l, h in r.members:
            if tuple(l.input_shape[1:]) != (30, 66) or tuple(h.input_shape[1:]) != (1280,):
                raise ValueError(f"candidate member {name}: unexpected input shapes {l.input_shape} / {h.input_shape}")
        base = tf.keras.models.load_model(si.ShotModelPaths().cnn, compile=False)          # production CNN (saved on Windows), read-only
        r.cnn_fx = tf.keras.Model(base.input, base.layers[-3].output); r._tf = tf
        self._r = r; self.meta = dict(r.meta); self.members = r.members
        self.classes = ["cover", "pull", "square_cut"]
        ev = (self.meta.get("evaluation") or {}).get("fused") or {}
        td = self.meta.get("training_data") if isinstance(self.meta.get("training_data"), dict) else {}
        self.meta["own_training_clips"] = list(td.get("own_clips", []))
        self.meta["evidence"] = dict(own_camera_loco=dict(classes=self.classes, n=ev.get("n"), balanced_accuracy=ev.get("balanced_accuracy"),
                                                          summary=f"leave-one-clip-out on {ev.get('n')} clips: balanced accuracy {ev.get('balanced_accuracy')}, "
                                                                  f"recall {ev.get('recall')}"),
                                     public_test=dict(summary="pose LSTM only (the fused model needs batter crops): balanced accuracy 0.63-0.69 on 97 broadcast clips"))

    def predict_video(self, video_path, pose_full, fps, W, H, pose_tuple=None):
        r = self._r.predict_video(video_path, pose_full, fps, W, H, pose_tuple)
        r["inputs"] = "pose LSTM + batter-crop CNN, fused 0.5/0.5"; return r


class ProductionRecognizer:
    kind = "production"

    def __init__(self):
        from cricket_v2 import shot_inference as si
        self._r = si.ShotRecognizer(); self.classes = list(si.CLASS_NAMES); self.meta = dict(name="production")
        # one CNN + one LSTM, fused 0.5/0.5 (not a seed ensemble); listed here so tests report the real component count
        self.members = [("cnn", self._r.cnn_model), ("lstm", self._r.lstm_model)]
        try:
            from cricket_v2.safe_io import V2_ROOT
            ev = json.loads((V2_ROOT / "models" / "evaluation" / "shot_reliability.json").read_text(encoding="utf-8"))
            self.meta["evidence"] = dict(own_camera_loco=dict(classes=self.classes, n=ev.get("n"), balanced_accuracy=ev.get("balanced_accuracy"),
                                                              summary=f"{ev.get('n')} own clips (not used in training): balanced accuracy {ev.get('balanced_accuracy')}. "
                                                                      + str(ev.get("summary", ""))))
        except Exception:
            self.meta["evidence"] = {}

    def predict_video(self, video_path, pose_full, fps, W, H, pose_tuple=None):
        r = self._r.predict_video(video_path, pose=pose_tuple)
        r.setdefault("uncertain", False); r.setdefault("uncertain_reasons", []); r["inputs"] = "production CNN + LSTM (deployed)"
        return r


def load(name: str, root: Path):
    root = Path(root)
    if name == "production":
        return ProductionRecognizer()
    folder = root / "models" / "candidates" / name
    meta = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
    if meta.get("model_type") == "pose_ensemble":
        return PoseEnsembleRecognizer(folder)
    return V2Recognizer(folder)
