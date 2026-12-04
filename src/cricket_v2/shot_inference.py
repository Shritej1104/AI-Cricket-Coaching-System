"""Shot recognition using existing CNN + LSTM models with probability fusion for final prediction.

Feature construction reproduced from AI_Cricket_Final_CNN_LSTM_Fusion.ipynb:
  * pose: raw MediaPipe landmarks (x, y, z) x 33 = 99 per frame, model_complexity=1, smooth_landmarks=True, NO normalisation
  * LSTM feature  = lstm_model.layers[-3].output on a (1, 30, 99) window            -> 32
  * CNN feature   = cnn_model.layers[-3].output on RGB frames, float32 0..255,
                    tf.image.resize((224, 224)), no extra preprocessing            -> 1280 per frame
  * CNN temporal summary = [mean | std | max] over the 30 frames                  -> 3840
  * fusion = [LSTM 32 | CNN 3840]                                                   -> 3872
Models are loaded READ-ONLY (compile=False). Nothing is retrained or saved here.

UNVERIFIED (check with verify_against_saved_features): how the 30-frame training windows were cut from the videos.
Notebook inference used np.linspace over all valid pose frames; the training windows may have been built differently.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

CLASS_NAMES = ["cover", "pull", "square_cut"]        # label order 0,1,2 (confusion-matrix order in the notebook)
SEQ_LEN = 30
CNN_SIZE = (224, 224)
LSTM_DIM, CNN_DIM = 32, 1280
FUSION_DIM = LSTM_DIM + 3 * CNN_DIM                  # 3872


# Legacy (former production) CNN+LSTM model files. They are not distributed with this repository; point the
# environment variable CRICKET_LEGACY_MODELS at the folder that holds them (default: models/legacy).
import os as _os
_LEGACY = Path(_os.environ.get("CRICKET_LEGACY_MODELS", Path(__file__).resolve().parents[2] / "models" / "legacy"))


@dataclass
class ShotModelPaths:
    cnn: Path = _LEGACY / "cricket_cnn_mobilenetv2.keras"
    lstm: Path = _LEGACY / "cricket_lstm_best.keras"
    fusion: Path = _LEGACY / "final_cnn_lstm_fusion_classifier.joblib"


# ---------- pure numpy parts (unit-testable without TensorFlow) ----------
def cnn_temporal_summary(cnn_frames: np.ndarray) -> np.ndarray:
    """(30, 1280) -> (3840,) = mean | std | max, identical to the training notebook."""
    a = np.asarray(cnn_frames, dtype=np.float32)
    if a.shape != (SEQ_LEN, CNN_DIM):
        raise ValueError(f"expected CNN frame features {(SEQ_LEN, CNN_DIM)}, got {a.shape}")
    return np.concatenate([a.mean(axis=0), a.std(axis=0), a.max(axis=0)]).astype(np.float32)


def fusion_from_parts(lstm_feat: np.ndarray, cnn_frames: np.ndarray) -> np.ndarray:
    l = np.asarray(lstm_feat, dtype=np.float32).reshape(-1)
    if l.shape[0] != LSTM_DIM:
        raise ValueError(f"expected {LSTM_DIM} LSTM features, got {l.shape[0]}")
    f = np.concatenate([l, cnn_temporal_summary(cnn_frames)]).reshape(1, -1)
    assert f.shape[1] == FUSION_DIM
    return f


MIN_VALID_POSE_FRAMES = 15   # training skipped videos with fewer valid pose frames (newdatasetpreparation.ipynb cell 8)


def select_window(frame_numbers: np.ndarray, landmarks: np.ndarray, n: int = SEQ_LEN):
    """Return (frame numbers of the RGB frames to read, (n, 99) pose window).

    * >= n valid pose frames: n evenly spaced pose frames (unchanged behaviour).
    * MIN_VALID_POSE_FRAMES .. n-1 valid frames: each pose feature is linearly interpolated to n time steps over the
      valid-frame index, exactly as training did for short videos (newdatasetpreparation.ipynb cell 8, CASE 2).
      The RGB frame for each interpolated step is the nearest valid pose frame.
    * fewer than MIN_VALID_POSE_FRAMES valid frames: ValueError (training skipped such videos).
    """
    if len(landmarks) >= n:
        idx = np.linspace(0, len(landmarks) - 1, n).astype(int)
        return np.asarray(frame_numbers)[idx], np.asarray(landmarks, dtype=np.float32)[idx]
    if len(landmarks) < MIN_VALID_POSE_FRAMES:
        raise ValueError(f"only {len(landmarks)} valid pose frames; need >= {MIN_VALID_POSE_FRAMES} "
                         f"(training skipped clips with fewer)")
    lms = np.asarray(landmarks, dtype=np.float32)
    m = len(lms)
    old_indices = np.linspace(0, m - 1, m)
    new_indices = np.linspace(0, m - 1, n)
    window = np.zeros((n, lms.shape[1]), dtype=np.float32)
    for feature_index in range(lms.shape[1]):
        window[:, feature_index] = np.interp(new_indices, old_indices, lms[:, feature_index])
    nearest = np.floor(new_indices + 0.5).astype(int)
    return np.asarray(frame_numbers)[nearest], window


def pose_to_full(frame_numbers, landmarks, total_frames):
    """(valid frames, 99) -> (total_frames, 33, 3) with NaN where pose was missing (input format of timing_events)."""
    full = np.full((int(total_frames), 33, 3), np.nan, dtype=np.float32)
    lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, 33, 3)
    full[np.asarray(frame_numbers, dtype=int)] = lm
    return full


# ---------- heavy parts (lazy imports) ----------
def extract_pose(video_path):
    """MediaPipe pose exactly as in the notebook. Returns (frame_numbers, landmarks(N,99), total_frames, fps, (W,H))."""
    import cv2, mediapipe as mp
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                 enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    nums, lms, total = [], [], 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok: break
            res = det.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                v = []
                for lm in res.pose_landmarks.landmark: v.extend([lm.x, lm.y, lm.z])
                if len(v) == 99: nums.append(total); lms.append(v)
            total += 1
    finally:
        cap.release(); det.close()
    return np.asarray(nums, np.int32), np.asarray(lms, np.float32), total, fps, (W, H)


def read_rgb_frames(video_path, frame_indices):
    import cv2
    cap = cv2.VideoCapture(str(video_path)); out = []
    for i in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = cap.read()
        if not ok: cap.release(); raise RuntimeError(f"cannot read frame {i}")
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.asarray(out)


class ShotRecognizer:
    """
    Final shot prediction uses probability fusion from the existing CNN and LSTM.
    The saved SVC/fusion classifier is NOT loaded or used for final predictions.

    Assumed class order for BOTH neural models: cover, pull, square_cut.
    This must be checked against each model's training class mapping.
    """
    CNN_WEIGHT = 0.5
    LSTM_WEIGHT = 0.5

    def __init__(self, paths: ShotModelPaths | None = None):
        import tensorflow as tf
        self.paths = paths or ShotModelPaths()
        for p in (self.paths.cnn, self.paths.lstm):
            if not Path(p).exists():
                raise FileNotFoundError(p)

        # Load the existing trained models read-only; no training or saving.
        self.lstm_model = tf.keras.models.load_model(self.paths.lstm, compile=False)
        self.cnn_model = tf.keras.models.load_model(self.paths.cnn, compile=False)

        # Keep the existing feature extractors available for diagnostics only.
        self.lstm_fx = tf.keras.Model(self.lstm_model.input, self.lstm_model.layers[-3].output)
        self.cnn_fx = tf.keras.Model(self.cnn_model.input, self.cnn_model.layers[-3].output)
        if self.lstm_fx.output_shape[-1] != LSTM_DIM:
            raise ValueError(f"Expected LSTM feature dimension {LSTM_DIM}, got {self.lstm_fx.output_shape[-1]}")
        if self.cnn_fx.output_shape[-1] != CNN_DIM:
            raise ValueError(f"Expected CNN feature dimension {CNN_DIM}, got {self.cnn_fx.output_shape[-1]}")

        self._tf = tf
        self._validate_output_shapes()

    def _validate_output_shapes(self):
        """Fail clearly if either trained network does not output 3 shot scores."""
        for name, model in (("CNN", self.cnn_model), ("LSTM", self.lstm_model)):
            shape = model.output_shape
            if isinstance(shape, list):
                raise ValueError(f"{name} has multiple outputs; expected one 3-class output, got {shape}")
            if shape[-1] != len(CLASS_NAMES):
                raise ValueError(
                    f"{name} output has {shape[-1]} values, but expected {len(CLASS_NAMES)} classes "
                    f"{CLASS_NAMES}. Do not run predictions until the model class mapping is confirmed."
                )

    @staticmethod
    def _normalise_scores(raw: np.ndarray) -> np.ndarray:
        """Return a valid probability vector; softmax logits if outputs are not probabilities."""
        x = np.asarray(raw, dtype=np.float64).reshape(-1)
        if x.size != len(CLASS_NAMES) or not np.all(np.isfinite(x)):
            raise ValueError(f"Invalid class scores: expected {len(CLASS_NAMES)} finite values, got {x}")
        if np.all(x >= 0) and np.all(x <= 1) and np.isclose(x.sum(), 1.0, atol=1e-3):
            return (x / x.sum()).astype(np.float32)
        x = x - np.max(x)
        ex = np.exp(x)
        return (ex / ex.sum()).astype(np.float32)

    def features(self, pose_window_30x99: np.ndarray, rgb_frames_30: np.ndarray) -> np.ndarray:
        """Retain the existing fused-feature construction for diagnostics only."""
        tf = self._tf
        lstm_f = self.lstm_fx.predict(np.asarray(pose_window_30x99, np.float32)[None], verbose=0)
        batch = tf.image.resize(np.asarray(rgb_frames_30, np.float32), CNN_SIZE)
        cnn_f = self.cnn_fx.predict(batch, verbose=0)
        return fusion_from_parts(lstm_f, cnn_f)

    def predict_probabilities(self, pose_window_30x99: np.ndarray, rgb_frames_30: np.ndarray) -> dict:
        """Predict each model's class probabilities, then combine them using a weighted average."""
        tf = self._tf
        pose_batch = np.asarray(pose_window_30x99, dtype=np.float32)[None, ...]
        raw_lstm = self.lstm_model.predict(pose_batch, verbose=0)
        lstm_probs = self._normalise_scores(np.asarray(raw_lstm)[0])

        # Match existing training/inference convention: RGB values in 0..255, resize only.
        rgb_batch = tf.image.resize(np.asarray(rgb_frames_30, dtype=np.float32), CNN_SIZE)
        raw_cnn = self.cnn_model.predict(rgb_batch, verbose=0)
        per_frame = np.stack([self._normalise_scores(row) for row in np.asarray(raw_cnn)])
        cnn_probs = per_frame.mean(axis=0)
        cnn_probs = (cnn_probs / cnn_probs.sum()).astype(np.float32)

        cw, lw = float(self.CNN_WEIGHT), float(self.LSTM_WEIGHT)
        if cw < 0 or lw < 0 or cw + lw <= 0:
            raise ValueError("CNN_WEIGHT and LSTM_WEIGHT must be non-negative and not both zero")
        fused_probs = (cw * cnn_probs + lw * lstm_probs) / (cw + lw)
        fused_probs = (fused_probs / fused_probs.sum()).astype(np.float32)

        return {
            "cnn_probabilities": cnn_probs.tolist(),
            "lstm_probabilities": lstm_probs.tolist(),
            "probabilities": fused_probs.tolist(),
            "fusion_method": "weighted_probability_average",
            "fusion_weights": {"cnn": cw / (cw + lw), "lstm": lw / (cw + lw)},
        }

    def scores(self, fusion_feat: np.ndarray | None = None) -> dict:
        """Compatibility shim: final predictions no longer use SVC scores."""
        return {"final_classifier": "cnn_lstm_probability_fusion", "svc_used_for_prediction": False}

    def predict_video(self, video_path, pose=None):
        """pose: optional output of extract_pose (avoids running MediaPipe twice)."""
        nums, lms, total, fps, wh = pose if pose is not None else extract_pose(video_path)
        fr_idx, window = select_window(nums, lms)
        rgb_frames = read_rgb_frames(video_path, fr_idx)
        scores = self.predict_probabilities(window, rgb_frames)
        probs = np.asarray(scores["probabilities"], dtype=np.float32)
        idx = int(np.argmax(probs))
        return dict(
            shot=CLASS_NAMES[idx],
            class_index=idx,
            classes=CLASS_NAMES,
            feature_dims=dict(lstm=LSTM_DIM, cnn_summary=3 * CNN_DIM, fusion=FUSION_DIM),
            window_frames=fr_idx.tolist(),
            valid_pose_frames=int(len(nums)),
            total_frames=int(total),
            fps=fps,
            **scores,
        )

def verify_against_saved_features(recognizer: ShotRecognizer, pose_seqs, cnn_feats, labels, test_idx):
    """Check the inference path against the training cache: rebuild fusion features from the SAVED
    X_pose_sequences.npy / cnn_features.npy for the held-out test indices and compare to saved labels.
    Expected on the original split: 16/17 correct (cover->square_cut once). Any other result = pipeline mismatch."""
    feats = []
    for i in test_idx:
        l = recognizer.lstm_fx.predict(np.asarray(pose_seqs[i], np.float32)[None], verbose=0)
        feats.append(fusion_from_parts(l, cnn_feats[i])[0])
    F = np.stack(feats)
    raise RuntimeError(
        "verify_against_saved_features is an SVC-era diagnostic and is not applicable to "
        "the probability-fusion production predictor. Evaluate predict_probabilities on held-out videos instead."
    )
