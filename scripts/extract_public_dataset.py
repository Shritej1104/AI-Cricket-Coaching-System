#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
extract_public_dataset.py - turn a downloaded PUBLIC cricket-shot video dataset into small feature files for experiments.

READ-ONLY on the dataset folder and on the production models. Writes ONLY to a NEW folder
  <v2 root>\\data\\external\\<name>_<timestamp>\\
    manifest.csv     one row per video: path, sha256, class, split (if the folder says so), fps, frames, size, status
    features.npz     per video: MediaPipe pose (production settings, x/y/z + visibility, every frame), frame size, fps,
                     MobileNetV2 1280-d features + CNN class probabilities for 30 evenly spaced frames (production CNN),
                     a 64-bit dHash of 3 frames (near-duplicate screening)
    report.txt       counts per class, unreadable files, duplicates

Only the three production classes are used. A video's class is taken from a folder name in its path:
  cover | cover_drive | coverdrive  -> cover;   pull | pull_shot -> pull;   square_cut | squarecut | square -> square_cut
Videos in other class folders (defense, flick, hook, late_cut, lofted, straight, sweep, ...) are skipped and counted.

Run (Windows Command Prompt, existing environment, no installs):
  (from the repository root)
  python -B scripts\\extract_public_dataset.py --src "<extracted dataset folder>" --name cricshot_hf
Optional: --limit-per-class 20 (quick trial), --no-cnn (pose only, faster).
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse, csv, datetime as dt, hashlib, json, os, time
from pathlib import Path
import numpy as np

DEFAULT_V2 = str(Path(__file__).resolve().parents[1])
CNN_PATH = os.environ.get("CRICKET_CNN_PATH", str(Path(DEFAULT_V2) / "models" / "legacy" / "cricket_cnn_mobilenetv2.keras"))
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
CLASS_ALIASES = {"cover": "cover", "cover_drive": "cover", "coverdrive": "cover", "cover drive": "cover",
                 "pull": "pull", "pull_shot": "pull", "pullshot": "pull",
                 "square_cut": "square_cut", "squarecut": "square_cut", "square cut": "square_cut", "square": "square_cut"}
SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test", "testing": "test"}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def classify(path: Path, root: Path):
    parts = [x.lower() for x in path.relative_to(root).parts[:-1]]
    cls = next((CLASS_ALIASES[x] for x in reversed(parts) if x in CLASS_ALIASES), None)
    other = None if cls else (parts[-1] if parts else "")
    split = next((SPLIT_NAMES[x] for x in parts if x in SPLIT_NAMES), "")
    return cls, split, other


def dhash(gray, size=8):
    import cv2
    s = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def process(video, detector_factory, cnn, cnn_fx):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None, "cannot open"
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or float("nan")
    det = detector_factory()
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    want = set(np.linspace(0, max(n_est - 1, 0), min(30, max(n_est, 1))).astype(int).tolist()) if n_est > 0 else None
    pose, vis, kept, n, H, W = [], [], {}, 0, None, None
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            H, W = fr.shape[:2]
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            res = det.process(rgb)
            if res.pose_landmarks and len(res.pose_landmarks.landmark) == 33:
                L = res.pose_landmarks.landmark
                pose.append([[l.x, l.y, l.z] for l in L]); vis.append([l.visibility for l in L])
            else:
                pose.append([[np.nan] * 3] * 33); vis.append([np.nan] * 33)
            if want is None or n in want:            # keep only the frames the CNN/dHash will use (memory)
                kept[n] = rgb if cnn is not None else cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            n += 1
    finally:
        cap.release(); det.close()
    if n == 0:
        return None, "no frames decoded"
    idx = np.linspace(0, n - 1, min(30, n)).astype(int)
    have = np.asarray(sorted(kept))
    idx = np.unique(have[np.abs(have[None, :] - idx[:, None]).argmin(1)])   # nearest kept frame (frame-count estimate can be off)
    frames_rgb = kept
    out = dict(pose=np.asarray(pose, np.float32), vis=np.asarray(vis, np.float32), fps=fps, W=W, H=H, frames=n, sample_idx=idx)
    grays = [cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2GRAY) for i in (idx[0], idx[len(idx) // 2], idx[-1])]
    out["dhash"] = np.asarray([dhash(g) for g in grays], dtype=np.uint64)
    if cnn is not None:
        import tensorflow as tf
        feats, probs = [], []
        for i in idx:                                  # same convention as production: RGB 0..255 float, tf.image.resize to 224
            x = tf.image.resize(np.asarray(frames_rgb[i], np.float32)[None], (224, 224))
            feats.append(cnn_fx.predict(x, verbose=0)[0]); probs.append(cnn.predict(x, verbose=0)[0])
        out["cnn_feat"] = np.asarray(feats, np.float16); out["cnn_prob"] = np.asarray(probs, np.float32)
    return out, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract pose/CNN features from a public cricket-shot dataset (read-only)")
    ap.add_argument("--src", required=True, help="extracted dataset folder")
    ap.add_argument("--name", default="public")
    ap.add_argument("--v2-root", default=DEFAULT_V2)
    ap.add_argument("--limit-per-class", type=int, default=0)
    ap.add_argument("--no-cnn", action="store_true")
    a = ap.parse_args(argv)
    src = Path(a.src)
    if not src.is_dir():
        print(f"ERROR: --src {src} is not a folder"); return 1
    out = Path(a.v2_root) / "data" / "external" / f"{a.name}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    vids = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    print(f"{len(vids)} video files under {src}")
    import mediapipe as mp
    factory = lambda: mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                             enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cnn = cnn_fx = None
    if not a.no_cnn:
        import tensorflow as tf
        cnn = tf.keras.models.load_model(CNN_PATH, compile=False)
        cnn_fx = tf.keras.Model(cnn.input, cnn.layers[-3].output)
    rows, store, skipped, counts = [], {}, {}, {}
    t0 = time.time()
    for k, v in enumerate(vids):
        cls, split, other = classify(v, src)
        rel = str(v.relative_to(src))
        if cls is None:
            skipped[other] = skipped.get(other, 0) + 1; continue
        if a.limit_per_class and counts.get(cls, 0) >= a.limit_per_class:
            continue
        row = dict(rel=rel, cls=cls, split=split, size=v.stat().st_size, sha256=sha_file(v))
        try:
            res, status = process(v, factory, cnn, cnn_fx)
        except Exception as e:
            res, status = None, f"{type(e).__name__}: {e}"
        row["status"] = status
        if res is not None:
            valid = int(np.isfinite(res["pose"][:, 0, 0]).sum())
            row.update(fps=round(res["fps"], 3), frames=res["frames"], W=res["W"], H=res["H"], valid_pose=valid)
            store[f"v{len(store):05d}"] = res; row["key"] = f"v{len(store) - 1:05d}"
            counts[cls] = counts.get(cls, 0) + 1
        rows.append(row)
        if k % 10 == 0:
            print(f"  [{k + 1}/{len(vids)}] {rel}: {status}  ({time.time() - t0:.0f}s)", flush=True)
    flat = {}
    for key, r in store.items():
        for f, val in r.items():
            flat[f"{key}__{f}"] = np.asarray(val)
    np.savez_compressed(out / "features.npz", **flat)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["key", "rel", "cls", "split", "status", "sha256", "size", "fps", "frames", "W", "H", "valid_pose"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    dup = {}
    for r in rows:
        dup.setdefault(r["sha256"], []).append(r["rel"])
    dups = [v for v in dup.values() if len(v) > 1]
    rep = [f"source folder: {src}", f"output: {out}", f"videos used per class: {counts}", f"skipped (other classes): {skipped}",
           f"failed: {[r['rel'] for r in rows if r['status'] != 'ok']}", f"byte-identical duplicate groups: {len(dups)} {dups[:20]}",
           f"cnn features: {not a.no_cnn}", f"elapsed: {time.time() - t0:.0f} s"]
    (out / "report.txt").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
