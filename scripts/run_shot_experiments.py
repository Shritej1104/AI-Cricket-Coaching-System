#!/usr/bin/env python
"""
run_shot_experiments.py - isolated, repeatable shot-recognition experiments (cover / pull / square_cut).

Inputs (all read-only):
  --public-dir   folder written by extract_public_dataset.py (features.npz + manifest.csv) for the public dataset
  --old-cache    coachtesting\\processed_dataset (X_pose_sequences.npy, y_labels.npy, video_groups.npy, groups_test.npy,
                 fusion_final_cache\\cnn_features.npy)  - the existing broadcast training set
  --own-pose     folder with <clip>.npz pose files of the 13 own Camera 1 clips (timing diagnostic output)
  --own-cnn      own_cnn_feats.npy (production-CNN 1280-d features of the production window frames, full frame + crop)
  --models       production CNN (.keras) and LSTM (.keras) used read-only for the baseline
Output: a NEW folder --out with report.txt, results.json, candidate weights (never in production folders).

Protocol (fixed before looking at any own-clip result):
  * Public data: exact duplicates removed (SHA-256); NEAR-duplicates grouped (dHash of 3 frames <= 6 bits on all three,
    or cosine of mean CNN feature >= 0.985) so clips from the same broadcast moment never straddle a split.
    Group-aware stratified split: 20 % of groups = PUBLIC TEST (used once), 80 % = DEV. 5-fold group CV on DEV selects
    the LSTM epoch count; CNN head uses a fixed recipe.
  * Candidates (production architecture family, 50/50 probability fusion rule; no SVM/SVC anywhere):
      P0  production CNN + production LSTM (baseline, unchanged)
      L1  pose-normalised LSTM (production layer stack, 66-d input) trained on DEV (+ old broadcast set)
      C1  production MobileNetV2 frozen + retrained Dense(3) head on DEV frame features
      F1  0.5 C1 + 0.5 L1
  * Evaluation sets: public CV (DEV), PUBLIC TEST (held out), old broadcast test split (17 seq), OWN 13 clips
    (different domain; never used for training or selection in this script).
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse, csv, json, time
from pathlib import Path
import numpy as np

C = ["cover", "pull", "square_cut"]
L_R = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
PERM = list(range(33))
for a_, b_ in L_R: PERM[a_], PERM[b_] = b_, a_


# ---------------------------------------------------------------- features
def normalise(win, W, H, mirror=False):
    p = np.asarray(win, np.float32); xy = np.stack([p[:, :, 0] * W, p[:, :, 1] * H], -1)
    hip = (xy[:, 23] + xy[:, 24]) / 2; sh = (xy[:, 11] + xy[:, 12]) / 2
    torso = float(np.median(np.linalg.norm(sh - hip, axis=1))); f = (xy - hip.mean(0)) / max(torso, 1e-6)
    if mirror: f = f[:, PERM]; f[:, :, 0] = -f[:, :, 0]
    return f.reshape(len(p), 66).astype(np.float32)


def windows(pose_full, fps, seq=30, stride=5, target=30.0):
    k = max(1, int(round(fps / target))) if fps and fps > 0 else 1
    p = pose_full[::k]; p = p[np.isfinite(p[:, 0, 0])]
    if len(p) >= seq: return [p[s:s + seq] for s in range(0, len(p) - seq + 1, stride)]
    if len(p) >= 15:
        old, new = np.linspace(0, len(p) - 1, len(p)), np.linspace(0, len(p) - 1, seq); fl = p.reshape(len(p), -1)
        return [np.stack([np.interp(new, old, fl[:, j]) for j in range(fl.shape[1])], 1).reshape(seq, 33, 3)]
    return []


def select_window_raw(pose_full):        # production select_window (>=30 valid: linspace; 15-29: interpolation)
    v = np.isfinite(pose_full[:, 0, 0]); lms = pose_full[v].reshape(int(v.sum()), 99)
    if len(lms) >= 30: return lms[np.linspace(0, len(lms) - 1, 30).astype(int)]
    if len(lms) < 15: return None
    old, new = np.linspace(0, len(lms) - 1, len(lms)), np.linspace(0, len(lms) - 1, 30)
    return np.stack([np.interp(new, old, lms[:, j]) for j in range(99)], 1)


# ---------------------------------------------------------------- metrics
def metrics(y, p):
    cm = np.zeros((3, 3), int)
    for a_, b_ in zip(y, p): cm[a_, b_] += 1
    rec = [cm[i, i] / cm[i].sum() if cm[i].sum() else np.nan for i in range(3)]
    pre = [cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0 for i in range(3)]
    f1 = [2 * a_ * b_ / (a_ + b_) if (a_ + b_) > 0 else 0.0 for a_, b_ in zip(pre, rec)]
    return dict(n=int(cm.sum()), class_counts=cm.sum(1).tolist(), accuracy=round(float(np.trace(cm) / max(1, cm.sum())), 3),
                balanced_accuracy=round(float(np.nanmean(rec)), 3), macro_f1=round(float(np.mean(f1)), 3),
                recall=dict(zip(C, [round(float(x), 3) for x in rec])), precision=dict(zip(C, [round(float(x), 3) for x in pre])),
                f1=dict(zip(C, [round(float(x), 3) for x in f1])), confusion=cm.tolist(),
                largest_predicted_share=round(float(np.bincount(p, minlength=3).max() / max(1, len(p))), 3))


def boot_ci(y, p, groups=None, n=2000, seed=0):
    y, p = np.asarray(y), np.asarray(p); rng = np.random.default_rng(seed)
    ug = np.unique(groups) if groups is not None else None; vals = []
    for _ in range(n):
        if ug is None: idx = rng.integers(0, len(y), len(y))
        else:
            gs = rng.choice(ug, len(ug)); idx = np.concatenate([np.where(groups == g)[0] for g in gs])
        r = [np.mean(p[idx][y[idx] == c] == c) for c in range(3) if (y[idx] == c).any()]; vals.append(np.mean(r))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


# ---------------------------------------------------------------- data
def load_public(d: Path):
    z = np.load(d / "features.npz"); rows = list(csv.DictReader(open(d / "manifest.csv", encoding="utf-8")))
    vids = []
    for r in rows:
        if r.get("status") != "ok" or r.get("cls") not in C: continue
        k = r["key"]
        v = dict(key=k, rel=r["rel"], y=C.index(r["cls"]), split=r.get("split", ""), sha=r["sha256"], fps=float(z[f"{k}__fps"]),
                 W=float(z[f"{k}__W"]), H=float(z[f"{k}__H"]), pose=z[f"{k}__pose"], dhash=z[f"{k}__dhash"].astype(np.uint64))
        if f"{k}__cnn_feat" in z.files: v["cnn_feat"] = z[f"{k}__cnn_feat"].astype(np.float32); v["cnn_prob"] = z[f"{k}__cnn_prob"]
        vids.append(v)
    return vids


def dedup_and_group(vids, ham=6, cos=0.985):
    seen, keep, dups = {}, [], []
    for v in vids:
        if v["sha"] in seen: dups.append((v["rel"], seen[v["sha"]])); continue
        seen[v["sha"]] = v["rel"]; keep.append(v)
    n = len(keep); parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    H = np.stack([v["dhash"][:3] for v in keep]) if n else np.zeros((0, 3), np.uint64)
    M = np.stack([v["cnn_feat"].mean(0) for v in keep]) if n and "cnn_feat" in keep[0] else None
    if M is not None: M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    links = 0
    for i in range(n):
        x = np.bitwise_xor(H[i][None, :], H[i + 1:]); bits = np.array([[bin(int(t)).count("1") for t in row] for row in x]) if len(x) else np.zeros((0, 3))
        near = np.where((bits <= ham).all(1))[0] + i + 1 if len(bits) else []
        if M is not None: near = np.union1d(near, np.where(M[i + 1:] @ M[i] >= cos)[0] + i + 1)
        for j in near:
            a_, b_ = find(i), find(int(j))
            if a_ != b_: parent[b_] = a_; links += 1
    for i, v in enumerate(keep): v["group"] = f"pub_g{find(i)}"
    return keep, dups, links


def group_split(vids, frac=0.2, seed=7):
    rng = np.random.default_rng(seed); test_g = set()
    for c in range(3):
        gs = sorted({v["group"] for v in vids if v["y"] == c}); rng.shuffle(gs)
        sizes = {g: sum(1 for v in vids if v["group"] == g) for g in gs}; tot = sum(sizes.values()); acc = 0
        for g in gs:
            if acc >= frac * tot: break
            test_g.add(g); acc += sizes[g]
    return [v for v in vids if v["group"] not in test_g], [v for v in vids if v["group"] in test_g]


def group_folds(vids, k=5, seed=11):
    rng = np.random.default_rng(seed); fold = {}
    for c in range(3):
        gs = sorted({v["group"] for v in vids if v["y"] == c}); rng.shuffle(gs)
        load = np.zeros(k)
        for g in gs:
            f = int(np.argmin(load)); fold[g] = f; load[f] += sum(1 for v in vids if v["group"] == g)
    return np.array([fold[v["group"]] for v in vids])


# ---------------------------------------------------------------- models
def build_lstm(tf, nf=66):
    L = tf.keras.layers
    m = tf.keras.Sequential([L.LSTM(64, return_sequences=True, input_shape=(30, nf)), L.Dropout(0.3), L.LSTM(32), L.Dropout(0.3),
                             L.Dense(32, activation="relu"), L.BatchNormalization(), L.Dropout(0.3), L.Dense(3, activation="softmax")])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy"); return m


def lstm_rows(vids, mirror=True):
    X, y, g, owner = [], [], [], []
    for i, v in enumerate(vids):
        for mir in ((False, True) if mirror else (False,)):
            for w in windows(v["pose"], v["fps"]):
                X.append(normalise(w, v["W"], v["H"], mir)); y.append(v["y"]); g.append(v["group"]); owner.append(i)
    return (np.stack(X) if X else np.zeros((0, 30, 66), np.float32)), np.array(y), np.array(g), np.array(owner)


def weights(y, g, cap=8):
    n_v = {v: int(np.sum(g == v)) for v in np.unique(g)}; w = np.array([min(1.0, cap / n_v[v]) for v in g])
    tot = np.array([w[y == k].sum() for k in range(3)]); w = w * (tot.sum() / (3 * np.maximum(tot, 1e-9)))[y]; return (w / w.mean()).astype(np.float32)


def predict_videos_lstm(m, vids):
    """Mean of window probabilities (and their mirrored copies) per video; one batched predict call."""
    F, owner = [], []
    for i, v in enumerate(vids):
        for w in windows(v["pose"], v["fps"]):
            F.append(normalise(w, v["W"], v["H"])); F.append(normalise(w, v["W"], v["H"], True)); owner += [i, i]
    out = np.full((len(vids), 3), 1 / 3)
    if F:
        P = m.predict(np.stack(F), verbose=0, batch_size=256); owner = np.array(owner)
        for i in range(len(vids)):
            if (owner == i).any(): out[i] = P[owner == i].mean(0)
    return out


def train_head(tf, X, y, g, epochs=60, seed=42):
    tf.keras.utils.set_random_seed(seed); L = tf.keras.layers
    h = tf.keras.Sequential([L.Dropout(0.2, input_shape=(1280,)), L.Dense(3, activation="softmax")])
    h.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    h.fit(X, y, sample_weight=weights(y, g, cap=240), batch_size=64, epochs=epochs, verbose=0, shuffle=True); return h


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--public-dir", required=True); ap.add_argument("--old-cache", required=True); ap.add_argument("--own-pose", required=True)
    ap.add_argument("--own-cnn", required=True); ap.add_argument("--prod-cnn", required=True); ap.add_argument("--prod-lstm", required=True)
    ap.add_argument("--old-inventory", default=None, help="video_inventory.csv (width/height per training video)")
    ap.add_argument("--out", required=True); ap.add_argument("--max-epochs", type=int, default=60); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    import tensorflow as tf
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False); LOG = []
    def log(s=""): print(s, flush=True); LOG.append(str(s))
    R = dict(protocol=__doc__.strip().split("Protocol")[1].strip(), created=time.strftime("%Y-%m-%d %H:%M"))
    # ---- data
    pub_all = load_public(Path(a.public_dir)); pub, dups, links = dedup_and_group(pub_all)
    from collections import Counter, defaultdict
    gsz = Counter(v["group"] for v in pub); gsplit = defaultdict(set); gcls = defaultdict(set)
    for v in pub: gsplit[v["group"]].add(v["split"]); gcls[v["group"]].add(v["y"])
    too_short = [v["rel"] for v in pub if not windows(v["pose"], v["fps"])]
    R_pre = dict(public_loaded=len(pub_all), exact_duplicate_pairs=dups, near_duplicate_groups_size_gt1=sum(1 for n in gsz.values() if n > 1),
                 largest_group=max(gsz.values()) if gsz else 0, groups_spanning_original_splits=sum(1 for g in gsplit if len(gsplit[g]) > 1),
                 groups_with_mixed_labels=sum(1 for g in gcls if len(gcls[g]) > 1), excluded_too_few_pose_frames=len(too_short))
    pub = [v for v in pub if windows(v["pose"], v["fps"])]
    dev, test = group_split(pub); folds = group_folds(dev)
    R["data"] = dict(public_used=len(pub), public_class_counts=np.bincount([v["y"] for v in pub], minlength=3).tolist(),
                     exact_duplicates_removed=len(dups), near_duplicate_links=links, public_groups=len({v["group"] for v in pub}),
                     dev=len(dev), test=len(test), dev_class_counts=np.bincount([v["y"] for v in dev], minlength=3).tolist(),
                     test_class_counts=np.bincount([v["y"] for v in test], minlength=3).tolist())
    R["data"].update({k: v for k, v in R_pre.items() if k != "exact_duplicate_pairs"}); R["data"]["exact_duplicate_pairs"] = R_pre["exact_duplicate_pairs"]
    log(f"DATA {json.dumps(R['data'])}")
    oc = Path(a.old_cache); Xo = np.load(oc / "X_pose_sequences.npy"); yo = np.load(oc / "y_labels.npy"); go = np.load(oc / "video_groups.npy")
    old_test = np.array([g in set(np.load(oc / "groups_test.npy").tolist()) for g in go])
    own = []
    for f in sorted(Path(a.own_pose).glob("*.npz")):
        z = np.load(f); s = f.stem; lab = "square_cut" if s.startswith("squarecut") else "pull" if s.startswith("pull") else "cover"
        own.append(dict(rel=s, y=C.index(lab), group=f"own_{s}", pose=z["pose"], fps=float(z["fps"]), W=float(z["W"]), H=float(z["H"])))
    ownc = np.load(a.own_cnn, allow_pickle=True).item()
    for v in own: v["cnn_feat"] = ownc[v["rel"]]["full_feat"]
    # ---- baseline P0 (production models, unchanged) on public test + own
    cnn = tf.keras.models.load_model(a.prod_cnn, compile=False); lstm0 = tf.keras.models.load_model(a.prod_lstm, compile=False)
    head0 = tf.keras.Sequential([tf.keras.layers.InputLayer(input_shape=(1280,)), cnn.layers[-1]])        # production Dense head
    def p0(vs):
        ps = []
        for v in vs:
            cp = head0.predict(v["cnn_feat"], verbose=0).mean(0) if "cnn_feat" in v else np.full(3, 1 / 3)
            w = select_window_raw(v["pose"]); lp = lstm0.predict(w[None].astype(np.float32), verbose=0)[0] if w is not None else np.full(3, 1 / 3)
            ps.append(0.5 * cp + 0.5 * lp)
        return np.stack(ps)
    res = {}
    for name, vs in (("public_test", test), ("own13", own)):
        pp = p0(vs); y = np.array([v["y"] for v in vs]); pr = pp.argmax(1)
        m = metrics(y, pr); m["ci95"] = boot_ci(y, pr, np.array([v["group"] for v in vs])); res.setdefault("P0_production", {})[name] = m
    log(f"P0 production: public_test bal {res['P0_production']['public_test']['balanced_accuracy']}  own13 bal {res['P0_production']['own13']['balanced_accuracy']}")
    # ---- L1: epoch selection by group CV on DEV (+ old broadcast dev pool in every training fold)
    old_dev = np.where(~old_test)[0]
    WH = {}
    if a.old_inventory:
        WH = {r["rel"]: (float(r["width"]), float(r["height"])) for r in csv.DictReader(open(a.old_inventory, encoding="utf-8"))}
    wh = lambda i: WH.get(str(go[i]), (1920.0, 1080.0))
    Xold = np.concatenate([np.stack([normalise(Xo[i].reshape(30, 33, 3), *wh(i), m_) for i in old_dev]) for m_ in (False, True)])
    yold = np.concatenate([yo[old_dev]] * 2); gold = np.concatenate([np.array([f"old_{g}" for g in go[old_dev]])] * 2)
    Xd, yd, gd, od = lstm_rows(dev)
    curves = np.zeros(a.max_epochs); oof = np.zeros((a.max_epochs, len(dev)), int)
    for f in range(5):
        tf.keras.utils.set_random_seed(100 + f)
        if not (folds == f).any(): continue
        tr = folds[od] != f; Xa = np.concatenate([Xd[tr], Xold]); ya = np.concatenate([yd[tr], yold]); ga = np.concatenate([gd[tr], gold])
        m = build_lstm(tf); vi = np.where(folds == f)[0]; vv = [dev[i] for i in vi]
        class CB(tf.keras.callbacks.Callback):
            def on_epoch_end(s, ep, logs=None): oof[ep, vi] = predict_videos_lstm(m, vv).argmax(1)
        m.fit(Xa, ya, sample_weight=weights(ya, ga), batch_size=32, epochs=a.max_epochs, verbose=0, shuffle=True, callbacks=[CB()])
        log(f"  CV fold {f}: trained {int(tr.sum())} pub windows + {len(Xold)} old")
    ydv = np.array([v["y"] for v in dev])
    bal = np.array([np.mean([np.mean(oof[e][ydv == c] == c) for c in range(3)]) for e in range(a.max_epochs)])
    sm = np.convolve(bal, np.ones(5) / 5, mode="same"); sm[:9] = -1; E = int(np.argmax(sm)) + 1
    res["L1_pose_lstm"] = dict(cv=dict(epoch=E, smoothed_bal=round(float(sm[E - 1]), 3), **metrics(ydv, oof[E - 1])))
    log(f"L1 CV: epoch {E}, OOF bal {res['L1_pose_lstm']['cv']['balanced_accuracy']}")
    # ---- C1 CNN head CV on DEV (fixed recipe)
    oofc = np.zeros((len(dev), 3))
    for f in range(5):
        tr = [i for i in range(len(dev)) if folds[i] != f]; va = [i for i in range(len(dev)) if folds[i] == f]
        if not va: continue
        X = np.concatenate([dev[i]["cnn_feat"] for i in tr]); y = np.concatenate([[dev[i]["y"]] * len(dev[i]["cnn_feat"]) for i in tr])
        g = np.concatenate([[dev[i]["group"]] * len(dev[i]["cnn_feat"]) for i in tr]); h = train_head(tf, X, y, g)
        for i in va: oofc[i] = h.predict(dev[i]["cnn_feat"], verbose=0).mean(0)
    res["C1_cnn_head"] = dict(cv=metrics(ydv, oofc.argmax(1)))
    log(f"C1 CV: OOF bal {res['C1_cnn_head']['cv']['balanced_accuracy']}")
    # ---- final models on all DEV, several seeds; evaluate PUBLIC TEST, OLD TEST, OWN13 once
    Xa = np.concatenate([Xd, Xold]); ya = np.concatenate([yd, yold]); ga = np.concatenate([gd, gold])
    Xc = np.concatenate([v["cnn_feat"] for v in dev]); yc = np.concatenate([[v["y"]] * len(v["cnn_feat"]) for v in dev]); gc = np.concatenate([[v["group"]] * len(v["cnn_feat"]) for v in dev])
    old_t = np.where(old_test)[0]
    per_seed = []
    for s in range(a.seeds):
        tf.keras.utils.set_random_seed(42 + s); ml = build_lstm(tf); ml.fit(Xa, ya, sample_weight=weights(ya, ga), batch_size=32, epochs=E, verbose=0, shuffle=True)
        hc = train_head(tf, Xc, yc, gc, seed=42 + s)
        def pred(vs):
            lp = predict_videos_lstm(ml, vs); cp = np.stack([hc.predict(v["cnn_feat"], verbose=0).mean(0) for v in vs]); return lp, cp, 0.5 * lp + 0.5 * cp
        row = {}
        for name, vs in (("public_test", test), ("own13", own)):
            lp, cp, fp = pred(vs); y = np.array([v["y"] for v in vs]); gr = np.array([v["group"] for v in vs])
            row[name] = {k: dict(**metrics(y, P.argmax(1)), ci95=boot_ci(y, P.argmax(1), gr)) for k, P in (("L1", lp), ("C1", cp), ("F1", fp))}
            row[name]["per_clip_F1"] = {v["rel"]: [round(float(x), 3) for x in q] for v, q in zip(vs, fp)} if name == "own13" else None
        Xot = np.stack([normalise(Xo[i].reshape(30, 33, 3), *wh(i)) for i in old_t]); Xotm = np.stack([normalise(Xo[i].reshape(30, 33, 3), *wh(i), True) for i in old_t])
        row["old_test_L1"] = metrics(yo[old_t], ((ml.predict(Xot, verbose=0) + ml.predict(Xotm, verbose=0)) / 2).argmax(1))
        per_seed.append(row)
        log(f"seed {s}: public_test F1 bal {row['public_test']['F1']['balanced_accuracy']} L1 {row['public_test']['L1']['balanced_accuracy']} C1 {row['public_test']['C1']['balanced_accuracy']} | "
            f"own13 F1 {row['own13']['F1']['balanced_accuracy']} L1 {row['own13']['L1']['balanced_accuracy']} C1 {row['own13']['C1']['balanced_accuracy']} | old_test L1 {row['old_test_L1']['balanced_accuracy']}")
        if s == 0:
            cd = out / "candidate_public_v1"; cd.mkdir(); ml.save(cd / "lstm.keras"); hc.save(cd / "cnn_head.keras")
    res["final_per_seed"] = per_seed
    def spread(key, sub, model):
        v = [r[key][model]["balanced_accuracy"] for r in per_seed]; return dict(mean=round(float(np.mean(v)), 3), min=min(v), max=max(v))
    res["summary"] = {f"{k}/{m_}": spread(k, None, m_) for k in ("public_test", "own13") for m_ in ("L1", "C1", "F1")}
    R["results"] = res
    (out / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    (out / "report.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"outputs: {out}")


if __name__ == "__main__":
    main()
