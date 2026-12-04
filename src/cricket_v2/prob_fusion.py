"""EXPERIMENTAL - equal-weight PROBABILITY fusion of the existing CNN and LSTM softmax outputs.

Status: diagnostic only. NOT wired into shot_inference.py or run_coaching_system.py; the saved SVM fusion classifier is untouched and
stays available for comparison and rollback.

Rules enforced here:
  * both inputs must be genuine probability vectors (finite, non-negative, rows sum to 1 within tolerance) or fusion is REFUSED;
  * SVM decision scores are never accepted as probabilities and never softmaxed (they fail validate_probs by construction when not in [0,1] / sum != 1);
  * class order is cover=0, pull=1, square_cut=2 everywhere. The .keras files do not store class names, so order can only be checked
    empirically (order_check), never read from the model;
  * the weight is fixed at 0.5. There is deliberately no weight search in this module; any later weight selection needs a validation set that
    neither CNN nor LSTM was trained on (which sequences they saw is NOT recorded in the notebooks - confirm first).
"""
from __future__ import annotations
from itertools import permutations
import numpy as np

CLASS_NAMES = ["cover", "pull", "square_cut"]
DEFAULT_TOL = 1e-3


def validate_probs(p, tol: float = DEFAULT_TOL) -> dict:
    a = np.asarray(p, dtype=np.float64); problems = []
    if a.ndim < 1 or a.shape[-1] != 3:
        problems.append(f"last dimension must be 3 classes, got shape {list(a.shape)}")
    finite = bool(np.isfinite(a).all())
    if not finite: problems.append("contains NaN/inf")
    if finite and (a < 0).any(): problems.append(f"negative value (min {a.min():.6g})")
    if finite and a.ndim >= 1 and a.shape[-1] == 3:
        s = a.sum(axis=-1)
        if not np.allclose(s, 1.0, atol=tol): problems.append(f"row sums outside 1+/-{tol} (min {s.min():.6f}, max {s.max():.6f})")
    return dict(ok=not problems, problems=problems, shape=list(a.shape))


def fuse(cnn_p, lstm_p, w_cnn: float = 0.5):
    """fused = w_cnn * cnn + (1 - w_cnn) * lstm ; returns (fused, argmax). Default and only experimental setting: w_cnn = 0.5."""
    if not (0.0 <= w_cnn <= 1.0): raise ValueError("w_cnn must be in [0, 1]")
    for name, p in (("CNN", cnn_p), ("LSTM", lstm_p)):
        v = validate_probs(p)
        if not v["ok"]: raise ValueError(f"{name} output is not a valid probability vector: {v['problems']}")
    a, b = np.asarray(cnn_p, np.float64), np.asarray(lstm_p, np.float64)
    if a.shape != b.shape: raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    fused = w_cnn * a + (1.0 - w_cnn) * b
    return fused, fused.argmax(-1)


def order_check(probs, y, flag_gain: float = 0.20) -> dict:
    """Empirical class-order check: accuracy of argmax under every permutation of the 3 output columns.
    Flags a problem only if a non-identity permutation beats identity by >= flag_gain. If the model predicts one class for everything
    the test is uninformative and says so."""
    probs = np.asarray(probs, float); y = np.asarray(y, int); pred = probs.argmax(1)
    hist = np.bincount(pred, minlength=3).tolist(); accs = {}
    for perm in permutations(range(3)):
        accs[",".join(map(str, perm))] = float((np.asarray(perm)[pred] == y).mean())
    ident = accs["0,1,2"]; best = max(accs, key=accs.get)
    return dict(n=int(len(y)), argmax_histogram=hist, identity_accuracy=ident, best_permutation=best, best_accuracy=accs[best],
                accuracy_by_permutation=accs, flagged_order_mismatch=bool(best != "0,1,2" and accs[best] - ident >= flag_gain),
                informative=bool(sum(1 for h in hist if h > 0) > 1),
                note="uninformative: model predicts a single class" if sum(1 for h in hist if h > 0) <= 1 else "")


def metrics(y, pred) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
    y = np.asarray(y, int); pred = np.asarray(pred, int); cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    recall = {CLASS_NAMES[i]: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None) for i in range(3)}
    return dict(n=int(len(y)), accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
                confusion_rows_true_cols_pred=cm.tolist(), per_class_recall=recall, predicted_histogram=np.bincount(pred, minlength=3).tolist())
