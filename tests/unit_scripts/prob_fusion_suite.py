"""Synthetic tests for src/cricket_v2/prob_fusion.py. They check the logic only - they say nothing about accuracy on real cricket data.
Run from the v2 folder:  python tests\\test_prob_fusion.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from cricket_v2 import prob_fusion as pf

results = []
def test(f):
    try: f(); results.append((f.__name__, "PASS", ""))
    except Exception as e: results.append((f.__name__, "FAIL", repr(e)))
    return f

@test
def validate_accepts_and_rejects():
    assert pf.validate_probs([[0.2, 0.5, 0.3], [1, 0, 0]])["ok"]
    for bad in ([[0.2, 0.5, 0.2]], [[1.2, -0.1, -0.1]], [[np.nan, 0.5, 0.5]], [[np.inf, 0, 0]], [[0.5, 0.5]], [[0.95, 2.18, -0.17]]):
        assert not pf.validate_probs(bad)["ok"], bad

@test
def svm_decision_scores_are_refused():
    svm_scores = [0.958, 2.178, -0.167]                    # real SVM output from step 1: NOT probabilities
    try: pf.fuse([0.5, 0.3, 0.2], svm_scores); raise AssertionError("SVM scores were accepted")
    except ValueError as e: assert "LSTM" in str(e)

@test
def equal_weight_arithmetic():
    c = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]]); l = np.array([[0.2, 0.5, 0.3], [0.5, 0.4, 0.1]])
    f, p = pf.fuse(c, l); assert np.allclose(f, 0.5 * c + 0.5 * l) and np.allclose(f.sum(1), 1) and p.tolist() == [0, 2], (f, p)
    f1, _ = pf.fuse(c[0], l[0]); assert f1.shape == (3,)
    try: pf.fuse(c, l, w_cnn=1.5); raise AssertionError
    except ValueError: pass

@test
def order_check_detects_swapped_columns():
    rng = np.random.default_rng(0); y = np.repeat([0, 1, 2], 20); p = np.full((60, 3), 0.1); p[np.arange(60), y] = 0.8
    assert not pf.order_check(p, y)["flagged_order_mismatch"]
    swapped = p[:, [1, 0, 2]]; r = pf.order_check(swapped, y); assert r["flagged_order_mismatch"] and r["best_permutation"] == "1,0,2", r
    const = np.tile([0.45, 0.30, 0.25], (60, 1)); r2 = pf.order_check(const, y); assert not r2["informative"] and not r2["flagged_order_mismatch"]

@test
def metrics_match_hand_computation():
    # same confusion as the original notebook's 50/50 probability fusion on the 17 held-out sequences
    y = np.array([0] * 11 + [1] * 2 + [2] * 4); pred = np.array([0] * 11 + [0, 0] + [0, 0, 2, 2])
    m = pf.metrics(y, pred); assert m["confusion_rows_true_cols_pred"] == [[11, 0, 0], [2, 0, 0], [2, 0, 2]]
    assert abs(m["accuracy"] - 13 / 17) < 1e-9 and abs(m["balanced_accuracy"] - (1 + 0 + 0.5) / 3) < 1e-9 and abs(m["macro_f1"] - 0.504) < 0.01, m
    always_cover = pf.metrics(y, np.zeros(17, int)); assert abs(always_cover["accuracy"] - 11 / 17) < 1e-9 and abs(always_cover["balanced_accuracy"] - 1 / 3) < 1e-9

if __name__ == "__main__":
    w = max(len(n) for n, _, _ in results)
    for n, s, e in results: print(f"{s:5s} {n:{w}s} {e}")
    fails = [r for r in results if r[1] == "FAIL"]; print(f"\n{len(results) - len(fails)}/{len(results)} synthetic tests passed"); sys.exit(1 if fails else 0)
