"""Repeatability / plausibility check of the technique measurements over a batch run (no ground truth exists, so this is
NOT an accuracy evaluation). For every measurement:
  * availability     - on how many clips it could be computed;
  * jitter           - median pose noise (+/-2 frames) ;
  * sensitivity      - median change when the anchor event is off by its measured timing error;
  * within-shot spread - range across your clips of the same shot (natural variation + measurement error);
  * usable           - sensitivity < 0.5 x within-shot spread on the median (otherwise the measurement cannot separate one of
                       your shots from another and is marked unstable);
  * leave-one-out flags - how often a clip falls outside the range of your OTHER clips of the same shot.
Writes technique_evaluation.json/.txt into the batch folder (new files).
  python scripts\\evaluate_technique.py results\\app\\<batch folder>
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricket_v2.coach_app import label_from_name
from cricket_v2 import technique

d = Path(sys.argv[1]); rows = []
for f in sorted(d.glob("*/*_result.json")):
    R = json.loads(f.read_text(encoding="utf-8")); t = R.get("technique") or {}
    rows.append(dict(clip=R["clip"], shot=label_from_name(R["clip"]), values=t.get("values") or {}, notes=t.get("notes", [])))
ref = dict(profile="batch", clips=[dict(clip=r["clip"], shot=r["shot"], values=r["values"]) for r in rows])
out = {}; L = [f"Technique measurement check over {len(rows)} clips in {d} (no ground truth: repeatability/plausibility only)", ""]
L.append(f"{'measurement':22s} {'avail':>5s} {'jitter':>7s} {'sens':>7s} {'spread':>7s} usable  flagged(LOO)  values by shot (median)")
for k, (lab, unit, anchor, _) in technique.METRICS.items():
    have = [r for r in rows if k in r["values"]]
    if not have:
        out[k] = dict(available=0); L.append(f"{k:22s} {0:>5d}"); continue
    jit = np.median([r["values"][k]["jitter"] for r in have if r["values"][k].get("jitter") is not None] or [np.nan])
    sen = np.median([r["values"][k]["sensitivity"] for r in have if r["values"][k].get("sensitivity") is not None] or [np.nan])
    spreads, by = [], {}
    for s in ("cover", "pull", "square_cut"):
        v = [r["values"][k]["value"] for r in have if r["shot"] == s]
        by[s] = round(float(np.median(v)), 2) if v else None
        if len(v) >= 3: spreads.append(max(v) - min(v))
    spread = float(np.median(spreads)) if spreads else np.nan
    usable = bool(np.isfinite(spread) and (not np.isfinite(sen) or sen < 0.5 * spread))
    flags = 0; comparable = 0
    for r in have:
        c = technique.compare(dict(values={k: r["values"][k]}), ref, r["shot"], r["clip"])["metrics"][k]
        if c["status"] != "no_reference": comparable += 1
        if c["status"] in ("above_your_range", "below_your_range"): flags += 1
    out[k] = dict(label=lab, unit=unit, anchor=anchor, available=len(have), median_jitter=None if not np.isfinite(jit) else round(float(jit), 3),
                  median_sensitivity=None if not np.isfinite(sen) else round(float(sen), 3), median_within_shot_spread=None if not np.isfinite(spread) else round(spread, 3),
                  usable=usable, loo_flagged=flags, loo_comparable=comparable, median_by_shot=by)
    L.append(f"{k:22s} {len(have):>5d} {jit:7.2f} {sen:7.2f} {spread:7.2f} {'yes' if usable else 'NO ':>6s}  {flags:>3d}/{comparable:<3d}       {by}")
L += ["", "notes per clip:"] + [f"  {r['clip']}: {'; '.join(r['notes']) or 'none'}" for r in rows]
(d / "technique_evaluation.json").write_text(json.dumps(dict(clips=len(rows), metrics=out), indent=1), encoding="utf-8")
(d / "technique_evaluation.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
