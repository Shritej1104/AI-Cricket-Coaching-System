"""Personalised balance assessment with a leave-one-out baseline (16 Nov 2026).

Quantity: follow_through_sway = sideways range of the hip centre in the 0.5 s after the hand-speed peak, in torso lengths,
camera-stabilised (cricket_v2.technique). Its 'sensitivity' is how much it changes when the hand-speed peak is moved by its
typical error (+/-167 ms); that is the measurement's timing uncertainty.

Reference baseline: your own Camera 1 clips whose value is stable (sensitivity <= 0.5 x value). Problems fixed here:
  1. Self-inclusion: a clip that is itself in the baseline was compared with a baseline containing it. Now the clip is
     identified by the SHA-256 of the video file (and, as a fallback, the file name) and EXCLUDED from its own reference
     (leave-one-out).
  2. Too-small reference: with fewer than N_MIN_REF stable reference clips the system says it cannot assess reliably.
  3. Strength of evidence: the decision uses the LOWER end of the clip's plausible range (value - sensitivity) and
     non-parametric reference statistics (no normal-distribution assumption):
       - 'off_balance'        lower end above EVERY reference clip (reported as a mistake). For a shot like your usual ones
                              the chance of exceeding all n reference values is 1/(n+1) even before the timing allowance.
       - 'higher_than_usual'  lower end above the reference upper quartile but not above all reference clips: reported as an
                              observation only, not as a mistake.
       - 'within_usual'       otherwise.
       - 'cannot_assess'      measurement unstable or missing, footage not from the Camera 1 set-up, or reference too small.
  4. Clips that are themselves clearly off balance (leave-one-out status 'off_balance') are left out of the reference for
     every other assessment, so one unusual finish does not widen the 'usual' range.
These rules were written on 16 Nov 2026 from the statistical argument above, after the per-clip values were already
known; on your 13 clips they give the same single flag (cover1) as the previous rule (lower end > upper quartile).
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

N_MIN_REF = 8                  # minimum number of stable reference clips (excluding the clip being assessed)
STABLE_FRACTION = 0.5          # value is 'stable' if sensitivity <= 0.5 x value (same rule as pipeline.analyse)
BASELINE_REL = Path("results") / "diagnostics" / "balance_baseline_20261116" / "balance_baseline.json"


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_baseline(root) -> dict:
    p = Path(root) / BASELINE_REL
    return json.loads(p.read_text(encoding="utf-8"))


def is_stable(value, sens):
    return value is not None and sens is not None and np.isfinite(value) and sens <= STABLE_FRACTION * abs(value)


def compare(value, sens, baseline: dict, clip_sha: str | None = None, clip_name: str | None = None,
            footage_is_camera1: bool = True) -> dict:
    """Returns a dict with status, the reference actually used and plain-language reasons."""
    out = dict(status="cannot_assess", value=value, sensitivity=sens, reasons=[], excluded=[], n_ref=0)
    if not footage_is_camera1:
        out["reasons"].append("the balance baseline comes from your front-on Camera 1 set-up, so it is not valid for this footage")
        return out
    if value is None:
        out["reasons"].append("the balance after the shot could not be measured (the moment of the shot or enough pose frames were not found)")
        return out
    if not is_stable(value, sens):
        out["reasons"].append("the measurement depends too much on the exact moment of the shot")
        out["detail"] = (f"it would change by up to {sens:.2f} of {value:.2f} torso lengths if the moment of the shot is off by its typical "
                         f"error (stable only if the change is at most {STABLE_FRACTION:.0%} of the value)")
        return out
    ref, excl = [], []
    for c in baseline.get("clips", []):
        same = (c.get("sha256") == clip_sha) if (clip_sha and c.get("sha256")) else bool(clip_name and c.get("clip") == clip_name)
        if same:
            excl.append(c["clip"]); continue
        if c.get("stable") and c.get("loo_status") != "off_balance":    # the usual range is built from usual finishes only
            ref.append(c)
        elif c.get("stable"):
            out.setdefault("left_out_as_off_balance", []).append(c["clip"])
    out["excluded"] = excl; out["n_ref"] = len(ref); out["reference_clips"] = [c["clip"] for c in ref]
    if len(ref) < N_MIN_REF:
        out["reasons"].append("there are not enough of your recorded shots to compare it with")
        out["detail"] = f"only {len(ref)} stable reference clips are available; at least {N_MIN_REF} are needed"
        return out
    v = np.array([c["value"] for c in ref], float); lower = value - sens
    out.update(reference_values=[round(float(x), 3) for x in v], median=round(float(np.median(v)), 3), p75=round(float(np.percentile(v, 75)), 3),
               max=round(float(v.max()), 3), lower=round(float(lower), 3), upper=round(float(value + sens), 3),
               n_below_lower=int((v < lower).sum()), n_below_value=int((v < value).sum()))
    if lower > v.max():
        out["status"] = "off_balance"
    elif lower > np.percentile(v, 75):
        out["status"] = "higher_than_usual"
    else:
        out["status"] = "within_usual"
    return out


def make_baseline(per_clip: dict, sha: dict, labels: dict, source: str) -> dict:
    """per_clip: clip -> {value, sens}; sha: clip -> sha256 of the video file; labels: clip -> shot label."""
    clips = []
    for c, v in sorted(per_clip.items()):
        if not v: continue
        clips.append(dict(clip=c, shot=labels.get(c), value=v["value"], sensitivity=v["sens"], stable=bool(is_stable(v["value"], v["sens"])),
                          sha256=sha.get(c)))
    # leave-one-out status of every baseline clip against the other stable clips (one pass); clips that are themselves clearly
    # off balance are then left out of the reference for every other assessment, so they do not widen the 'usual' range
    first = dict(clips=[dict(c, loo_status=None) for c in clips])
    for c in clips:
        c["loo_status"] = compare(c["value"], c["sensitivity"], first, clip_sha=c["sha256"], clip_name=c["clip"])["status"]
    st = [c for c in clips if c["stable"]]
    return dict(quantity="follow_through_sway (torso lengths)", stable_rule=f"sensitivity <= {STABLE_FRACTION} x value", n_clips=len(clips),
                n_stable=len(st), stable_per_shot={s: sum(1 for c in st if c["shot"] == s) for s in sorted({c["shot"] for c in st})},
                clips=clips, source=source, n_min_reference=N_MIN_REF)
