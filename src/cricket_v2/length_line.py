"""Ball length and line from the bounce point in PITCH coordinates (via the camera calibration).

Length: distance of the bounce point from the batter's stumps along the pitch (m).
  Class boundaries are CONFIGURABLE ASSUMPTIONS, not laws of cricket: good length depends on bowler pace and batter
  height. Defaults (full < 4 m, good 4-8 m, short > 8 m) are carried over from the baseline notebook and are
  NOT justified by data - set them with your coach/reference and record them in the report.
Line: lateral offset from the middle stump (m). 'off' / 'middle' / 'leg' with a configurable band; which side is OFF is given
  by off_side_sign (+1 if +x of the pitch frame is the off side for this batter, else -1).
Sensitivity: the bounce pixel is perturbed by +/- sens_px; if the class changes, the result is flagged boundary_sensitive.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .calibration import Calibration


@dataclass
class LengthLineConfig:
    full_max_m: float = 4.0
    good_max_m: float = 8.0
    middle_band_m: float = 0.15       # |offset| <= band -> 'middle' (stump half-width 0.114 m + margin; assumption)
    sens_px: float = 10.0
    off_side_sign: int = 1
    thresholds_justified: bool = False


def _length_class(d, cfg):
    return "full" if d < cfg.full_max_m else ("good_length" if d < cfg.good_max_m else "short")


def _line_class(off, cfg):
    return "middle" if abs(off) <= cfg.middle_band_m else ("off" if off > 0 else "leg")


def classify_bounce(bounce_px, cal: Calibration | None, cfg: LengthLineConfig | None = None) -> dict:
    cfg = cfg or LengthLineConfig()
    out = dict(bounce_px=list(map(float, bounce_px)) if bounce_px is not None else None, length=None, line=None,
               distance_from_batter_m=None, offset_from_middle_m=None, calibration="none", status="not_available")
    if bounce_px is None or cal is None:
        out["status"] = "not_available: " + ("no bounce" if bounce_px is None else "no calibration (image-only values are not pitch positions)"); return out
    w = cal.to_world(bounce_px)[0]; d, off = float(w[1]), float(w[0] * cfg.off_side_sign)
    on_pitch = (-1.6 <= w[0] <= 1.6) and (-2.0 <= d <= 21.5)
    L, Ln = _length_class(d, cfg), _line_class(off, cfg)
    sens = set(); sl = set()
    for dx, dy in [(s, t) for s in (-cfg.sens_px, cfg.sens_px) for t in (-cfg.sens_px, cfg.sens_px)]:
        ww = cal.to_world([bounce_px[0] + dx, bounce_px[1] + dy])[0]
        sens.add(_length_class(float(ww[1]), cfg)); sl.add(_line_class(float(ww[0] * cfg.off_side_sign), cfg))
    out.update(length=L, line=Ln, distance_from_batter_m=d, offset_from_middle_m=off, world_xy_m=[float(w[0]), float(w[1])],
               length_boundary_sensitive=len(sens | {L}) > 1, line_boundary_sensitive=len(sl | {Ln}) > 1,
               calibration=f"homography ({cal.quality}; rms {cal.rms_world_m:.3f} m)", thresholds_justified=cfg.thresholds_justified,
               status="estimate" if on_pitch else "rejected_off_pitch_after_calibration")
    if not on_pitch: out["length"] = out["line"] = None
    out["label"] = "pitch-plane estimate; accuracy NOT validated against measured bounce marks"
    return out
