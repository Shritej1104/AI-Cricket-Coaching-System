"""Camera-independent pose features (candidate): pixel coordinates, centred on the window's mean hip centre and scaled by the
window's median torso length, so framing, zoom and portrait/landscape aspect no longer matter. Optional horizontal mirror
(left/right landmark swap) = handedness augmentation (a mirrored cover drive is still a cover drive)."""
import numpy as np
L_R = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
       (27, 28), (29, 30), (31, 32)]
PERM = list(range(33))
for a, b in L_R: PERM[a], PERM[b] = b, a
def normalise(win_norm_xyz, W, H, mirror=False):
    """win: (T, 33, 3) MediaPipe normalised coords of ONE window -> (T, 66)."""
    p = np.asarray(win_norm_xyz, np.float32)
    xy = np.stack([p[:, :, 0] * W, p[:, :, 1] * H], -1)
    hip = (xy[:, 23] + xy[:, 24]) / 2; sh = (xy[:, 11] + xy[:, 12]) / 2
    torso = float(np.median(np.linalg.norm(sh - hip, axis=1)))
    f = (xy - hip.mean(0)) / max(torso, 1e-6)
    if mirror:
        f = f[:, PERM]; f[:, :, 0] = -f[:, :, 0]
    return f.reshape(len(p), 66).astype(np.float32)
def windows_from_clip(pose_full, fps, seq=30, stride=5, target_fps=30.0):
    """Training-like windows from a clip: resample to ~30 fps (every k-th frame), keep valid pose frames in order (training
    used consecutive valid frames), slide 30-frame windows. Short clips (15-29 valid) -> one interpolated window (as training)."""
    k = max(1, int(round(fps / target_fps)))
    p = pose_full[::k]; v = np.isfinite(p[:, 0, 0]); p = p[v]
    if len(p) >= seq:
        starts = list(range(0, len(p) - seq + 1, stride)) or [0]
        return [p[s:s + seq] for s in starts]
    if len(p) >= 15:
        old = np.linspace(0, len(p) - 1, len(p)); new = np.linspace(0, len(p) - 1, seq)
        flat = p.reshape(len(p), -1); out = np.stack([np.interp(new, old, flat[:, j]) for j in range(flat.shape[1])], 1)
        return [out.reshape(seq, 33, 3)]
    return []
