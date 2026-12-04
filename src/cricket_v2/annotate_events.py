"""Manual timing annotation tool (run locally; needs a display).

  python -m cricket_v2.annotate_events <camera1_video> <clip_name> <annotator>

Keys: d/a = next/previous frame, D/A = +/-10 frames, 1 stride_init, 2 stride_complete, 3 downswing_onset, 4 peak_hand_speed
(marks the CURRENT frame), u = undo last, s = save and quit, ESC = quit without saving.
Saves/appends to annotations/timing_annotations.csv (inside v2). Annotate WITHOUT looking at the algorithm's predictions first.
"""
import sys
from pathlib import Path
import pandas as pd
from .safe_io import V2_ROOT, safe_to_csv

KEYS = {ord("1"): "stride_init", ord("2"): "stride_complete", ord("3"): "downswing_onset", ord("4"): "peak_hand_speed"}


def main(video, clip, annotator):
    import cv2
    cap = cv2.VideoCapture(str(video)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    i, marks = 0, {}
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if not ok: i = max(0, min(i, n - 1)); continue
        s = min(1.0, 900 / max(fr.shape[:2])); fr = cv2.resize(fr, None, fx=s, fy=s)
        cv2.putText(fr, f"{clip} frame {i}/{n-1} fps {fps:.2f} marks {marks}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("annotate", fr); k = cv2.waitKey(0) & 0xFF
        if k == ord("d"): i = min(n - 1, i + 1)
        elif k == ord("a"): i = max(0, i - 1)
        elif k == ord("D"): i = min(n - 1, i + 10)
        elif k == ord("A"): i = max(0, i - 10)
        elif k in KEYS: marks[KEYS[k]] = i
        elif k == ord("u") and marks: marks.popitem()
        elif k == 27: return
        elif k == ord("s"): break
    path = V2_ROOT / "annotations" / "timing_annotations.csv"
    new = pd.DataFrame([dict(clip=clip, event=e, frame=f, fps=fps, annotator=annotator) for e, f in marks.items()])
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=new.columns)
    old = old[~((old["clip"] == clip) & (old["annotator"] == annotator) & (old["event"].isin(new["event"])))]
    safe_to_csv(pd.concat([old, new], ignore_index=True), path); print("saved", path)


if __name__ == "__main__":
    main(*sys.argv[1:4])
