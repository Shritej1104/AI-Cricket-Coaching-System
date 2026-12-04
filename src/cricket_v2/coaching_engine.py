"""Rule-based coaching engine: shot x ball length x ball line x timing.

Every sentence is generated from a feature that was actually measured/estimated, and each statement records its
evidence and its basis:
  'measured'  - a value read from the pipeline (e.g. interval in ms)
  'rule'      - a cricket-convention rule about shot/length/line suitability (heuristic, not a measured fact about the player)
Ball statements appear only when ball length/line exist. Timing is judged only against a reference distribution YOU supply
(from your own clips, n >= 5); otherwise timing is described, not judged. No head/knee/weight-transfer claims are made:
those are not measured by this pipeline (NOT IMPLEMENTED).
This engine is a clean re-implementation: the original coaching_engine.py was not available when it was written - reconcile
its nine shot x length messages against RULES below before the thesis.
"""
from __future__ import annotations

SHOT_LABEL = {"cover": "Cover drive", "pull": "Pull shot", "square_cut": "Square cut"}
LEN_LABEL = {"full": "full", "good_length": "good-length", "short": "short"}
LINE_LABEL = {"off": "off-stump line", "middle": "middle-stump line", "leg": "leg-stump line"}

# (shot, length) -> (verdict, text)
RULES = {
    ("cover", "full"): ("suitable", "A full ball is the length a cover drive is built for: aim to get the front foot to the pitch of the ball and let the bat come through the line."),
    ("cover", "good_length"): ("tentative", "A good-length ball gives little room to drive. Commit the front foot to the pitch of the ball and keep the hands soft, or be ready to defend."),
    ("cover", "short"): ("mismatch", "A short ball sits higher than a drive is designed for, which raises the risk of a mistimed or lofted hit. A back-foot punch or leaving the ball is usually safer."),
    ("pull", "full"): ("mismatch", "A pull needs a short, rising ball. Against a full ball the bat meets it too early; a drive is normally the better option."),
    ("pull", "good_length"): ("tentative", "A good-length ball does not rise much for a pull, so the shot carries extra risk. Make sure the decision to pull is made early."),
    ("pull", "short"): ("suitable", "A short ball is the right length for a pull: get in position early so the ball can be hit in front of the body and kept down."),
    ("square_cut", "full"): ("mismatch", "A cut needs width and a short length. A full ball is better driven than cut."),
    ("square_cut", "good_length"): ("tentative", "A good-length ball only suits a cut if it is wide enough; otherwise there is a risk of the bat being squeezed against the body."),
    ("square_cut", "short"): ("suitable", "A short ball is the right length for a square cut, provided there is width: use the room to hit the ball square of the wicket."),
}
LINE_RULES = {
    ("cover", "off"): ("suitable", "The off-stump line suits a cover drive."),
    ("cover", "middle"): ("tentative", "On a middle-stump line a cover drive means hitting across the line of the ball."),
    ("cover", "leg"): ("mismatch", "A ball on the leg-stump line is hard to cover drive without playing across the line."),
    ("pull", "leg"): ("suitable", "A ball on the leg-stump line goes with the pull."),
    ("pull", "middle"): ("suitable", "A middle-stump line allows a pull without reaching for the ball."),
    ("pull", "off"): ("tentative", "Pulling a ball on the off-stump line needs a cross-bat; watch for the top edge."),
    ("square_cut", "off"): ("suitable", "The off-stump line (width outside off) is the line for a square cut."),
    ("square_cut", "middle"): ("mismatch", "A middle-stump line gives no width to cut."),
    ("square_cut", "leg"): ("mismatch", "A leg-stump line cannot be cut."),
}


def _ms(x): return f"{abs(x):.0f} ms"


def generate_feedback(inp: dict, timing_reference: dict | None = None, shot_conf_threshold: float = 0.5) -> dict:
    """inp = {shot: {shot, probabilities?}, ball: {length, line, bounce_frame, status, source?}, timing: {events (s), relationship (ms)},
              mode: 'live'|'fallback'}"""
    st = []; notes = []
    shot_d = inp.get("shot") or {}; shot = shot_d.get("shot"); ball = inp.get("ball") or {}; tim = inp.get("timing") or {}
    mode = inp.get("mode", "live")
    if mode != "live": notes.append(f"MODE={mode}: some inputs were supplied manually, not measured")
    conf = None
    probs = shot_d.get("probabilities")
    if probs: conf = max(probs)
    if shot is None:
        return dict(feedback="No shot could be recognised, so no shot-specific coaching is given.", statements=[], notes=notes + ["shot missing"], mode=mode)
    length, line = ball.get("length"), ball.get("line")
    head = f"{SHOT_LABEL.get(shot, shot)} detected"
    if conf is not None: head += f" (model confidence {100*conf:.0f}%)"
    if length or line:
        bits = []
        if length: bits.append(f"a {LEN_LABEL[length]} ball")
        if line: bits.append(f"on the {LINE_LABEL[line]}")
        head += " against " + " ".join(bits)
        if ball.get("source") == "manual": head += " (ball values entered manually)"
        head += "."
    else:
        head += ". Ball length and line were not available, so no ball-based advice is given."
    texts = [head]
    if conf is not None and conf < shot_conf_threshold:
        texts.append("The shot recognition is low-confidence, so treat the advice below as tentative.")
        notes.append("low shot confidence")
    if length and (shot, length) in RULES:
        v, t = RULES[(shot, length)]; texts.append(t); st.append(dict(text=t, basis="rule", verdict=v, evidence=dict(shot=shot, length=length)))
    if line and (shot, line) in LINE_RULES:
        v, t = LINE_RULES[(shot, line)]; texts.append(t); st.append(dict(text=t, basis="rule", verdict=v, evidence=dict(shot=shot, line=line)))
    if ball.get("length_boundary_sensitive") or ball.get("line_boundary_sensitive"):
        texts.append("The ball position was close to a class boundary, so the length/line call is uncertain.")
        notes.append("boundary sensitive")
    rel = tim.get("relationship") or {}
    ref = timing_reference or {}
    def judge(key, label):
        v = rel.get(key)
        if v is None: return
        base = f"{label}: {_ms(v)} {'after' if v >= 0 else 'before'} the ball pitched."
        r = ref.get(key)
        if r and r.get("n", 0) >= 5 and r.get("mad_scaled"):
            z = (v - r["median"]) / r["mad_scaled"]
            base += (" This is within your own recorded range." if abs(z) <= 2 else f" This is {'later' if z > 0 else 'earlier'} than your own recorded range (n={r['n']}).")
        else:
            base += " (No reference distribution yet, so this is not judged.)"
        texts.append(base); st.append(dict(text=base, basis="measured", evidence={key: v}))
    judge("bounce_to_stride_init_ms", "Front-foot movement began")
    judge("bounce_to_stride_complete_ms", "Front-foot movement finished")
    judge("bounce_to_peak_hand_speed_ms", "The hands reached peak speed")
    ev = tim.get("events_ms") or {}
    if ev.get("stride_init") is not None and ev.get("stride_complete") is not None:
        d = ev["stride_complete"] - ev["stride_init"]
        t = f"The front-foot movement lasted {_ms(d)}."; texts.append(t); st.append(dict(text=t, basis="measured", evidence=dict(stride_duration_ms=d)))
    if not rel: notes.append("timing relationship unavailable (needs bounce + validated/explicit camera offset + timing events)")
    for w in tim.get("warnings", []): notes.append(w)
    return dict(feedback=" ".join(texts), statements=st, notes=notes, mode=mode)
