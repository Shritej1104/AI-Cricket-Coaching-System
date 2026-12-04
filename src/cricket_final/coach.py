"""Coach-style feedback for the final demonstration (Camera 1, front-on phone view).

What this engine can honestly say (and nothing more):
  * SHOT TYPE - model prediction with the pre-registered uncertainty rule. A correct shot label says nothing about technique.
  * BALANCE AFTER THE SHOT - sideways hip movement in the 0.5 s after the hand-speed peak (follow_through_sway), camera-
    stabilised and in torso lengths. A front-on camera sees sideways movement directly. It is called a fault only when it is
    clearly larger than in your own recorded shots: value minus its timing sensitivity above EVERY clip of your leave-one-out
    reference baseline (balance.py, 16 Nov 2026). That is a comparison with YOU, not with an expert norm.
Everything else that a coach would look at is outside what this camera and pipeline can measure reliably - listed in
NOT_DETECTABLE and shown in the report, so the feedback never implies more than was measured.
"""
from __future__ import annotations

SHOT_NAME = {"cover": "cover drive", "pull": "pull shot", "square_cut": "square cut", "straight": "straight drive", "defense": "defensive shot"}

# Kept for reference only (the 13 Nov rule). Since 16 Nov the decision uses balance.py with the leave-one-out baseline in
# results/diagnostics/balance_baseline_20261116/balance_baseline.json.
OWN_BASELINE = dict(follow_through_sway=dict(n=11, median=0.209, p75=0.28, max=0.489, unit="torso lengths",
                                             values=[0.489, 0.204, 0.288, 0.098, 0.211, 0.186, 0.209, 0.095, 0.273, 0.061, 0.316],
                                             source="results/diagnostics/coach_baseline_20261113/coach_baseline.json"))

DETECTABLE = [
    "Which of the five shots the movement most resembles (model prediction; it can be wrong, and the uncertainty flag says when it is unsure).",
    "Whether your body keeps moving sideways after the shot, compared with your own recorded shots (balance at the finish).",
    "Roughly when your hands reach top speed in the clip (an estimate, about 0.17 s typical error).",
]
NOT_DETECTABLE = [
    "Whether you met the ball early or late: that needs the ball to be tracked and the moment of bat-ball contact to be detected; neither is validated in this project.",
    "Head position and head movement: not reliable from one front-on camera, so it is not measured.",
    "Footwork towards the ball, stride length and stance width: these happen along the pitch, towards the camera, which a front-on camera cannot see.",
    "Knee bend and shoulder alignment: 2-D angles from this view are distorted by the camera angle.",
    "Bat path, bat face and where the ball went: the bat and ball are not tracked from Camera 1.",
]

FOCUS = {   # coaching conventions (general rules, not measurements)
    "cover": ("Lead with your head and front shoulder, get your front foot close to the line of the ball, and play with the full face of the bat.", "Head over the ball."),
    "pull": ("Pick the short ball early, get back and across, and hit it in front of your body, rolling your wrists to keep it down.", "Back, across, roll the wrists."),
    "square_cut": ("Only cut when there is width; move back and across, stay tall, and hit down on the ball.", "Width first, then hit down."),
    "straight": ("Play along the line of the ball with the full face of the bat and your head over the ball.", "Full face, head still."),
    "defense": ("Soft hands, bat close to the pad, and your head over the ball so it drops at your feet.", "Soft hands, head over it."),
    None: ("Stay balanced, watch the ball closely, and let your movement start only after you have judged the length.", "Watch it, then move."),
}

SWAY = {   # A identify, B impact, C correction, D cue - for the one fault this pipeline can genuinely detect
    "A": "Your finish is off balance - your body is still carrying sideways after the shot instead of being set and still.",
    "cover": ("When your weight carries on sideways you are not stable at contact, so it is harder to keep the drive along the ground and to control where it goes.",
              "Get your front foot to the pitch of the ball, let your weight go forward through the shot, and finish with your head over your front knee.",
              "Drive, then hold the finish."),
    "pull": ("If your body is still moving at contact, controlling the bat gets harder and the ball goes up - that is when top edges and catches happen.",
             "Get back and across early so you are set before the ball arrives, then turn your hips and shoulders through the shot while staying over your back foot.",
             "Set early, turn, and hold."),
    "square_cut": ("Moving across as you cut makes your contact point change from ball to ball, so you edge or slice it instead of hitting it square.",
                   "Move back and across first, stay tall and still, and let your arms do the cutting.",
                   "Get still, then cut."),
    "straight": ("Falling sideways pulls the bat off its straight path, so the ball goes squarer or in the air when you did not mean it to.",
                 "Step towards the line of the ball and keep your weight moving straight towards the bowler, with your head over the ball.",
                 "Stay straight and hold the finish."),
    "defense": ("Falling sideways as you block opens a gap between bat and pad and lets the ball run away from you.",
                "Move towards the line of the ball and freeze with your head over it, bat close to the pad.",
                "Get to the line and freeze."),
    None: ("When your body is still moving at contact, it is harder to control the bat and to repeat the shot the same way each time.",
           "Finish every shot balanced: get into position early and keep your weight over your base as you hit.",
           "Hit it, then hold your finish."),
}


def _second_choice(shot):
    """Second-highest class of an uncertain prediction, for a more useful 'between X and Y' sentence."""
    try:
        import numpy as np
        p = np.asarray(shot["probabilities"], float); cls = shot["classes"]; order = np.argsort(-p)
        return cls[int(order[1])] if len(order) > 1 else None
    except Exception:
        return None


def assess(R: dict, footage_is_camera1: bool = True, phraser=None) -> dict:
    """Returns dict(status, shot_line, mistake, sections[list of (label, text)], section_basis[list], spoken, evidence[list],
    reasons[list], balance). The balance decision itself is made by balance.compare() in the pipeline (R['balance']):
    leave-one-out baseline, minimum reference size, timing uncertainty - see balance.py."""
    shot = R.get("shot") or {}; k = shot.get("shot"); unc = bool(shot.get("uncertain", True)); ev = R.get("shot_evidence") or {}
    name = SHOT_NAME.get(k, "shot")
    tested = bool(ev.get("tested_on_own_camera"))
    shot_known = bool(shot) and not unc and (tested or not footage_is_camera1)
    if not shot:
        shot_line = "I could not recognise the shot in this clip - there was not enough of your body visible for long enough."
    elif unc:
        alt = SHOT_NAME.get(_second_choice(shot))
        shot_line = (f"I am not sure which shot this is - it looks somewhere between a {name} and a {alt}, so I will not give advice "
                     "specific to one shot." if alt and alt != name else
                     f"I am not sure which shot this is. My best guess is a {name}, but it is not a confident call.")
    elif footage_is_camera1 and not tested:
        shot_line = (f"This looks most like a {name}, but that shot has never been tested on your camera, "
                     "so treat it as a guess.")
    else:
        shot_line = f"This looks like a {name}."
    key = k if shot_known else None
    B = R.get("balance") or dict(status="cannot_assess", reasons=["the balance measurement is not available"])
    bstat = B.get("status"); reasons = list(B.get("reasons") or [])
    mistake = dict(kind="off_balance_finish", value=B.get("value"), sensitivity=B.get("sensitivity"), balance=B) if bstat == "off_balance" else None
    tf = timing_feedback(R)
    tline = tf["coach_sentence"]
    GEN = "General coaching point (not measured)"
    f, cue = FOCUS.get(key) or FOCUS[None]
    if mistake:
        b, c, d = SWAY.get(key) or SWAY[None]
        sections = [("Observation", "After the shot your hips kept moving sideways - more than in any of your other recorded shots, even "
                                    "allowing for the uncertainty in when the shot happened. " + tline),
                    ("Mistake", SWAY["A"]), ("Why it matters", b), ("Correction", c), ("Coaching cue", d)]
        basis = ["MEASURED + ESTIMATE", "MEASURED (compared with your own shots)", "COACHING CONVENTION", "COACHING CONVENTION", "COACHING CONVENTION"]
        status = "fault_found"
    elif bstat == "cannot_assess":
        sections = [("Observation", "I can't assess your balance reliably from this video: " + "; ".join(reasons) + ". " + tline),
                    ("Mistake", "Not assessed - there is not enough reliable evidence in this video to point to a mistake."),
                    (GEN, f), ("Coaching cue", cue)]
        basis = ["LIMITATION + ESTIMATE", "LIMITATION", "COACHING CONVENTION", "COACHING CONVENTION"]
        status = "insufficient_evidence"
    else:
        obs = ("Your hips moved sideways a little more than usual after the shot, but still within the range of your other recorded shots, "
               "so I am not calling it a mistake. " if bstat == "higher_than_usual" else
               "Your balance after the shot was within your usual range. ")
        sections = [("Observation", obs + tline),
                    ("Mistake", "None that I can measure. This camera can't check your footwork towards the ball, your head, your bat path, "
                                "or whether you met the ball early or late, so this does not mean the shot was perfect."),
                    (GEN, f), ("Coaching cue", cue)]
        basis = ["MEASURED + ESTIMATE", "MEASURED + LIMITATION", "COACHING CONVENTION", "COACHING CONVENTION"]
        status = "no_measurable_fault"
    # spoken script (24 Nov 2026): the same assessment, worded naturally and varied within the session (coach_phrasing.py).
    # The written sections above stay as the fixed, evidence-tagged record; the wording drawn here comes only from the bank
    # of the assessed fact, so it can never contradict them.
    from . import coach_phrasing
    if not shot: shot_state = "none"
    elif unc: shot_state = "uncertain_alt" if (SHOT_NAME.get(_second_choice(shot)) and SHOT_NAME.get(_second_choice(shot)) != name) else "uncertain"
    elif footage_is_camera1 and not tested: shot_state = "untested"
    else: shot_state = "confident"
    facts = dict(shot_state=shot_state, name=name, alt=SHOT_NAME.get(_second_choice(shot)) if shot else None, key=key,
                 balance=status_to_balance(status, bstat), reasons=reasons,
                 timing=("not_found" if tf["status"] != "proxy_found" else
                         "found_reduced" if (tf.get("peak_quality") or {}).get("level") == "reduced" else "found"))
    phr = coach_phrasing.compose(facts, phraser)
    spoken = phr["script"]
    evidence = []
    if bstat in ("off_balance", "higher_than_usual", "within_usual") and B.get("lower") is not None:
        excl = (f" The clip itself ({', '.join(B['excluded'])}) was left out of its own reference." if B.get("excluded") else "")
        left = (f" Left out as clearly off balance themselves: {', '.join(B['left_out_as_off_balance'])}." if B.get("left_out_as_off_balance") else "")
        verdict = {"off_balance": "even the lower end is above every reference clip, so it is reported as an off-balance finish",
                   "higher_than_usual": "the lower end is above the reference upper quartile but not above every reference clip, so it is an observation, not a mistake",
                   "within_usual": "within the usual range"}.get(bstat, bstat)
        evidence.append(("MEASURED", f"Sideways hip movement after the shot: {B['value']:.2f} torso lengths, plausible range {B['lower']:.2f}-{B['upper']:.2f} "
                                     f"if the shot moment is off by its typical error. Reference: {B['n_ref']} of your stable Camera 1 clips "
                                     f"(median {B['median']:.2f}, upper quartile {B['p75']:.2f}, highest {B['max']:.2f}); the lower end is above "
                                     f"{B['n_below_lower']} of {B['n_ref']} of them - {verdict}.{excl}{left}"))
    elif B.get("detail"):
        evidence.append(("LIMITATION", "Balance not assessed: " + B["detail"] + "."))
    return dict(status=status, shot_line=shot_line, mistake=mistake, sections=sections, section_basis=basis, spoken=spoken,
                spoken_parts=phr["parts"], spoken_facts=facts, evidence=evidence,
                reasons=reasons, detectable=DETECTABLE, not_detectable=NOT_DETECTABLE, timing=tf, balance=B,
                balance_assessed=bool(bstat in ("off_balance", "higher_than_usual", "within_usual")))


def status_to_balance(status, bstat):
    """Balance status that the spoken wording is keyed by. It follows the coach's decision: a fault is only spoken when the
    coach found one, and any balance status other than the three assessed ones is spoken as 'cannot assess'."""
    if status == "fault_found": return "off_balance"
    if status == "insufficient_evidence": return "cannot_assess"
    return bstat if bstat in ("higher_than_usual", "within_usual") else "cannot_assess"


def timing_feedback(R: dict) -> dict:
    """Movement-timing estimate from Camera 1. Only the hand-speed peak passed validation (4 of 7 annotated clips within 100 ms,
    typical error 167 ms); it marks the fastest part of the swing, NOT bat-ball contact, so no early/late or good/bad judgement
    is made. Front-foot landing (92 ms typical error, found in only 4 of 7 clips) is shown as an estimate; movement start
    (307 ms typical error) is shown but marked unreliable."""
    t = R.get("timing") or {}; ev = t.get("events_ms") or {}; U = t.get("uncertainty") or {}
    def item(k, name, use):
        v = ev.get(k); u = U.get(k) or {}
        return dict(key=k, name=name, found=v is not None, time_s=(None if v is None else round(v / 1000, 2)),
                    typical_error_s=round(u.get("mae_ms", 0) / 1000, 2) if u else None,
                    validated=f"{u.get('within', '?')} of {U.get('n_clips', 7)} annotated clips within 0.1 s" if u else "not validated", use=use)
    items = [item("peak_hand_speed", "Peak hand speed (fastest part of the swing)", "ESTIMATE - used"),
             item("stride_complete", "Front foot lands", "ESTIMATE - shown only"),
             item("stride_init", "Movement start", "UNRELIABLE - shown only, not used")]
    pk = items[0]
    if pk["found"]:
        status = "proxy_found"
        indicator = f"Hands fastest at about {pk['time_s']:.2f} s (±{pk['typical_error_s']:.2f} s). Early / late: not assessed."
        sentence = ("I found the moment your hands moved fastest, which marks the main part of your swing; "
                    "I can't see when the bat met the ball, so I can't tell you whether you were early or late.")
    else:
        status = "not_found"
        indicator = "The fastest part of the swing could not be found in this clip. Early / late: not assessed."
        sentence = "I couldn't find the moment your hands moved fastest, so I can't time your movement in this clip."
    explanation = ("This is a movement-timing estimate (a timing proxy). It shows when your hands moved fastest, which is close to, "
                   "but not the same as, the moment the bat met the ball. Saying whether a shot was played early or late needs the ball "
                   "to be tracked and the bat-ball contact moment to be detected; neither has been validated for Camera 1, so no good or "
                   "bad timing judgement is given.")
    q = (R.get("timing") or {}).get("peak_quality") or {}
    if pk["found"] and q.get("level") == "reduced":
        indicator += " Less certain than usual for this clip: " + "; ".join(q.get("warnings", [])) + "."
        sentence = sentence.replace("which marks the main part of your swing;", "which marks the main part of your swing, although that "
                                    "moment is less certain than usual in this clip;")
    return dict(status=status, items=items, indicator=indicator, coach_sentence=sentence, explanation=explanation, early_late="not assessed",
                peak_quality=q)
