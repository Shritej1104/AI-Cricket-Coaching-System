"""Natural, varied wording for the spoken coaching script (24 Nov 2026).

Principle: the ASSESSMENT is decided first and deterministically (coach.assess: shot certainty, balance status from
balance.compare, timing proxy found or not). This module only chooses HOW to say it.
  * Every phrase bank is keyed by one assessed fact. A variant can only be drawn from the bank of the fact that was
    actually assessed, so the wording can change but the advice cannot: an off-balance finish always gets a balance
    correction for that shot; a finish within the usual range never gets one; an unsure shot call never gets shot-specific
    advice; "cannot assess" never sounds like a verdict.
  * All variants in one bank say the same thing (paraphrases of the texts in coach.py). No digits are spoken.
  * Script structure: 1 opening / observation -> 2 the issue or the positive observation -> 3 the correction, or a general
    point that is clearly marked as not measured -> 4 a short cue and, sometimes, a brief closing line.
  * Variation is controlled: a Phraser remembers which variant it used for each bank in this session and picks one it has
    not used recently, so the same issue is not described with the same sentence twice in a row (until a bank runs out).
    A seed makes the choice reproducible for tests.
"""
from __future__ import annotations
import random, re
from collections import defaultdict, deque

# ---------------------------------------------------------------- 0. shot call (already decided in coach.assess)
SHOT = {
    "confident": ["That looked like a {name}.", "I read that one as a {name}.", "Right, that was a {name}.", "That came through as a {name}."],
    "untested": ["That looks most like a {name}, but I haven't been tested on that shot from your camera, so treat it as a guess.",
                 "My best guess is a {name}. That shot has never been checked on your camera, so take the call with caution."],
    "uncertain_alt": ["I'm not sure which shot that was. It sits somewhere between a {name} and a {alt}, so I'll keep the advice general.",
                      "That one is hard to call. It could be a {name} or a {alt}, so I won't give advice for one particular shot.",
                      "I can't pick the shot with confidence. Maybe a {name}, maybe a {alt}, so the advice stays general."],
    "uncertain": ["I'm not sure which shot that was. My best guess is a {name}, but it isn't a confident call, so I'll keep the advice general.",
                  "I can't call that shot with confidence. It might be a {name}, so the advice stays general."],
    "none": ["I couldn't recognise the shot. Not enough of your body was visible for long enough.",
             "I couldn't see enough of you in that clip to recognise the shot."],
}

# ---------------------------------------------------------------- 1. opening (by balance status)
OPEN = {
    "off_balance": ["Let's look at your finish.", "One thing stood out in that clip.", "Here's what I noticed after the shot.",
                    "Have a look at what happened after you hit it."],
    "higher_than_usual": ["A quick word on your finish.", "Let's talk about the finish for a moment.", "Now, your balance after the shot."],
    "within_usual": ["Your balance after the shot was within your usual range.", "Your finish was as steady as your other recorded shots.",
                     "Your balance at the finish looked like your normal shots.", "No concerns about your balance after the shot; it was in your usual range."],
    "cannot_assess": ["I can't judge your balance reliably from this clip.", "This clip doesn't give me enough to judge your balance.",
                      "I couldn't measure your balance properly this time."],
}

# ---------------------------------------------------------------- 2. issue / positive observation
ISSUE = {
    "off_balance": ["Your body kept moving sideways after the shot, more than in any of your other recorded shots. So the finish was off balance.",
                    "After the shot your hips carried on sideways, further than in all of your other recorded shots. That's an off-balance finish.",
                    "You were still drifting sideways after the shot, more than in any shot I have on record for you. So you weren't set at the finish.",
                    "Your weight kept travelling sideways after you hit it, more than in every one of your other recorded shots. The finish wasn't balanced."],
    "higher_than_usual": ["Your hips moved sideways a little more than usual, but still within the range of your other shots, so I'm not calling it a mistake.",
                          "There was slightly more sideways movement than usual at the finish. It's still inside your normal range, so it isn't a fault.",
                          "You drifted a touch more than usual after the shot, but not beyond what your other shots show, so I won't call it a mistake."],
    "within_usual": ["That doesn't make the shot perfect, though. From this camera I can't check your footwork, your head or your bat path.",
                     "Bear in mind I can't judge your footwork, your head or your bat path from this angle.",
                     "That's only part of the picture. Your feet towards the ball, your head and the bat are outside what this camera can measure."],
    "cannot_assess": ["That's because {reasons}. So I won't point to a mistake.",
                      "The reason is that {reasons}, so there isn't enough evidence to point to a mistake.",
                      "Here's why: {reasons}. Without that, I won't call a mistake."],
}
# a higher-than-usual finish gets the same honesty line as a usual one (no mistake measured, but that is not a clean bill)
LIMIT_SHORT = ["Remember, I can't see your footwork, head or bat path from here.",
               "And I can't check your footwork, head or bat path from this angle.",
               "Keep in mind your feet, head and bat path are outside what I can measure here."]

# ---------------------------------------------------------------- why it matters (off-balance only, per shot)
WHY = {
    "cover": ["If your weight carries on sideways, you aren't stable at contact, so it's harder to keep the drive along the ground.",
              "Carrying sideways means you aren't stable when you hit it, and that makes the drive harder to control."],
    "pull": ["If you're still moving at contact, the bat is harder to control and the ball goes up. That's where top edges come from.",
             "Moving through the pull makes the bat harder to control, and that's when the ball goes in the air."],
    "square_cut": ["Moving across as you cut changes your contact point, so you edge or slice it instead of hitting it square.",
                   "If you're moving as you cut, the contact point shifts from ball to ball, and that brings edges."],
    "straight": ["Falling sideways pulls the bat off its straight line, so the ball goes squarer or in the air.",
                 "When you fall away, the bat comes off the straight path and the ball doesn't go where you meant."],
    "defense": ["Falling sideways as you block opens a gap between bat and pad.",
                "If you fall away as you defend, a gap opens between bat and pad and the ball runs off."],
    None: ["When you're still moving at contact, the bat is harder to control and the shot is harder to repeat.",
           "Still moving at contact makes the bat harder to control and the shot harder to repeat."],
}

# ---------------------------------------------------------------- 3a. correction (off-balance only, per shot)
FIX = {
    "cover": ["Get your front foot to the pitch of the ball and let your weight go forward, finishing with your head over your front knee.",
              "Try getting that front foot to the pitch of the ball, then let your weight flow forward and finish with your head over the front knee.",
              "Work on driving your weight forward through the ball, front foot to the pitch, head over the front knee at the finish."],
    "pull": ["Get back and across early so you're set before the ball arrives, then turn your hips and shoulders while staying over your back foot.",
             "Try to be back and across early, set before the ball gets to you, then rotate through the shot over your back foot.",
             "Focus on getting into position early, back and across, and turn through the shot without leaving your back foot."],
    "square_cut": ["Move back and across first, stay tall and still, and let your arms do the cutting.",
                   "Get your movement done first, back and across, then stay tall and still and let the arms play the cut.",
                   "Try to finish your feet before the cut: back and across, tall and still, and let your hands do the work."],
    "straight": ["Step towards the line of the ball and keep your weight going straight down the pitch, head over the ball.",
                 "Try stepping to the line of the ball and keeping your weight moving straight towards the bowler, with your head over it.",
                 "Work on staying in line: step to the ball, keep your weight going straight, head over the ball."],
    "defense": ["Move towards the line of the ball and freeze with your head over it, bat close to the pad.",
                "Get to the line of the ball and hold still, head over it, bat tight to the pad.",
                "Try moving to the line and freezing there, head over the ball and the bat next to the pad."],
    None: ["Finish every shot balanced: get into position early and keep your weight over your base as you hit.",
           "Try to get set early and keep your weight over your feet through the shot, so you finish balanced.",
           "Work on finishing balanced: be in position early and stay over your base as you play."],
}

# ---------------------------------------------------------------- 3b. general point (no measured fault; clearly not measured)
GEN_LEAD = ["Something general to keep in mind, not measured here: {focus}", "A general point, not something I measured: {focus}",
            "As a general reminder, not from this clip's measurements: {focus}"]
FOCUS = {
    "cover": ["lead with your head and front shoulder, get your front foot close to the line, and play with the full face of the bat.",
              "head and front shoulder lead, front foot close to the line of the ball, full face of the bat.",
              "let your head and front shoulder take you to the ball, and show the full face of the bat."],
    "pull": ["pick the short ball early, get back and across, and hit it in front of you, rolling your wrists to keep it down.",
             "pick up the length early, move back and across, and roll the wrists so the pull stays down.",
             "see the short ball early, get back and across, and hit it in front of your body."],
    "square_cut": ["only cut when there's width; move back and across, stay tall, and hit down on the ball.",
                   "wait for the width, then go back and across, stay tall and hit down.",
                   "cut only when the ball gives you room, and hit down on it from a tall position."],
    "straight": ["play along the line of the ball with the full face of the bat and your head over it.",
                 "stay in line with the ball, full face of the bat, head over the ball.",
                 "keep the bat coming straight down the line, with your head over the ball."],
    "defense": ["soft hands, bat close to the pad, and your head over the ball so it drops at your feet.",
                "keep the hands soft and the bat by the pad, with your head over the ball.",
                "head over the ball, bat next to the pad, and soft hands so it drops dead."],
    None: ["stay balanced, watch the ball closely, and only start moving once you've judged the length.",
           "watch the ball, judge the length, then move, and stay balanced as you do.",
           "keep watching the ball and let your movement start once you've picked the length."],
}

# ---------------------------------------------------------------- 4. cue and closing
CUE_LEAD = ["Next ball, think: {cue}", "Your cue for the next one: {cue}", "One thought for the next ball: {cue}", "Keep it simple next time: {cue}"]
CUE = {   # fault cues (balance) and general cues; same meaning within a bank
    ("off_balance", "cover"): ["drive, then hold the finish.", "hit it, then hold your shape.", "drive through and hold."],
    ("off_balance", "pull"): ["set early, turn, and hold.", "get set, turn, hold it.", "early, turn, hold."],
    ("off_balance", "square_cut"): ["get still, then cut.", "feet first, then cut.", "still, then cut."],
    ("off_balance", "straight"): ["stay straight and hold the finish.", "straight line, hold the finish.", "stay in line and hold."],
    ("off_balance", "defense"): ["get to the line and freeze.", "line, then freeze.", "get there and freeze."],
    ("off_balance", None): ["hit it, then hold your finish.", "play, then hold.", "finish and hold."],
    ("general", "cover"): ["head over the ball.", "head leads, front shoulder follows.", "head over it, full face."],
    ("general", "pull"): ["back, across, roll the wrists.", "early, back and across.", "back and across, keep it down."],
    ("general", "square_cut"): ["width first, then hit down.", "wait for width, hit down.", "width, then down on it."],
    ("general", "straight"): ["full face, head still.", "straight bat, still head.", "head still, full face."],
    ("general", "defense"): ["soft hands, head over it.", "soft hands, bat by the pad.", "head over it, soft hands."],
    ("general", None): ["watch it, then move.", "see it, then go.", "judge it, then move."],
}
CLOSE = {"fault": ["Let's go again.", "Have another go with that in mind.", "Work on that and let's see the next one.", ""],
         "nofault": ["Keep going.", "Next one.", "Let's see another.", ""]}

# ---------------------------------------------------------------- timing proxy sentence (never early/late)
TIMING = {
    "found": ["I found the moment your hands moved fastest. I can't see bat on ball, so I can't say whether you were early or late.",
              "I picked up the fastest part of your swing. Early or late, I can't judge, because I can't see the contact.",
              "I could see when your hands reached top speed, the heart of the swing. Whether that was early or late needs the ball, which I can't track."],
    "found_reduced": ["I found roughly when your hands moved fastest, although it's less clear than usual in this clip. I can't say whether you were early or late.",
                      "The fastest part of your swing is a bit harder to pin down in this clip. Either way, I can't judge early or late without seeing the contact."],
    "not_found": ["I couldn't find the fastest part of your swing, so I can't time this one.",
                  "I couldn't pick out when your hands were fastest in this clip, so there's no timing read."],
}

# words that must never be spoken at all: quantities this camera cannot measure reliably, or that would read as a number,
# a probability or a timing judgement (same list as test T10 of test_final_demo.py)
BANNED = ("knee angle", "knee bend", "stride length", "stride duration", "shoulder tilt", "stance width", "head position", "probability", "%",
          "good timing", "bad timing", "well timed", "mistimed", "torso length")

# words that must never appear for a given balance status (checked by the tests and at run time)
FORBIDDEN = {
    "off_balance": ["within your usual range", "not a mistake", "isn't a fault", "won't call", "not calling", "general point"],
    "higher_than_usual": ["off balance", "off-balance", "wasn't balanced", "weren't set"],
    "within_usual": ["off balance", "off-balance", "more than usual", "wasn't balanced", "weren't set", "a mistake"],
    "cannot_assess": ["within your usual range", "off balance", "off-balance", "steady", "more than usual"],
}


class Phraser:
    """Chooses one variant per bank, avoiding variants used recently in this session (per bank)."""

    def __init__(self, seed=None, memory=None):
        self.rng = random.Random(seed); self.memory = memory; self.used = defaultdict(deque)

    def pick(self, bank_id, options):
        opts = list(options)
        if len(opts) == 1: return opts[0]
        hist = self.used[bank_id]
        keep = (self.memory if self.memory is not None else len(opts) - 1)
        fresh = [i for i in range(len(opts)) if i not in hist] or list(range(len(opts)))
        i = self.rng.choice(fresh); hist.append(i)
        while len(hist) > keep: hist.popleft()
        return opts[i]

    def reset(self):
        self.used.clear()


SESSION = Phraser()          # one per app process = one practice session; Clear/restart starts a fresh one


def _sentence_case(s):
    s = s.strip()
    return s[:1].upper() + s[1:] if s else s


_DIGITS = "zero one two three four five six seven eight nine".split()


def _spell_digits(s):
    """Reasons come from balance.py as plain words, but may name 'Camera 1'; single digits are spoken as words."""
    return re.sub(r"(?<!\d)(\d)(?!\d)", lambda m: _DIGITS[int(m.group(1))], s)


def compose(facts: dict, phraser: Phraser | None = None) -> dict:
    """facts: shot_state, name, alt, key (shot key for shot-specific advice, or None), balance (status), reasons (list of
    plain-language phrases), timing ('found' | 'found_reduced' | 'not_found').
    Returns dict(script=str, parts=[(slot, text)], bank_ids=[...])."""
    ph = phraser or SESSION
    key = facts.get("key"); bstat = facts.get("balance") or "cannot_assess"
    if bstat not in OPEN: bstat = "cannot_assess"
    parts = []

    def add(slot, bank_id, options, **fmt):
        t = ph.pick(bank_id, options)
        if t: parts.append((slot, t.format(**fmt) if fmt else t))

    add("shot", "shot:" + facts["shot_state"], SHOT[facts["shot_state"]], name=facts.get("name", "shot"), alt=facts.get("alt", ""))
    add("timing", "timing:" + facts["timing"], TIMING[facts["timing"]])
    add("opening", "open:" + bstat, OPEN[bstat])
    if bstat == "cannot_assess":
        reasons = _spell_digits("; and ".join(facts.get("reasons") or ["the measurement is not available"]))
        add("issue", "issue:" + bstat, ISSUE[bstat], reasons=reasons)
    else:
        add("issue", "issue:" + bstat, ISSUE[bstat])
    if bstat == "off_balance":
        add("why", f"why:{key}", WHY[key])
        add("correction", f"fix:{key}", FIX[key])
        cue = ph.pick(f"cue:off_balance:{key}", CUE[("off_balance", key)])
        close = ph.pick("close:fault", CLOSE["fault"])
    else:
        if bstat == "higher_than_usual":
            add("issue", "limit_short", LIMIT_SHORT)
        focus = ph.pick(f"focus:{key}", FOCUS[key]); lead = ph.pick("gen_lead", GEN_LEAD)
        parts.append(("general", lead.format(focus=focus)))
        cue = ph.pick(f"cue:general:{key}", CUE[("general", key)])
        close = ph.pick("close:nofault", CLOSE["nofault"])
    lead = ph.pick("cue_lead", CUE_LEAD); parts.append(("cue", lead.format(cue=_sentence_case(cue))))
    if close: parts.append(("closing", close))
    script = " ".join(p[1] for p in parts)
    script = re.sub(r"\s+", " ", script).strip()
    check(script, bstat)
    return dict(script=script, parts=parts)


def check(script: str, bstat: str):
    """Run-time guard: no digits and no wording that belongs to a different assessment."""
    if re.search(r"\d", script):
        raise ValueError("spoken script contains a digit: " + script)
    low = script.lower()
    for w in BANNED:
        if w in low:
            raise ValueError(f"spoken script contains banned wording '{w}': {script}")
    for w in FORBIDDEN.get(bstat, []):
        if w in low:
            raise ValueError(f"spoken script for '{bstat}' contains contradictory wording '{w}': {script}")
