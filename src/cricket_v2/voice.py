"""Voice coaching without installing anything.
  * Windows: the built-in speech engine (System.Speech via PowerShell) speaks the summary when the analysis finishes.
  * Report:  a 'Play coaching' button uses the browser's built-in speech (Web Speech API, works offline in Edge/Chrome).
The spoken text is a SHORT summary built from the same result as the written report: the shot (with its confidence status),
peak hand speed, and the technique measurements that differ from your own reference clips. It never says more than the
written report; caveats are kept in a shortened form.
"""
from __future__ import annotations
import subprocess, sys

SHOT_SPOKEN = {"cover": "cover drive", "pull": "pull shot", "square_cut": "square cut"}


def script(R: dict, max_points: int = 2) -> str:
    s = []; shot = R.get("shot"); rel = R.get("shot_reliability") or {}
    if shot:
        name = SHOT_SPOKEN.get(shot["shot"], shot["shot"])
        if not rel.get("ok"):
            s.append(f"The shot model suggests a {name}, but it is not reliable on this camera, so I will not coach on the shot type.")
        elif shot.get("uncertain"):
            s.append(f"My best guess is a {name}, but I am not confident, so no shot-specific advice.")
        else:
            exp = "experimental model" if str(shot.get("model", "")).startswith("candidate:") else "model"
            s.append(f"Shot: {name}, according to the {exp}.")
    else:
        s.append("I could not recognise the shot in this clip.")
    tim = (R.get("timing") or {}).get("events_ms") or {}
    if tim.get("peak_hand_speed") is not None:
        s.append(f"Your hands reached peak speed {tim['peak_hand_speed'] / 1000:.1f} seconds into the clip.")
    t = R.get("technique") or {}; cm = (t.get("comparison") or {}).get("metrics", {}); n = 0
    for k, c in cm.items():
        if c.get("status") in ("above_your_range", "below_your_range") and n < max_points:
            m = t["values"][k]; word = "higher" if c["status"] == "above_your_range" else "lower"
            s.append(f"{m['label'].split('(')[0].strip()} was {word} than in your reference clips."); n += 1
    if (t.get("comparison") or {}).get("n_reference_clips", 0) == 0 and t.get("values"):
        s.append("Your technique was measured, but there are no reference clips from this camera yet, so it is not judged.")
    elif t.get("values") and n == 0 and any(c.get("status") == "context_only" for c in cm.values()):
        s.append("Your technique was measured; there are too few reference clips to judge it yet.")
    elif t.get("values") and n == 0:
        s.append("Your measured technique was within your usual range.")
    s.append("All details and their accuracy are in the report.")
    return " ".join(s)


def _ps_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def windows_command(text: str, rate: int = 0) -> list:
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.Rate = {int(rate)}; $s.Speak({_ps_quote(text)})")
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps]


def speak(text: str, block: bool = True) -> dict:
    """Speak on Windows with the built-in engine. Returns a status dict; never raises (voice is optional)."""
    if sys.platform != "win32":
        return dict(ok=False, reason="voice output uses the Windows speech engine; not available on this system")
    try:
        cmd = windows_command(text)
        if block:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return dict(ok=r.returncode == 0, reason=(r.stderr or "").strip()[:300])
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return dict(ok=True, reason="started")
    except Exception as e:
        return dict(ok=False, reason=f"{type(e).__name__}: {e}")


def html_button(text: str) -> str:
    """Self-contained button for the report (browser speech; no network)."""
    import html as _h, json as _j
    return ('<p><button type="button" onclick="(function(){if(!window.speechSynthesis){alert(\'This browser has no speech output.\');return;}'
            'speechSynthesis.cancel();var u=new SpeechSynthesisUtterance(' + _h.escape(_j.dumps(text)) + ');u.rate=1;speechSynthesis.speak(u);})()">'
            '&#9654; Play coaching (voice)</button> <button type="button" onclick="window.speechSynthesis&&speechSynthesis.cancel()">Stop</button></p>'
            f'<p class=muted>Spoken summary: {_h.escape(text)}</p>')
