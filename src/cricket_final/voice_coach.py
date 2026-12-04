"""Spoken coaching for the demo: the Windows built-in speech engine (System.Speech via PowerShell, nothing installed),
at a slower rate, speaking exactly the written coach's feedback (no statistics). Non-blocking; a new request stops the
previous one, so Replay never overlaps."""
from __future__ import annotations
import subprocess, sys, threading
from cricket_v2.voice import windows_command

RATE = -2          # System.Speech rate: -10 (slowest) .. 10; 0 = default. -2 is a calm practice-session pace.
_lock = threading.Lock(); _proc = None


def stop():
    global _proc
    with _lock:
        if _proc is not None and _proc.poll() is None:
            _proc.terminate()
        _proc = None


def speak(text: str) -> str:
    """Start speaking; returns a short status for the page."""
    global _proc
    if not text:
        return "Nothing to speak yet - analyse a video first."
    if sys.platform != "win32":
        return "Voice uses the Windows speech engine; it is not available on this computer."
    stop()
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with _lock:
            _proc = subprocess.Popen(windows_command(text, rate=RATE), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        return "Speaking the coach's feedback..."
    except Exception as e:
        return f"Voice could not start: {type(e).__name__}: {e}"
