"""Desktop window for the AI Cricket Coaching System (single camera). Uses only tkinter (part of the Python installation).

The analysis itself runs as a separate process (python -m cricket_v2.coach_app ...), exactly as the command-line version,
so the window stays responsive and the camera preview/TensorFlow never share a thread with the user interface.
Start with run_app.bat (or: set PYTHONPATH=src && python -m cricket_v2.app_gui).
"""
from __future__ import annotations
import os, queue, subprocess, sys, threading, webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TITLE = "AI Cricket Coaching System"


def build_args(mode, video, camera, model, compare, voice, seconds=None):
    """Command-line arguments for coach_app (kept separate so it can be tested without a display)."""
    args = []
    if mode == "record":
        args += ["--record", "--camera", str(camera)]
        if seconds: args += ["--seconds", str(seconds)]
    else:
        if not video: raise ValueError("choose a video file first")
        args += ["--cam1", str(video)]
    if model == "experimental":
        args += ["--shot-model", "experimental"] + (["--compare"] if compare else [])
    if voice: args += ["--voice"]
    return args


def parse_line(line, state):
    """Pick the report path and the coaching lines out of coach_app's console output."""
    line = line.rstrip("\n")
    if line.startswith("Report: "): state["report"] = line[len("Report: "):].strip()
    elif line.startswith("CLIP "): state["coaching"] = []; state["in_coaching"] = True
    elif line.startswith("STAGES: "): state["in_coaching"] = False; state["stages"] = line[8:]
    elif state.get("in_coaching") and line.strip(): state.setdefault("coaching", []).append(line.strip())
    return state


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk, self.root = tk, ttk, root
        root.title(TITLE); root.geometry("900x680"); root.minsize(760, 560)
        st = ttk.Style(root)
        try: st.theme_use("clam")
        except Exception: pass
        st.configure("Title.TLabel", font=("Segoe UI", 16, "bold")); st.configure("Muted.TLabel", foreground="#5f6b73")
        st.configure("Go.TButton", font=("Segoe UI", 11, "bold"), padding=8)
        self.q = queue.Queue(); self.proc = None; self.state = {}
        main = ttk.Frame(root, padding=14); main.pack(fill="both", expand=True)
        ttk.Label(main, text=TITLE, style="Title.TLabel").pack(anchor="w")
        ttk.Label(main, text="Single camera (laptop camera or a Camera 1 video). Measured values and estimates are labelled in the report.",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 10))
        top = ttk.Frame(main); top.pack(fill="x")
        src = ttk.LabelFrame(top, text="1. Input", padding=10); src.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self.mode = tk.StringVar(value="record"); self.video = tk.StringVar(); self.camera = tk.StringVar(value="0"); self.seconds = tk.StringVar(value="")
        ttk.Radiobutton(src, text="Record from the laptop camera", variable=self.mode, value="record").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(src, text="camera").grid(row=1, column=0, sticky="w", padx=(20, 4))
        ttk.Spinbox(src, from_=0, to=5, width=4, textvariable=self.camera).grid(row=1, column=1, sticky="w")
        ttk.Label(src, text="max seconds (blank = stop with SPACE)").grid(row=2, column=0, columnspan=2, sticky="w", padx=(20, 4))
        ttk.Entry(src, width=6, textvariable=self.seconds).grid(row=2, column=2, sticky="w")
        ttk.Radiobutton(src, text="Analyse a video file", variable=self.mode, value="file").grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Entry(src, textvariable=self.video, width=38).grid(row=4, column=0, columnspan=2, sticky="we", padx=(20, 4))
        ttk.Button(src, text="Browse...", command=self.browse).grid(row=4, column=2, sticky="w")
        mdl = ttk.LabelFrame(top, text="2. Shot model", padding=10); mdl.pack(side="left", fill="both", expand=True)
        self.model = tk.StringVar(value="experimental"); self.compare = tk.BooleanVar(value=True); self.voice = tk.BooleanVar(value=True)
        ttk.Radiobutton(mdl, text="Experimental (own_domain_v2, not deployed)", variable=self.model, value="experimental").pack(anchor="w")
        ttk.Checkbutton(mdl, text="also run the production model for comparison", variable=self.compare).pack(anchor="w", padx=(20, 0))
        ttk.Radiobutton(mdl, text="Production (deployed CNN + LSTM)", variable=self.model, value="production").pack(anchor="w", pady=(6, 0))
        ttk.Separator(mdl).pack(fill="x", pady=8)
        ttk.Checkbutton(mdl, text="Speak the coaching summary", variable=self.voice).pack(anchor="w")
        bar = ttk.Frame(main); bar.pack(fill="x", pady=10)
        self.go = ttk.Button(bar, text="Analyse", style="Go.TButton", command=self.start); self.go.pack(side="left")
        self.open_btn = ttk.Button(bar, text="Open report", command=self.open_report, state="disabled"); self.open_btn.pack(side="left", padx=8)
        self.status = tk.StringVar(value="Ready."); ttk.Label(bar, textvariable=self.status, style="Muted.TLabel").pack(side="left", padx=8)
        res = ttk.LabelFrame(main, text="Coaching", padding=8); res.pack(fill="both", expand=True)
        self.result = tk.Text(res, height=9, wrap="word", font=("Segoe UI", 10), relief="flat"); self.result.pack(fill="both", expand=True)
        lg = ttk.LabelFrame(main, text="Progress", padding=6); lg.pack(fill="both", expand=False, pady=(8, 0))
        self.log = tk.Text(lg, height=8, wrap="none", font=("Consolas", 9), relief="flat", foreground="#444"); self.log.pack(fill="both", expand=True)
        ttk.Label(main, text="The production model is unchanged. The experimental model was evaluated on 13 phone clips of one batter "
                             "(10/13 leave-one-clip-out) and never on laptop-camera footage.", style="Muted.TLabel", wraplength=860).pack(anchor="w", pady=(6, 0))
        root.after(100, self.poll)

    def browse(self):
        from tkinter import filedialog
        f = filedialog.askopenfilename(title="Camera 1 video", filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv *.MOV *.MP4"), ("All files", "*.*")])
        if f: self.video.set(f); self.mode.set("file")

    def start(self):
        from tkinter import messagebox
        if self.proc is not None: return
        try:
            secs = float(self.seconds.get()) if self.seconds.get().strip() else None
            args = build_args(self.mode.get(), self.video.get().strip(), self.camera.get().strip() or "0", self.model.get(), self.compare.get(), self.voice.get(), secs)
        except ValueError as e:
            messagebox.showwarning(TITLE, str(e)); return
        self.state = {}; self.result.delete("1.0", "end"); self.log.delete("1.0", "end"); self.open_btn.configure(state="disabled")
        self.go.configure(state="disabled")
        self.status.set("Recording: use the camera window (SPACE start/stop)..." if self.mode.get() == "record" else "Analysing (about 1-3 minutes)...")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1")
        cmd = [sys.executable, "-B", "-m", "cricket_v2.coach_app", *args]
        self.log.insert("end", "> " + " ".join(cmd[3:]) + "\n")
        def run():
            try:
                self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for line in self.proc.stdout: self.q.put(("line", line))
                self.q.put(("done", self.proc.wait()))
            except Exception as e:
                self.q.put(("line", f"ERROR: {e}\n")); self.q.put(("done", 1))
        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "line":
                    if not any(s in val for s in ("tensorflow", "oneDNN", "WARNING", "rebuild TensorFlow", "instructions")):
                        self.log.insert("end", val); self.log.see("end")
                    parse_line(val, self.state)
                else:
                    self.finish(val)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def finish(self, code):
        self.proc = None; self.go.configure(state="normal")
        if self.state.get("coaching"):
            self.result.insert("end", "\n\n".join(self.state["coaching"]))
        if self.state.get("report"):
            self.open_btn.configure(state="normal"); self.status.set("Done - open the report for charts, measurements and their accuracy.")
        else:
            self.status.set("Finished without a report (cancelled or failed) - see Progress." if code else "Finished.")

    def open_report(self):
        if self.state.get("report"): webbrowser.open(Path(self.state["report"]).resolve().as_uri())


def main():
    import tkinter as tk
    root = tk.Tk(); App(root); root.mainloop()


if __name__ == "__main__":
    main()
