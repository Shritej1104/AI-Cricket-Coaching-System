#!/usr/bin/env python
"""
fetch_public_cricketshot.py - ONE command that downloads the public rokmr/cricket-shot dataset, keeps only the three
project classes, and prepares features for the experiments. Run on your PC (it has internet; the cloud workspace does not).

  (from the repository root)
  python -B scripts\\fetch_public_cricketshot.py

What it does (nothing outside data\\external\\cricketshot_hf\\ is written; production files are only read):
  1. Downloads cricketshot.tar.gz (2,889,104,767 bytes) from Hugging Face, pinned to revision d8ef77a5..., with resume
     support (re-running continues a partial download). Verifies the byte size.
  2. Streams through the archive and extracts ONLY cricketshot/{train,val,test}/{cover,pull,square_cut}/*.avi
     (skips the 7 other classes and macOS '._' files) into data\\external\\cricketshot_hf\\videos\\.
  3. Writes manifest.csv: file, class, original split, size, SHA-256; flags byte-identical duplicates.
  4. Runs scripts\\extract_public_dataset.py (production MediaPipe settings + production CNN features) on the extracted
     videos -> data\\external\\cricketshot_hf\\features_<timestamp>\\features.npz (small; this is what the cloud uses).
  5. Deletes the 2.9 GB archive only if you pass --delete-archive (default: keep it).

Licence note (also in data\\external\\SOURCES.md): the dataset card says Apache-2.0, but the clips are TV-broadcast
footage collected from YouTube (CricShot10 lineage, "for research purposes only"). Use for non-commercial academic
research only; do not redistribute the videos; cite Sen et al. 2021 and Kumar 2025.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse, csv, hashlib, os, subprocess, tarfile, time, urllib.request
from pathlib import Path

REV = "d8ef77a54f1612a42a0ab49f732e49baf9c3cef8"
URL = f"https://huggingface.co/datasets/rokmr/cricket-shot/resolve/{REV}/cricketshot.tar.gz"
SIZE = 2889104767
KEEP = {"cover": "cover", "pull": "pull", "square_cut": "square_cut"}
V2 = Path(__file__).resolve().parents[1]


def download(url, dst: Path, expected=SIZE):
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = dst.stat().st_size if dst.exists() else 0
    if expected and have == expected:
        print(f"archive already complete: {dst}"); return dst
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    t0, last = time.time(), 0
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "ab" if have else "wb") as f:
        if have and r.status != 206:                      # server ignored Range -> restart cleanly
            f.truncate(0); have = 0
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b); have += len(b)
            if time.time() - last > 5:
                last = time.time(); sp = (have / max(1, time.time() - t0)) / 1e6
                print(f"  downloaded {have / 1e9:.2f} / {expected / 1e9:.2f} GB  ({sp:.1f} MB/s)", flush=True)
    if expected and dst.stat().st_size != expected:
        raise SystemExit(f"size mismatch: {dst.stat().st_size} != {expected} - re-run to resume")
    return dst


def extract(archive: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True); rows = []; skipped = {}
    with tarfile.open(archive, "r|gz") as tf:                  # streaming: no random access needed
        for m in tf:
            if not m.isfile(): continue
            parts = m.name.split("/"); base = parts[-1]
            cls = parts[-2] if len(parts) >= 2 else ""
            if base.startswith("._"): skipped["appledouble"] = skipped.get("appledouble", 0) + 1; continue
            if cls not in KEEP: skipped[cls] = skipped.get(cls, 0) + 1; continue
            split = parts[-3] if len(parts) >= 3 else ""
            rel = Path(split) / KEEP[cls] / base
            if ".." in rel.parts: continue                         # path-safety
            data = tf.extractfile(m).read()
            dst = out / rel; dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(data)
            rows.append(dict(file=str(rel).replace("\\", "/"), cls=KEEP[cls], split=split, size=len(data),
                             sha256=hashlib.sha256(data).hexdigest(), archive_member=m.name))
    seen = {}
    for r in rows:
        r["duplicate_of"] = seen.get(r["sha256"], ""); seen.setdefault(r["sha256"], r["file"])
    return rows, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default=URL); ap.add_argument("--expected-size", type=int, default=SIZE)
    ap.add_argument("--root", default=str(V2 / "data" / "external" / "cricketshot_hf"))
    ap.add_argument("--delete-archive", action="store_true"); ap.add_argument("--skip-features", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root); arch = root / "download" / "cricketshot.tar.gz"
    print(f"1/4 download {a.url}"); download(a.url, arch, a.expected_size)
    print("2/4 extract cover / pull / square_cut only"); rows, skipped = extract(arch, root / "videos")
    with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "cls", "split", "size", "sha256", "duplicate_of", "archive_member"]); w.writeheader(); w.writerows(rows)
    from collections import Counter
    c = Counter((r["split"], r["cls"]) for r in rows); d = sum(1 for r in rows if r["duplicate_of"])
    summary = [f"source {a.url}", f"kept {len(rows)} videos: {dict(sorted(c.items()))}", f"byte-identical duplicates {d}",
               f"skipped other classes/files {skipped}"]
    (root / "extract_report.txt").write_text("\n".join(summary), encoding="utf-8"); print("\n".join(summary))
    if not a.skip_features:
        print("3/4 pose + CNN features (production settings) - this takes a while")
        r = subprocess.run([sys.executable, "-B", str(V2 / "scripts" / "extract_public_dataset.py"), "--src", str(root / "videos"),
                            "--name", "cricketshot_hf_features", "--v2-root", str(V2)])
        if r.returncode != 0: raise SystemExit("feature extraction failed - see messages above")
    if a.delete_archive:
        arch.unlink(); print("archive deleted")
    print("4/4 done. Nothing outside", root, "and data\\external\\cricketshot_hf_features_* was written.")


if __name__ == "__main__":
    main()
