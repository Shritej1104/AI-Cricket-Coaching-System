"""Build a personal technique reference profile from a batch run of coach_app (writes a NEW json; never overwrites one).
Shot labels come from the FILE NAMES (cover*, pull*, squarecut*), not from a model. Use only clips filmed from one camera position.

  python scripts\\build_technique_reference.py results\\app\\<batch folder> models\\evaluation\\technique_reference_phone.json --profile phone
"""
import sys, json, argparse, datetime as dt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cricket_v2.coach_app import label_from_name

ap = argparse.ArgumentParser(); ap.add_argument("batch_dir"); ap.add_argument("out_json"); ap.add_argument("--profile", required=True)
a = ap.parse_args(); out = Path(a.out_json)
if out.exists():
    sys.exit(f"{out} already exists - choose a new name (reference files are never overwritten)")
clips = []
for f in sorted(Path(a.batch_dir).glob("*/*_result.json")):
    R = json.loads(f.read_text(encoding="utf-8")); t = R.get("technique") or {}; lab = label_from_name(R["clip"])
    if not t.get("values") or lab is None:
        print(f"skip {R['clip']}: {'no technique values' if not t.get('values') else 'no label in file name'}"); continue
    clips.append(dict(clip=R["clip"], shot=lab, values={k: dict(value=v["value"], sensitivity=v.get("sensitivity")) for k, v in t["values"].items()}))
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(profile=a.profile, created=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), source=str(a.batch_dir),
                               label_source="file names", clips=clips), indent=1), encoding="utf-8")
print(f"wrote {out}: {len(clips)} clips")
