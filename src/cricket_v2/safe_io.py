"""Write guard: every write must land inside the v2 folder. Originals are read-only by construction."""
from __future__ import annotations
import json, os
from pathlib import Path

# v2 root = folder that contains src/. Override with CRICKET_V2_ROOT only if you move the package.
V2_ROOT = Path(os.environ.get("CRICKET_V2_ROOT", Path(__file__).resolve().parents[2])).resolve()


def safe_path(path) -> Path:
    p = Path(path).resolve()
    try:
        p.relative_to(V2_ROOT)
    except ValueError:
        raise PermissionError(f"Refusing to write outside the v2 folder ({V2_ROOT}): {p}")
    return p


def safe_mkdir(path) -> Path:
    p = safe_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_write_text(path, text: str) -> Path:
    p = safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def safe_write_json(path, obj) -> Path:
    return safe_write_text(path, json.dumps(obj, indent=2, default=_jsonable))


def safe_to_csv(df, path, **kw) -> Path:
    p = safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, **kw)
    return p


def safe_savefig(fig, path, **kw) -> Path:
    p = safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, **kw)
    return p


def _jsonable(o):
    import numpy as np
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    return str(o)
