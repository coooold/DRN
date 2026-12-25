"""Current model access, atomic service state and paired retention diagnostics."""

import os
import tempfile
from datetime import datetime


from .corpus import ROOT
from .lineage import HOME, load_head

LOG = ROOT / "research"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def current():
    head = load_head(HOME)
    if not head:
        raise RuntimeError("No live model")
    return HOME / f"stage-{head['stage']:08d}" / "model.npz", head


def retention(old, new):
    if not old or len(old) != len(new):
        raise ValueError("Expected paired observations")
    return {
        "samples": len(old),
        "before": sum(old),
        "after": sum(new),
        "lost": sum(x and not y for x, y in zip(old, new)),
        "gained": sum(y and not x for x, y in zip(old, new)),
    }
