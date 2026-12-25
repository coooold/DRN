"""Only peripheral English stimuli and motor readout. No lesson bank."""

from . import atlas
from .core import symbol

REST = (atlas.QUIET, False, False)


def speech(text, imitate=False):
    if not text.strip():
        raise ValueError("Nonempty English text required")
    out = []
    for c in text:
        x = symbol(c)
        if out and out[-1][0] == x:
            out.append((atlas.PAUSE, imitate, False))
        out.append((x, imitate, False))
    return out


def read(votes):
    best = int(votes.argmax())
    if votes[best] < 3 or (votes == votes[best]).sum() > 1:
        return None
    return best


def ask(net, q, limit=128):
    # Imported lazily because instruct also uses the peripheral encoder.
    from .instruct import render, respond

    done, row = respond(net, q, budget=limit)
    return render(row), done
