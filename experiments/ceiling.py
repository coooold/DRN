"""Fixed-kernel longitudinal assay. One in-memory trajectory, no model selection."""

import random
import string
import tempfile
import time

import numpy as np
from generations import TRACE, build, feed, metrics, probe, start
from teaching import bank


def run(c, seed=5281):
    points = (0, 224, 448, 896, 1792, 3584, 7168)
    train, novel, _ = bank(seed, points[-1], 26, 3, True)
    assert len(set(train)) == len(train)
    letters = list(string.ascii_lowercase)
    random.Random(seed).shuffle(letters)
    table = str.maketrans(string.ascii_lowercase, "".join(letters))
    assert all(q.split()[-1].translate(table) == a for q, a in train + novel)
    reword = [("Apply the code: " + q.split()[-1], a) for q, a in novel]
    longer = [
        (q + q2[-1], a + a2[-1])
        for (q, a), (q2, a2) in zip(novel, novel[1:] + novel[:1])
    ]
    assert len(set(longer)) == 64
    t = time.monotonic()
    with start(c, seed) as n:
        begin = 0
        prior = np.zeros(3, dtype=np.int64)
        for end in points:
            for j in range(begin, end, 32):
                feed(n, train[j : j + 32])
                if (j + 32) % 512 == 0:
                    print("fed", j + 32, round(time.monotonic() - t), flush=True)
            n.audit()
            m = metrics(n)
            now = np.array([np.sum(m[k]) for k in ("offers", "right", "flow")])
            delta = now - prior
            prior = now
            hist = n.state["field"][TRACE + 1000 : TRACE + 1900].reshape(3, 3, 100)
            joint = [
                probe(c, n, [cases], [3])[0][0]
                for cases in (
                    novel,
                    reword,
                    longer,
                    train[:64],
                    train[max(0, end - 64) : end or 64],
                )
            ]
            solo = probe(c, n, [novel])[0] if end else []
            print(
                "samples",
                end,
                "joint",
                joint,
                "solo",
                solo,
                "interval",
                delta.tolist(),
                "peak",
                round(float(hist.sum((0, 1)).max() / max(1, hist.sum())), 4),
                "seconds",
                round(time.monotonic() - t),
                flush=True,
            )
            begin = end


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(build(tmp))
