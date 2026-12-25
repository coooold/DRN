"""Symmetric three-population developmental assay. No checkpoint I/O."""

import argparse
import tempfile

import numpy as np
from fifth import BASE, build, clone, demonstration, interface, parity
from teaching import DEV, FROZEN, bank

from drn.english import REST

MODE = DEV + b"#define COLONY 1\n#define ISOLATE_TRAIN 1\n"
READ = DEV + b"#define COLONY 1\n#define SOLO 1\n" + FROZEN
TRACE = BASE + 373000
ALL = 0b111111111


def feed(n, rows):
    n.pulses([e for q, a in rows for e in demonstration(q, a)], readout=False)


def probe(core, n, tests, which=range(3)):
    scores = []
    with clone(core, n, READ) as t:
        f = t.state["field"]
        for g in which:
            f[TRACE + 90] = g
            t.pulses([REST] * 40, readout=False)
            scores.append(
                [sum(interface(t, q)[0] == a for q, a in rows) for rows in tests]
            )
        t.audit()
        for lo, hi in [(200000, 373090), (373091, 485000)]:
            np.testing.assert_array_equal(
                n.state["field"][BASE + lo : BASE + hi], f[BASE + lo : BASE + hi]
            )
    return np.array(scores).T.tolist()


def metrics(n):
    a = n.state["field"][TRACE + 40 : TRACE + 76]
    return dict(
        flow=a[:9].reshape(3, 3).tolist(),
        correct=a[9:18].reshape(3, 3).tolist(),
        direct=a[18:21].tolist(),
        offers=a[21:24].tolist(),
        right=a[24:27].tolist(),
        breadth=a[27:30].tolist(),
        onset=a[30:33].tolist(),
    )


def start(c, seed, cut=0):
    c.MODE = MODE
    n = c.Network(seed=seed)
    n.state["field"][TRACE + 91] = cut
    return n


def relay(c, seed, count, ablations):
    train, novel, _ = bank(seed, count, 26, 3, True)
    with start(c, seed) as n:
        for i in range(0, count, 32):
            feed(n, train[i : i + 32])
            m = metrics(n)
            if i + 32 in (128, 256, count):
                hist = n.state["field"][TRACE + 1000 : TRACE + 1900].reshape(3, 3, 100)
                print(
                    seed,
                    i + 32,
                    m,
                    "peakShare",
                    round(float(hist.sum((0, 1)).max() / max(1, hist.sum())), 3),
                    flush=True,
                )
        n.audit()
        scores = probe(c, n, [novel])[0]
        print(
            seed,
            "isolated",
            scores,
            "credit +/-",
            [
                (int((x > 0).sum()), int((x < 0).sum()))
                for x in [n.state["field"][BASE + 376000 : BASE + 377800] >> 16]
            ],
            flush=True,
        )
    if not ablations:
        return
    # Predeclared diagnostic order, no score-based selection. This never
    # changes wiring in the unlesioned run.
    order = np.argsort(m["onset"])
    if min(m["onset"]) == 0 or len(set(m["onset"])) < 3:
        print("no strict ordering", seed, flush=True)
        order = None
    tests = [("none", ALL)]
    if order is not None:
        a, b, d = map(int, order)
        ab = 1 << (3 * a + b)
        bd = 1 << (3 * b + d)
        tests.extend(
            [("ab_only", ALL ^ ab), ("bc_only", ALL ^ bd), ("chain", ALL ^ ab ^ bd)]
        )
        print("order", order, flush=True)
    isolated = {}
    for label, cut in tests:
        with start(c, seed, cut) as n:
            feed(n, train)
            n.audit()
            obs = metrics(n)
            assert obs["direct"] == m["direct"]
            assert all(
                not x or not (cut & (1 << i))
                for i, x in enumerate(np.ravel(obs["flow"]))
            )
            isolated[label] = probe(c, n, [novel])[0]
            print(
                seed,
                label,
                isolated[label],
                obs["flow"],
                obs["correct"],
                obs["onset"],
                flush=True,
            )
    if order is not None:
        control, ab_run, bc_run, chain = [
            np.array(isolated[k]) for k in ("none", "ab_only", "bc_only", "chain")
        ]
        assert (
            ab_run[d] == control[d]
            and bc_run[b] == control[b]
            and chain[b] == ab_run[b]
        )
        assert control[a] == chain[a] == bc_run[a] == ab_run[a]
        print(
            seed,
            "effects: intact, A-to-B, B-to-C, via-B",
            sum(scores) - control.sum(),
            chain[b] - control[b],
            chain[d] - control[d],
            chain[d] - bc_run[d],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--cuts", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as root:
        c = build(root)
        parity(c, MODE)
        for seed in args.seeds:
            relay(c, seed, args.count, args.cuts)
