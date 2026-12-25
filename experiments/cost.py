"""Counterbalanced new-skill costs and delayed retention on one growing state."""

import argparse
import itertools
import random
import tempfile

from generations import ALL, build, feed, probe, start


def curriculum(seed):
    rng = random.Random(seed)
    vocab = list("abcdefghijklmnopqrstuvwxyz")
    rng.shuffle(vocab)
    stages = []
    for i in range(4):
        letters = vocab[6 * i : 6 * i + 6]
        while True:
            outputs = rng.sample(letters, 6)
            if all(a != b for a, b in zip(letters, outputs)):
                break
        substitution = dict(zip(letters, outputs))
        words = ["".join(x) for x in itertools.product(letters, repeat=3)]
        rng.shuffle(words)
        pairs = [
            ("Use the code: " + w, "".join(substitution[x] for x in w)) for w in words
        ]
        stages.append((pairs[:128], pairs[128:144]))
    assert len({x for train, test in stages for x, _ in train + test}) == 576
    assert len({y for train, test in stages for _, y in train + test}) == 576
    return stages


def assess(c, seed, rotation, cuts, train_only=False):
    stages = curriculum(seed)
    order = [(rotation + i) % 4 for i in range(4)]
    with start(c, seed, cuts) as n:
        for j, i in enumerate(order):
            train, test = stages[i]
            curve = []
            points = [16, 24, 32, 40, 48, 56, 64, 80, 96, 128]
            begin = 0
            for end in points:
                feed(n, train[begin:end])
                begin = end
                curve.append(probe(c, n, [test], [3])[0][0])
            # Censor rather than converting failure into a cheap observation.
            cost = next(
                (points[k] for k in range(len(points)) if min(curve[k:]) >= 12), None
            )
            print("cost", seed, rotation, cuts, j, i, curve, cost, flush=True)
        n.audit()
        print(
            "retention",
            seed,
            rotation,
            cuts,
            [r[0] for r in probe(c, n, [stages[i][1] for i in order], [3])],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=8273)
    parser.add_argument("--rotations", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        c = build(tmp)
        for r in args.rotations:
            assess(c, args.seed, r, 0)
            if args.control:
                assess(c, args.seed, r, ALL)
