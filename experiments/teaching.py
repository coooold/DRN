"""Temporary paired teaching assay: independent transfer, never a writer."""

import argparse
import random
import string
import tempfile

import numpy as np
from fifth import BASE, NEW, build, clone, demonstration, interface, parity

from drn.english import REST
from drn.materials import panel

DEV = NEW + b"#define DEVELOP 1\n"
FROZEN = b"#define PROBE_PEER 1\n#define FREEZE_AFFERENTS 1\n"
CUT = b"#define CUT_FAST 1\n#define CUT_PEER 1\n"
NONE = b"#define NO_LESSON 1\n"


def bank(seed, n, alphabet, length, permuted):
    rng = random.Random(seed)
    vocab = string.ascii_lowercase[:alphabet]
    letters = list(vocab)
    if permuted:
        rng.shuffle(letters)
    mapping = str.maketrans(vocab, "".join(letters))
    template = "Use the code: {}" if permuted else "Copy this: {}"
    seen = set()

    def draw(count, forbidden=()):
        rows = []
        while len(rows) < count:
            word = "".join(rng.choices(vocab, k=length or rng.choice((3, 4))))
            if word in seen:
                continue
            if any(v in word or v in word.translate(mapping) for v in forbidden):
                continue
            if word in template.lower() or word.translate(mapping) in template.lower():
                continue
            seen.add(word)
            rows.append((template.format(word), word.translate(mapping)))
        return rows

    novel = draw(64)
    clear = panel("clear")["repeat_material"]
    seen.update(a for _, a in clear)
    held = {a for _, a in novel} | {q.split()[-1] for q, _ in novel}
    seen.update(held)
    seen.update(w.translate(str.maketrans("".join(letters), vocab)) for w in held)
    forbidden = held | {a for _, a in clear}
    train = draw(n, forbidden)
    assert not any(w in q or w in a for w in forbidden for q, a in train)
    assert not set(a for _, a in train) & set(a for _, a in novel)
    return train, novel, clear


def evaluation(c, n, mode, rows):
    with clone(c, n, mode + FROZEN) as test:
        scores = []
        for cases in rows:
            test.pulses([REST] * 32, readout=False)
            ans = [interface(test, q)[0] for q, _ in cases]
            scores.append(
                (
                    sum(o == a for o, (_, a) in zip(ans, cases)),
                    sum(o[:1] == a[:1] for o, (_, a) in zip(ans, cases)),
                )
            )
        test.audit()
        f = test.state["field"]
        np.testing.assert_array_equal(
            f[BASE + 200000 : BASE + 485000],
            n.state["field"][BASE + 200000 : BASE + 485000],
        )
    return scores


def trial(c, seed, args, mode):
    train, novel, clear = bank(seed, args.n, args.alphabet, args.length, args.code)
    c.MODE = mode + b"#define ISOLATE_TRAIN 1\n"
    with c.Network(seed=seed) as net:
        for j in range(0, len(train), 64):
            net.pulses(
                [e for q, a in train[j : j + 64] for e in demonstration(q, a)],
                readout=False,
            )
            if j + 64 not in (128, len(train)) or args.quick and j + 64 != len(train):
                continue
            net.audit()
            f = net.state["field"][BASE:]
            print(
                seed,
                mode,
                j + 64,
                "advisory_votes_correct_direct",
                f[371500:371506].tolist(),
                "qualified",
                np.sum(f[370000:370200] >= 128),
                "lessons",
                sum(f[370200:370400]),
                "tuned",
                np.sum(f[380000:463200] >> 8 != 0),
                "gain_std",
                round((f[380000:463200] >> 8).std() / 128, 3),
                "M_qual",
                np.sum(f[370100:370200] >= 128),
                "M_teach",
                sum(f[370300:370400]),
                "M_eligible",
                sum(f[370700:370800]),
                "M_exposed",
                sum(f[370500:370600]),
                flush=True,
            )
            assert np.abs(f[470000:483312]).max() <= 96
            assert np.abs(f[200000:366400]).max() <= 1536
            assert np.abs(f[370000:370200]).max() <= 2048
            assert np.all(f[370200:370400] <= f[370400:370600])
            for name, m in (
                ([] if args.only else [("student", mode + CUT)])
                + ([("full", mode)] if j + 64 == len(train) and args.full else [])
                + ([("solo", mode + CUT + b"#define SOLO 1\n")] if args.solo else [])
            ):
                print(
                    name,
                    "train, novel, Clear (exact, first)",
                    evaluation(
                        c, net, m, [train[:16], novel, clear if not args.code else []]
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--alphabet", type=int, default=26)
    p.add_argument("--length", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    for k in (
        "always",
        "apprentice",
        "peeronly",
        "only",
        "full",
        "code",
        "pair",
        "static",
        "uniform",
        "scramble",
        "quick",
        "solo",
    ):
        p.add_argument("--" + k, action="store_true")
    a = p.parse_args()
    assert (
        a.n > 0
        and a.n % 64 == 0
        and a.alphabet ** (a.length or 3) > 4 * a.n + 512
        and 1 < a.alphabet <= 26
        and (not a.only or a.solo)
    )
    if a.apprentice or a.peeronly:
        DEV+=b"#define APPRENTICE 1\n"
    if a.peeronly:
        DEV+=b"#define PEER_ONLY 1\n"
    with tempfile.TemporaryDirectory() as tmp:
        c = build(tmp)
        parity(c, DEV)
        parity(c, DEV + b"#define ISOLATE_TRAIN 1\n")
        for seed in a.seeds:
            for mode in (
                [DEV]
                + ([DEV + NONE] if a.pair else [])
                + ([DEV + b"#define ALWAYS_ADVISE 1\n"] if a.always else [])
                + ([DEV + b"#define STATIC_INPUT 1\n"] if a.static else [])
                + ([DEV + b"#define UNIFORM 1\n"] if a.uniform else [])
                + ([DEV + b"#define SCRAMBLE 1\n"] if a.scramble else [])
            ):
                trial(c, seed, a, mode)
