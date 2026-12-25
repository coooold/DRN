"""Forward-only stage 353 capacity assay. No experimental shaders."""

import argparse
import hashlib
import json
import time
from collections import Counter

from teaching import bank

from drn.atlas import COLONY
from drn.clear_run import check, ready
from drn.core import Network
from drn.corpus import digest
from drn.english import REST
from drn.instruct import demonstration, render, respond
from drn.lineage import V26_UPGRADE, commit_instruction, compatible_kernel
from drn.materials import panel
from drn.monitor import current

ORIGIN = "11239b26075dcba389b0281ea0cdb2a6d9e389acdf83d5b94a1933502f01e3a2"
POINTS = (0, 224, 448, 896, 1792, 3584)


def measure(h, groups, end, info):
    path, live = current()
    assert live == h
    scores = {}
    for key, cases in groups.items():
        with Network(checkpoint=path) as n:
            assert n.time == h["ticks"] and n.kernel_hash == V26_UPGRADE[1]
            out = [render(respond(n, q)[1]) for q, a in cases]
            n.audit()
        scores[key] = [
            sum(x == a for x, (_, a) in zip(out, cases)),
            sum(x[:1] == a[:1] for x, (_, a) in zip(out, cases)),
            Counter(map(len, out)).most_common(2),
        ]
    with Network(checkpoint=path, lesion="colony") as n:
        cases = groups["novel"]
        f = n.state["field"][COLONY + 373040 : COLONY + 373067]
        print(
            "flow",
            int(f[:9].sum()),
            int(f[9:18].sum()),
            "offers",
            int(f[21:24].sum()),
            int(f[24:].sum()),
        )
        out = [render(respond(n, q)[1]) for q, a in cases]
        scores["cut"] = [
            sum(x == a for x, (_, a) in zip(out, cases)),
            sum(x[:1] == a[:1] for x, (_, a) in zip(out, cases)),
        ]
        n.audit()
    print(
        end,
        h["stage"],
        scores,
        info["distributions"]["persistent"],
        info["distributions"]["cortical"],
        h["validation"],
        flush=True,
    )


def run(expected, commit):
    train, test, _ = bank(5281, 7168 + POINTS[-1], 26, 3, True)
    prior, train = train[:7168], train[7168:]
    fingerprint = hashlib.sha256(json.dumps(train).encode()).hexdigest()
    old = panel("clear")
    h = current()[1]
    if expected != h["sha256"]:
        raise ValueError("Live digest mismatch")
    end = 0
    if expected != ORIGIN:
        d = h["details"]
        if d.get("origin_sha") != ORIGIN or d.get("course") != fingerprint:
            raise ValueError("Not this course")
        end = d["completed"]
        assert (
            0 < end <= POINTS[-1] and end % 224 == 0 and h["stage"] == 353 + end // 224
        )
    kernel = V26_UPGRADE[1]
    ready(h)
    if end:
        info = check(h, kernel)
    else:
        from drn.background import WATERMARK, guard
        from drn.development import structure

        path, head = current()
        guard(head, json.loads(WATERMARK.read_text()))
        with Network(checkpoint=path) as n:
            if (
                head != h
                or digest(path) != expected
                or n.time != h["ticks"]
                or not compatible_kernel(h, n)
                or n.kernel_hash != kernel
                or n.state["field"][COLONY:].any()
            ):
                raise ValueError("Unsafe extension")
            n.audit()
            info = structure(n)
    while True:
        if end in POINTS or not commit:
            groups = {
                "novel": test,
                "reword": [("Apply the code: " + q.split()[-1], a) for q, a in test],
                "longer": [
                    (q + r[-1], a + b[-1])
                    for (q, a), (r, b) in zip(test, test[1:] + test[:1])
                ],
                "early": prior[:64],
                "recent": train[end - 64 : end] if end else prior[-64:],
                "review": [
                    row
                    for k in (
                        "review_repeat",
                        "review_completion",
                        "review_color",
                        "review_place",
                    )
                    for row in old[k][:16]
                ],
            }
            measure(h, groups, end, info)
        if not commit or end == POINTS[-1]:
            return
        ready(h)

        def action(n, last, h=h, end=end):
            if last != h or n.kernel_hash != kernel:
                raise ValueError("Parent changed")
            for j in range(end, end + 224, 32):
                n.pulses(
                    [e for q, a in train[j : j + 32] for e in demonstration(q, a)],
                    readout=False,
                )
            n.pulses([REST] * 96, readout=False)
            n.audit()
            return {
                "lessons": 224,
                "completed": end + 224,
                "origin_sha": ORIGIN,
                "course": fingerprint,
                "seed": 5281,
                "noise": 0,
            }

        start = time.monotonic()
        h = commit_instruction(action, expected=h["sha256"])
        end += 224
        info = check(h, kernel)
        print(
            "saved",
            h["stage"],
            end,
            round(time.monotonic() - start, 1),
            h["sha256"][:10],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--expect", required=True)
    p.add_argument("--commit", action="store_true")
    args = p.parse_args()
    run(args.expect, args.commit)
