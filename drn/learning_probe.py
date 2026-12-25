"""Read-only examiner: paired representation contrast and fixed-exposure learning.

Labels are used to construct the evaluation contrasts, never to select a unit
or steer a model update. Only an independently loaded disposable network
receives the small acquisition assay's demonstrations.
"""

import random

import numpy as np

from .core import Network
from .english import REST
from .instruct import render, respond, stimulus, train
from .microscopy import SOURCES


def separation_margin(a, b):
    """Compare aligned and mismatched pairs at equal sample count."""
    if a.shape != b.shape or a.ndim != 2 or len(a) % 2 or not len(a):
        raise ValueError("Expected paired observations")
    paired = np.bitwise_count(a ^ b).sum(axis=1, dtype=np.int32)
    swapped = np.bitwise_count(a ^ b[np.arange(len(b)) ^ 1]).sum(axis=1, dtype=np.int32)
    scale = 100 / (11 * a.shape[1])
    return {
        "aligned_distance": float(paired.mean() * scale),
        "contrast_distance": float(swapped.mean() * scale),
        "margin": float((swapped.mean() - paired.mean()) * scale),
        "positive_pairs": int(((swapped - paired).reshape(-1, 2).sum(1) > 0).sum()),
        "pairs": len(a) // 2,
    }


def reuse(path, pack):
    # The foil has the same blank and template but a different meaning.
    # Capture every assembly at the common peripheral boundary.
    trained = {answer: q for q, answer in pack["review_completion"]}
    cases = pack["new_clue"]
    if any(
        a == b or a[:-1] != b[:-1]
        for (_, a), (_, b) in zip(cases[::2], cases[1::2], strict=True)
    ):
        raise ValueError("Broken contrast")
    queries = [trained[a] for _, a in cases] + [q for q, _ in cases]
    order = list(range(len(queries)))
    random.Random(12793).shuffle(order)
    samples = np.empty((len(order), 128), np.int32)
    with Network(checkpoint=path, lesion="frozen") as net:
        for i in order:
            net.pulses([REST] * 64 + stimulus(queries[i]), readout=False)
            samples[i] = np.concatenate(
                [net.state["field"][s] for s in SOURCES.values()]
            )
        net.audit()
    a, b = np.split(samples, 2)
    return separation_margin(a, b)


def acquisition(path):
    # Independent material with equally frequent, arbitrary one-symbol
    # responses. No prompt in the ordinary training stream or Clear panel.
    cues = [
        "willow",
        "copper",
        "pebble",
        "orchid",
        "maple",
        "coral",
        "birch",
        "amber",
        "cedar",
        "lilac",
        "acorn",
        "moss",
        "walnut",
        "velvet",
        "granite",
        "tulip",
    ]
    labels = list("bdfgklmnprstvwxy")
    random.Random(30591).shuffle(labels)
    lessons = [
        {"instruction": f"Give the signal for {word}.", "response": a}
        for word, a in zip(cues, labels, strict=True)
    ]
    queries = [(item["instruction"], item["response"]) for item in lessons]
    queries.extend(
        (f"Which signal goes with {word}?", a)
        for word, a in zip(cues, labels, strict=True)
    )
    order = list(range(len(queries)))
    random.Random(5917).shuffle(order)

    def measure(repetitions, *, disconnect=False):
        rng = random.Random(312)
        hits = [0, 0]
        with Network(checkpoint=path) as net:
            if repetitions:
                train(
                    net,
                    [
                        row
                        for _ in range(repetitions)
                        for row in rng.sample(lessons, len(lessons))
                    ],
                )
            if disconnect:
                # Surgical readout control only on this disposable copy,
                # after identical exposures, before the first query.
                from .atlas import ARBOR, PLATEAUS, bound

                net.state["field"][ARBOR:PLATEAUS] = bound(0)
            net.pulses([REST] * 96, readout=False)
            for i in order:
                q, answer = queries[i]
                _, row = respond(net, q)
                hits[i // len(cues)] += int(render(row) == answer)
            net.audit()
        return hits

    pre = measure(0)
    curve = [pre, measure(1), measure(2), measure(4)]
    post = curve[-1]
    return {
        "curve": curve,
        "without_arbor": measure(4, disconnect=True),
        "items": len(cues),
        "demonstrations": 4 * len(cues),
        "before": pre[0],
        "after": post[0],
        "gain": post[0] - pre[0],
        "transfer_before": pre[1],
        "transfer_after": post[1],
        "transfer_gain": post[1] - pre[1],
    }


def predictive_skill(field, data):
    """Frozen projection error vs the same slow baseline on clean prose.

    One previous pulse is eligible at the fixed REST/sense cadence. We
    evaluate the conditional projection, not the categorical PM readout.
    This assumes the input cell fired, independent of execution noise.
    """
    from .atlas import EXPECTED, RECEPTIVE, TAGGED

    if len(data) < 2:
        raise ValueError("Two or more stimuli required")
    d = np.arange(704, dtype=np.uint32)
    wire = d * 271 + np.arange(100, dtype=np.uint32)[:, None]
    wire ^= wire >> 16
    wire *= np.uint32(0x7FEB352D)
    wire ^= wire >> 15
    wire *= np.uint32(0x846CA68B)
    wire ^= wire >> 16
    code = np.where((wire & 128) != 0, 4, -4)
    baseline = field[EXPECTED:TAGGED] / 128
    bank = field[RECEPTIVE:EXPECTED].reshape(704, 200)
    weights = np.bitwise_count(bank.T & 0xFF00).astype(np.int16) - 4
    seq = np.frombuffer(data, np.uint8) - 32
    expected = code[seq[1:]] - baseline
    naive = float(np.mean(expected**2))
    learned = float(np.mean((expected - weights[seq[:-1]]) ** 2))
    return {
        "marginal_mse": naive,
        "conditional_mse": learned,
        "skill": 100 * (1 - learned / naive) if naive else None,
        "tuned": int(np.count_nonzero(weights)),
    }
