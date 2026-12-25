"""Frozen, disposable measurements between checkpoints. Never train or select a model."""

import random
from collections import Counter, defaultdict

import numpy as np

from .atlas import EVIDENCE, CROSS, MERIT, ARBOR, PLATEAUS
from .clear_run import SEEDS, summary
from .core import Network
from .corpus import DATA
from .english import REST, read
from .learning_probe import acquisition, predictive_skill, reuse
from .listening import _quiet, _winner
from .materials import panel
from .microscopy import development, teaching_sources
from .monitor import current, retention
from .transfer import probe


def paired_shuffle(data):
    """Euler walk with identical directed transition counts and endpoints."""
    edges = defaultdict(list)
    for a, b in zip(data, data[1:]):
        edges[a].append(b)
    rng = random.Random(9037)
    for row in edges.values():
        rng.shuffle(row)
    stack = [data[0]]
    result = []
    while stack:
        row = edges[stack[-1]]
        if row:
            stack.append(row.pop())
        else:
            result.append(stack.pop())
    shuffled = bytes(reversed(result))
    if Counter(zip(data, data[1:])) != Counter(zip(shuffled, shuffled[1:])):
        raise AssertionError("Transition counts changed")
    return shuffled


def joint(net, data):
    """Both votes at the same quiet tick, before the next stimulus."""
    _quiet(net, 128)
    previous = None
    trials = sense = motor = both = 0
    for byte in data:
        target = byte - 32
        net.pulses([REST], readout=False)
        if previous is not None and target and target != previous:
            v = _winner(net.state["field"][EVIDENCE : EVIDENCE + 100])
            votes = (net.state["raster"][0].reshape(30, 100) & 1).sum(axis=0)
            pm = read(votes)
            trials += 1
            sense += int(v == target)
            motor += int(pm == target)
            both += int(v == pm == target)
        net.pulses([(target, False, False)], readout=False)
        previous = target
    net.audit()
    return {"trials": trials, "sense": sense, "motor": motor, "both": both}


def measure(head, baseline=None):
    path, h = current()
    if h != head:
        raise RuntimeError("Checkpoint changed before measurement")
    with (DATA / "validation.txt").open("rb") as f:
        f.seek(131072)
        text = f.read(2048)
    if len(text) != 2048:
        raise ValueError("Incomplete validation slice")
    with Network(checkpoint=path, lesion="frozen") as net:
        structural = development(net.state["field"])
        structural["teaching"] = teaching_sources(net)
        structural["prediction"] = predictive_skill(net.state["field"], text)
        field = net.state["field"]
        structural["cross"] = {
            "tuned": int(
                np.count_nonzero(np.bitwise_count(field[CROSS:MERIT] & 0xFF00) != 4)
            ),
            "protected": int(np.count_nonzero(field[MERIT:ARBOR] >= 8)),
            "opposed": int(np.count_nonzero(field[MERIT:ARBOR] <= -8)),
        }
        boutons = field[ARBOR:PLATEAUS].reshape(-1, 2, 2)
        structural["arbor"] = {
            "mature": np.count_nonzero(boutons & 0xFF0000, axis=(0, 2)).tolist(),
            "occupied": np.count_nonzero(boutons & 0xFFFF00, axis=(0, 2)).tolist(),
        }
        counts = joint(net, text)
    shuffled = paired_shuffle(text)
    with Network(checkpoint=path, lesion="frozen") as net:
        scrambled = joint(net, shuffled)
    with Network(checkpoint=path, lesion="frozen_arbor") as net:
        disconnected = joint(net, text)
    if counts["trials"] != scrambled["trials"]:
        raise AssertionError("Changed sample size")
    pack = panel("clear")
    rows = []
    for seed in SEEDS:
        result = probe(pack, shuffle_seed=seed, lesion="frozen")
        if result["sha256"] != h["sha256"]:
            raise RuntimeError("Checkpoint changed during measurement")
        rows.append(result["scores"])
    reuse_result = reuse(path, pack)
    learning = acquisition(path)
    if current()[1] != h:
        raise RuntimeError("Stale assessment")
    review = [k for k, g in pack.schema["groups"].items() if g["review"]]
    old = [int(ok) for row in rows for k in review for ok in row[k]["correct"]]
    if baseline is None:
        baseline = old
    result = {
        "stage": h["stage"],
        **summary(pack, rows),
        **counts,
        "structure": structural,
        "scrambled": scrambled,
        "disconnected": disconnected,
        "reuse": reuse_result,
        "learning": learning,
        "review_changes": retention(baseline, old),
    }
    return result, baseline
