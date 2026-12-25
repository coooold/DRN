"""Collect free responses. Only the offline scorer receives answer keys."""

import random

import numpy as np

from .core import Network
from .english import REST
from .instruct import Noise, render, respond
from .materials import course as load_course
from .materials import fingerprint
from .materials import panel as load_panel
from .monitor import current
from .scoring import grade


def legacy():
    return load_panel("legacy")


def held_out():
    return load_panel("held")


def panel(final=False):
    return load_panel("final" if final else "panel")


def course(index):
    return load_course("supplement", index)


def probe(
    groups,
    *,
    rate=0.0,
    ablate=False,
    reverse=False,
    rest=0,
    projection=None,
    lesion=None,
    shuffle_seed=None,
    noise_seed=31337,
):
    path, h = current()
    result = {
        "stage": h["stage"],
        "sha256": h["sha256"],
        "noise": rate,
        "ablate": ablate,
        "rest": rest,
        "panel": fingerprint(groups),
        "shuffle_seed": shuffle_seed,
        "noise_seed": noise_seed,
        "scores": {},
    }
    with Network(checkpoint=path, lesion=lesion) as net:
        result["kernel"] = net.kernel_hash
        if ablate:
            net.state["plastic"].fill(255)
        if projection == "stable":
            for sheet in net.state["plastic"]:
                # Return only stable particles to the free pool.
                occupied = np.bitwise_count(sheet & 0xFF00).astype(np.uint32)
                sheet[:] = (sheet & 0xFF00) | ((1 << (8 - occupied)) - 1)
        elif projection is not None:
            raise ValueError("Unknown projection")
        if rest:
            net.pulses([REST] * rest, readout=False)
        result["scores"] = evaluate_on(
            net,
            groups,
            rate=rate,
            noise_seed=noise_seed,
            shuffle_seed=shuffle_seed,
            reverse=reverse,
        )
        result["ticks"] = net.time - h["ticks"]
    return result


def evaluate_on(
    net, groups, *, rate=0.0, noise_seed=31337, shuffle_seed=None, reverse=False
):
    """Assess the caller's disposable state without reloading its checkpoint."""
    noise = Noise(rate, noise_seed)
    # No labels, references or expected lengths in the presentation stream.
    order = [(k, i, q) for k, g in groups.items() for i, (q, _) in enumerate(g)]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    observations = {key: [None] * len(group) for key, group in groups.items()}
    for name, i, q in order:
        ended, row = respond(net, q, noise=noise)
        observations[name][i] = (ended, render(row), row)
    net.audit()
    scores = {}
    schema = getattr(groups, "schema", {}).get("groups", {})
    for name, pairs in groups.items():
        meta = schema.get(name, {})
        scores[name] = grade(pairs, observations[name], meta, reverse)
        if meta.get("paired"):
            score = scores[name]
            ok = score["correct"]
            score["pair_hits"] = sum(
                a and b for a, b in zip(ok[::2], ok[1::2], strict=True)
            )
    return scores


def report(label, result):
    print(
        label,
        result["stage"],
        {k: (v["hits"], v["exact"], v["trials"]) for k, v in result["scores"].items()},
        flush=True,
    )
    paired = {
        k: (v["pair_hits"], v["trials"] // 2)
        for k, v in result["scores"].items()
        if "pair_hits" in v
    }
    if paired:
        print("两题均正确的组数 / 总组数", paired, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="只测验 live；依次列出规则命中、精确命中、题数"
    )
    parser.add_argument(
        "--ablate", action="store_true", help="仅在测验内存中释放通用突触"
    )
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--suite", default="held", help="测验语料名，例如 basics")
    parser.add_argument("--shuffle-seed", type=int, help="跨组打乱出题顺序，评分时还原")
    parser.add_argument("--noise-seed", type=int, default=31337)
    args = parser.parse_args()
    report(
        "规则命中 / 精确命中 / 题数",
        probe(
            load_panel(args.suite),
            rate=args.noise,
            ablate=args.ablate,
            reverse=True,
            shuffle_seed=args.shuffle_seed,
            noise_seed=args.noise_seed,
        ),
    )
