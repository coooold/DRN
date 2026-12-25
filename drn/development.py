"""Forward-only curricula and read-only probes. Reports are stdout only."""

import argparse
import json

import numpy as np

from .atlas import OFF, REGIONS
from .materials import course, panel, fingerprint
from .core import LESIONS, Network
from .english import REST
from .instruct import Noise, stimulus, train
from .lineage import commit_instruction
from .microscopy import SOURCES, separation
from .monitor import current

from .transfer import probe


def lessons(index):
    return course("common", index)


def challenge():
    return panel("challenge")


def transfer_questions():
    return panel("questions")


def paired_scores(result):
    scores = {}
    for pack in (challenge(), transfer_questions()):
        for name, meta in pack.schema["groups"].items():
            if meta.get("paired") and name in result["scores"]:
                hits = result["scores"][name]["correct"]
                scores[name] = (
                    sum(x and y for x, y in zip(hits[::2], hits[1::2], strict=True)),
                    len(hits) // 2,
                )
    return scores


def micro(question):
    path, h = current()
    with Network(checkpoint=path) as n:
        n.pulses(stimulus(question), readout=False)
        trace = []
        for event in [REST] * 8:
            n.pulses([event], readout=False)
            s = n.state["soma"]
            activity = [
                int(np.count_nonzero(x & 65536)) for x in np.split(s, OFF[1:-1] * 100)
            ]
            trace.append(activity)
        return dict(
            stage=h["stage"],
            regions=dict(
                zip(
                    REGIONS,
                    zip(
                        np.argmax(trace, axis=0).tolist(),
                        np.max(trace, axis=0).tolist(),
                    ),
                )
            ),
            v=[x[0] for x in trace],
            pm=[x[-1] for x in trace],
        )


def activity_contrasts(packs, lesion=None):
    # The neural observer receives only unmodified text, no labels or boundaries.
    path, _ = current()
    with Network(checkpoint=path, lesion=lesion) as n:
        return {
            name: separation(
                n, ((a[0], b[0]) for a, b in zip(group[::2], group[1::2], strict=True))
            )
            for pack in packs
            for name, group in pack.items()
            if pack.schema["groups"][name].get("paired")
        }


def structure(net):
    free = np.bitwise_count((net.state["branch"] >> 16) & 15)
    s = net.stats()
    c = net.state["contact"]
    stable = [
        int(np.bitwise_count(chunk & 0xFF0000).sum())
        for chunk in np.split(c, OFF[1:-1] * 100, axis=1)
    ]
    field = net.state["field"]
    joint, possible = field[41556:41568].reshape(6, 2).T
    distributions = {}
    for name, x in zip(
        SOURCES, np.split(net.state["plastic"], len(SOURCES)), strict=True
    ):
        masses = np.bitwise_count(x >> 16).sum(axis=(0, 1)).astype(float)
        fractions = masses / max(1, masses.sum())
        distributions[name] = dict(
            stable=int(masses.sum()),
            peak_share=round(float(fractions.max()), 4),
            effective_targets=round(1 / float(fractions @ fractions), 2)
            if masses.any()
            else 0,
        )
    return dict(
        distributions=distributions,
        coincidence=np.round(joint / np.maximum(1, possible), 4).tolist(),
        adaptation=np.bincount(
            np.bitwise_count(field[41568:107104] & 0xFF00), minlength=9
        ).tolist(),
        stable=stable,
        resources=np.bincount(free.ravel(), minlength=5).tolist(),
        active=s["plastic_active"],
        consolidated=s["plastic_stable"],
    )


def extend(index, expected):
    return extend_stream(lessons(index), expected, seed=4900 + index, interval=index)


def extend_course(name, index, expected, *, seed, rate):
    """Only two-field examples reach train(); the schedule is not a neural input."""
    return extend_stream(
        course(name, index), expected, seed=seed, interval=index, source=name, rate=rate
    )


def extend_stream(
    items, expected, *, seed, interval=None, source=None, rate=0.04, observer=None
):
    """One explicitly ordered stream of two-field demonstrations, any content."""
    if not expected:
        raise ValueError("Expected the digest of the current live model")

    def action(n, last):
        details = last.get("details") or {}
        if source is not None:
            previous = (
                details.get("interval") if details.get("course") == source else None
            )
            if previous is not None and interval != previous + 1:
                raise RuntimeError("Expected the next schedule in the current course")
        elif interval is not None and last["stage"] != 77 + interval:
            raise RuntimeError("Interval consumed or head changed")
        before = structure(n)
        main = n.state["contact"].copy() & 0xFFFF00

        def progress(completed, ticks):
            if observer and (completed % 64 == 0 or completed == len(items)):
                observer(completed, ticks)
            if completed % 256 == 0 or completed == len(items):
                print(
                    f"in memory: {completed}/{len(items)} lessons, ticks={ticks}",
                    flush=True,
                )

        count = train(n, items, noise=Noise(rate, seed), progress=progress)
        n.pulses([REST] * 96, readout=False)
        after = structure(n)
        delta = n.state["contact"] & 0xFFFF00
        print(
            "micro",
            before,
            after,
            dict(
                formed=int(np.count_nonzero((main == 0) & (delta != 0))),
                pruned=int(np.count_nonzero((main != 0) & (delta == 0))),
            ),
            flush=True,
        )
        return dict(
            course=source or "common",
            interval=interval,
            lessons=count,
            sha256=fingerprint(items),
            noise=rate,
            seed=seed,
        )

    return commit_instruction(action, expected=expected)


def evaluate(groups, **options):
    return {
        k: f"{v['hits']}/{v['trials']}"
        for k, v in probe(groups, **options)["scores"].items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="默认只测量；显式提交时按语料中的顺序训练"
    )
    parser.add_argument("--course", help="examples/training 下的课程名")
    parser.add_argument("--interval", type=int, help="从 0 开始的课程顺序编号")
    parser.add_argument("--expect", help="当前 live 的完整 SHA-256")
    parser.add_argument("--seed", type=int, help="训练噪声种子")
    parser.add_argument("--commit", action="store_true", help="不可撤销地推进唯一模型")
    parser.add_argument(
        "--ablate",
        choices=("all", "stable", *LESIONS),
    )
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--micro", action="store_true")
    args = parser.parse_args(argv)
    write_options = (args.course, args.interval, args.expect, args.seed)
    if args.commit or any(value is not None for value in write_options):
        if not (args.commit and all(value is not None for value in write_options)):
            parser.error(
                "训练需同时指定 --course、--interval、--expect、--seed 和 --commit"
            )
        if args.ablate or args.micro:
            parser.error("训练不能与只读测验参数混用")
        try:
            extend_course(
                args.course, args.interval, args.expect, seed=args.seed, rate=args.noise
            )
        except (ValueError, OSError, RuntimeError, TypeError) as exc:
            parser.error(str(exc))
        return
    result = probe(
        challenge() | transfer_questions(),
        rate=args.noise,
        ablate=args.ablate == "all",
        projection="stable" if args.ablate == "stable" else None,
        lesion=args.ablate if args.ablate in LESIONS else None,
    )
    print(
        json.dumps(
            dict(
                stage=result["stage"],
                scores={
                    k: (v["hits"], v["trials"]) for k, v in result["scores"].items()
                },
                paired=paired_scores(result),
            )
        )
    )
    if args.micro:
        print("unablated", activity_contrasts((challenge(), transfer_questions())))


if __name__ == "__main__":
    main()
