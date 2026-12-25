"""Shuffled, counterbalanced transfer probes. No access to a lineage writer."""

import argparse
import json
import random
from pathlib import Path

from .core import LESIONS, Network
from .scoring import paired
from .instruct import render, respond
from .microscopy import separation as compare_pairs
from .monitor import current
from .materials import (
    TRAIN,
    EVAL,
    fingerprint,
    panel,
    paired_examples,
    read_examples as read_examples,
)


def materials(
    seed=47731,
    *,
    suite=None,
    pairs=None,
    exclude=(),
    **aliases,
):
    selected = [key for key, flag in aliases.items() if flag]
    if suite is not None:
        selected.append(suite)
    if len(selected) + int(pairs is not None) > 1:
        raise ValueError("Choose one panel")
    if exclude and pairs is None:
        raise ValueError("--exclude requires --pairs")
    rng = random.Random(seed)
    if pairs is not None:
        panels = {"external": paired_examples(pairs)}
        review = set()
    else:
        panels = panel(selected[0] if selected else "default")
        if not all(m.get("paired") for m in panels.schema["groups"].values()):
            raise ValueError("This panel does not declare pairs")
        review = {k for k, m in panels.schema["groups"].items() if m.get("review")}
    excluded = {q for path in TRAIN.glob("*.jsonl") for q, _ in read_examples(path)}
    excluded.update(
        q
        for name in ("challenge", "questions")
        for group in panel(name).values()
        for q, _ in group
    )
    for file in exclude:
        excluded.update(q for q, _ in read_examples(file))
    for name, group in panels.items():
        if name not in review and any(q in excluded for q, _ in group):
            raise ValueError("Held-out instruction in course or fixed controls")
    order = [(k, i, q) for k, g in panels.items() for i, (q, _) in enumerate(g)]
    if len({q for _, _, q in order}) != len(order):
        raise ValueError("Repeated prompt in validation")
    if pairs is None and seed == 47731 and "order" in panels.schema:
        frozen = [(k, i, panels[k][i][0]) for k, i in panels.schema["order"]]
        if sorted(frozen) != sorted(order):
            raise ValueError("Invalid presentation order")
        order = frozen
    else:
        rng.shuffle(order)
    return panels, order


def measure(
    *,
    seed=47731,
    suite=None,
    lesion=None,
    pairs=None,
    exclude=(),
    separation=False,
    **aliases,
):
    panels, order = materials(
        seed,
        suite=suite,
        **aliases,
        pairs=pairs,
        exclude=exclude,
    )
    path, h = current()
    result = dict(
        stage=h["stage"],
        digest=h["sha256"],
        seed=seed,
        panel=fingerprint(panels),
        lesion=lesion,
        scores={},
    )
    pred = {}
    with Network(checkpoint=path, lesion=lesion) as n:
        result["kernel"] = n.kernel_hash
        for k, i, q in order:
            ended, out = respond(n, q)
            pred[k, i] = (ended, render(out))
        n.audit()
    if separation:
        # Do not let a preceding response or a repeat cue the behavioral test.
        # Present only the original prompts, from the same sealed checkpoint.
        with Network(checkpoint=path, lesion=lesion) as n:
            result["separation"] = {
                k: compare_pairs(
                    n, ((a[0], b[0]) for a, b in zip(g[::2], g[1::2], strict=True))
                )
                for k, g in panels.items()
            }
    for k, g in panels.items():
        result["scores"][k] = paired(g, [pred[k, i] for i in range(len(g))])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="打乱顺序的成对迁移测验；不写入模型")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--suite", help="语料目录中的成对测验名称")
    for file in sorted(EVAL.glob("*.json")):
        if "order" in json.loads(file.read_text()):
            group.add_argument(
                "--" + file.stem, dest="suite", action="store_const", const=file.stem
            )
    group.add_argument(
        "--pairs", type=Path, help="自定义成对测验 JSONL，每相邻两条答案须不同"
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="额外排除的训练 JSONL，可重复",
    )
    parser.add_argument(
        "--separation",
        action="store_true",
        help="另在独立内存状态测量同刺激漂移和异刺激差异",
    )
    parser.add_argument("--seed", type=int, default=47731)
    parser.add_argument(
        "--lesion",
        choices=tuple(LESIONS),
    )
    try:
        print(json.dumps(measure(**vars(parser.parse_args()))))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
