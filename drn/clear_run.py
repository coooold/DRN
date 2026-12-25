"""Forward-only clear experiment; HTTP exposes measurements, never commands."""

import argparse
import json
import re
import shutil
import subprocess
import time

from . import dashboard
from .core import Network
from .corpus import digest
from .development import extend_stream, structure
from .lineage import HOME
from .materials import course, fingerprint, panel
from .microscopy import separation
from .monitor import LOG, current
from .transfer import probe

BASE = 104
SEEDS = (90277, 31807)


def check(h, kernel):
    p, live = current()
    if h != live or digest(p) != h["sha256"] or len(list(HOME.glob("stage-*"))) != 1:
        raise RuntimeError("Live changed")
    mark = json.loads((LOG / "watermark.json").read_text())
    if not all(h[k] == v for k, v in mark.items()):
        raise RuntimeError("Watermark mismatch")
    with Network(checkpoint=p) as net:
        net.audit()
        if net.time != h["ticks"] or net.kernel_hash != kernel or kernel != h["kernel"]:
            raise RuntimeError("Clock/kernel changed")
        return structure(net)


def ready(h):
    status = json.loads((LOG / "status.json").read_text())
    if not (
        (LOG / "PAUSE").is_file()
        and status["state"] == "paused"
        and status["stage"] == h["stage"]
    ):
        raise RuntimeError("Background is not paused")
    resources()


def resources():
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True, timeout=6)
    pc = re.search(r"(\d+)%", power)
    if shutil.disk_usage(HOME).free < 12 * 2**30 or (
        "Battery Power" in power and (not pc or int(pc[1]) <= 28)
    ):
        raise RuntimeError("Low power or disk")


def summary(pack, scores):
    def percent(names, paired=False):
        hits = sum(
            x[k]["pair_hits" if paired else "hits"] for x in scores for k in names
        )
        n = sum(len(pack[k]) for k in names) * len(scores)
        return round(100 * hits / (n // 2 if paired else n), 3)

    review = [k for k, m in pack.schema["groups"].items() if m["review"]]
    held = [k for k in pack if k not in review]

    def pairs(keys):
        return percent(
            [k for k in keys if pack.schema["groups"][k].get("paired")], True
        )

    return dict(
        overall=percent(pack),
        review=percent(review),
        held=percent(held),
        pairs=pairs(held),
        seen_pairs=pairs(review),
        binding=percent(["color_binding", "place_binding"]),
        novel=percent(["new_material", "repeat_material"]),
        **{k: percent([k]) for k in pack},
    )


def controls(*, scaling):
    yield "noise", "4% 噪声测验", {"rate": 0.04}
    if scaling:
        yield "ablate", "同权重只读消融", {"lesion": "scaling"}


def measure(d, h, pack, kernel, *, scaling=True):
    s = h["stage"]

    def test(label, seed, **kw):
        d.update(state=label)
        dashboard.update(d)
        r = probe(pack, shuffle_seed=seed, noise_seed=1311, **kw)
        if r["sha256"] != h["sha256"] or (
            not kw.get("lesion") and r["kernel"] != kernel
        ):
            raise RuntimeError("Probe changed")
        print(s, label, [x["hits"] for x in r["scores"].values()], flush=True)
        return r["scores"]

    st = check(h, kernel)
    results = [
        test("乱序测验 " + str(i + 1) + "/2", seed) for i, seed in enumerate(SEEDS)
    ]
    row = summary(pack, results)
    row["orders"] = [summary(pack, [x])["overall"] for x in results]
    row["s"] = s
    row["stable"] = st["consolidated"]
    row["peak"] = 100 * st["distributions"]["persistent"]["peak_share"]
    row["resources"] = st["resources"]
    row["targets"] = {k: v["effective_targets"] for k, v in st["distributions"].items()}
    row["clean"] = row["orders"][0]
    d["rows"].append(row)
    for name, label, kwargs in controls(scaling=scaling):
        m = summary(pack, [test(label, SEEDS[0], **kwargs)])
        row[name] = m["overall"]
        row[name + "_held"] = m["held"]
    d.update(state="微观观察")
    dashboard.update(d)
    with Network(checkpoint=current()[0]) as n:
        for name in ("review_completion", "new_material"):
            a = pack[name][:32]
            r = separation(
                n, [(x[0], y[0]) for x, y in zip(a[::2], a[1::2], strict=True)]
            )
            row[name + "_contrast"] = {
                k: round(v["contrast_targets"] - v["repeat_targets"], 4)
                for k, v in r.items()
            }
        n.audit()
    print("MEASURED", json.dumps(row), flush=True)
    dashboard.update(d)


def resume_index(h, plans):
    index = h["stage"] - BASE
    if not 0 < index < len(plans):
        raise RuntimeError("Not an incomplete Clear course")
    old = plans[index - 1]
    details = h.get("details") or {}
    if not (
        h.get("mode") == "instruct"
        and details.get("course") == "clear"
        and details.get("interval") == index - 1
        and details.get("sha256") == fingerprint(old)
        and details.get("seed") == 7700 + index - 1
        and details.get("noise") == 0.04
        and details.get("lessons") == len(old)
    ):
        raise RuntimeError("Course progress mismatch")
    return index


def run(d, expected, *, resume=False):
    _, h = current()
    kernel = h["kernel"]
    pack = panel("clear")
    if expected is not None and (
        h["sha256"] != expected or (not resume and h["stage"] != BASE)
    ):
        raise RuntimeError("Requires the confirmed pre-course head")
    plans = [course("clear", i) for i in range(4)]
    start_index = resume_index(h, plans) if resume else 0
    d.update(
        committed=sum(map(len, plans[:start_index])),
        stage=h["stage"],
        total=sum(map(len, plans)),
        batch=len(plans[start_index]),
        count=0,
        round=start_index,
    )
    measure(d, h, pack, kernel, scaling=not resume)
    if expected is None:
        d.update(state="只读测验完成")
        return
    for i, items in enumerate(plans[start_index:], start_index):
        check(h, kernel)
        ready(h)
        d.update(state="训练中", round=i + 1, batch=len(items), count=0, speed=0)
        dashboard.update(d)
        start = time.monotonic()

        def progress(count, ticks, start=start):
            d.update(
                count=count,
                ticks=ticks,
                speed=round(count / (time.monotonic() - start), 2),
            )
            dashboard.update(d)

        out = extend_stream(
            items,
            h["sha256"],
            interval=i,
            source="clear",
            rate=0.04,
            seed=7600 + 100 + i,
            observer=progress,
        )
        if (
            out["parent"] != h["sha256"]
            or out["stage"] != h["stage"] + 1
            or out["details"]["sha256"] != fingerprint(items)
        ):
            raise RuntimeError("Unexpected publication")
        h = out
        d.update(
            stage=h["stage"], committed=d["committed"] + len(items), count=0, speed=0
        )
        measure(d, h, pack, kernel, scaling=i + 1 == len(plans))
    check(h, kernel)
    d.update(state="全部完成")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect")
    parser.add_argument("--commit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and not args.commit:
        parser.error("--resume requires --commit and --expect")
    if args.commit != bool(args.expect) or args.expect == "":
        parser.error("Specify both --commit and --expect for training")
    d = {"rows": [], "committed": 0, "state": "校验中"}
    dashboard.update(d)
    worker = dashboard.start()
    try:
        run(d, args.expect, resume=args.resume)
    except Exception as err:
        d.update(state="已停止：" + type(err).__name__)
        dashboard.update(d)
        raise
    dashboard.update(d)
    print("FINISHED", d["stage"], flush=True)
    worker.join()


if __name__ == "__main__":
    main()
