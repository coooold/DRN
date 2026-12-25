"""One bounded, single-writer listening and natural demonstration session."""

import argparse
import json
import os
import random
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

from . import background as bg
from . import dashboard
from .clear_run import resources
from .core import Network
from .corpus import DATA, digest
from .english import REST
from .instruct import Noise, train
from .lineage import HOME, compatible_kernel, exclusive, load_head, publish
from .materials import TRAIN, read_examples
from .monitor import LOG, current, now
from .wiki import catalog, feed_passive, idle

BANK = TRAIN / "expanded.jsonl"
DURATION = 36000
CHARS = 2048
DEMOS = 64
SEED = 21877
RATE = 0.04
PORT = 8766
CHECKPOINT = 120


def lessons(rows, offset=0):
    """A fresh deterministic permutation per pass. Never wrap the prose."""
    if not rows or offset < 0:
        raise ValueError("Empty bank or negative offset")
    epoch, skip = divmod(offset, len(rows))
    while True:
        order = list(range(len(rows)))
        random.Random(SEED + epoch).shuffle(order)
        for i in order[skip:]:
            q, a = rows[i]
            yield {"instruction": q, "response": a}
        epoch += 1
        skip = 0


def cycle(net, block, stream, index):
    if len(block) != CHARS or index % DEMOS:
        raise ValueError("Incomplete mixed block")
    start = net.time
    done = feed_passive(net, block)
    if done != CHARS or net.time != start + 2 * done:
        raise RuntimeError("Passive exposure clock mismatch")
    count = train(
        net,
        [next(stream) for _ in range(DEMOS)],
        noise=Noise(RATE, SEED + index // DEMOS),
    )
    if count != DEMOS or net.time <= start + 2 * done:
        raise RuntimeError("Incomplete demonstration block")
    return net.time - start


def check(net, h):
    if (
        net.time != h["ticks"]
        or net.engine != h["engine"]
        or not compatible_kernel(h, net)
    ):
        raise RuntimeError("Unexpected starting network")
    net.audit()


def curve(h):
    return {
        "stage": h["stage"],
        "current": h["validation"]["correct"] / h["validation"]["chars"],
        "trusted": h.get("trusted_compartments", 0),
        "tuned": h.get("tuned_inputs", 0),
        "daughter": h["daughter_stable"],
        "vm": h["sensory_motor_stable"],
        "mv": h["motor_sensory_stable"],
    }


def resume_state(h, bank_hash, size):
    d = h.get("details") or {}
    if h["mode"] != "mixed" or any(
        d.get(k) != v
        for k, v in {
            "course_sha256": bank_hash,
            "bank": size,
            "seed": SEED,
            "noise": RATE,
            "chunk_chars": CHARS,
            "chunk_demos": DEMOS,
        }.items()
    ):
        raise RuntimeError("Incompatible mixed course")
    if (
        d["demonstrations"] % DEMOS
        or d["heard"] != d["demonstrations"] // DEMOS * CHARS
        or d["origin"] + d["heard"] != h["cursor"]
        or d["from_stage"] >= h["stage"]
    ):
        raise RuntimeError("Inconsistent mixed offsets")
    return d


def run(h, rows, bank_hash, resume=False, observe=False, *, duration=DURATION, course=None):
    start = time.time()
    saved = resume_state(h, bank_hash, len(rows)) if resume else {}
    if course is not None and course.offset:
        # New wall-clock budget, never rewind the deterministic input stream.
        saved = {key: h["details"][key] for key in ("origin", "from_stage", "demonstrations")}
    deadline = (
        datetime.fromisoformat(saved["until"]).timestamp()
        if resume
        else start + duration
    )
    end = datetime.fromtimestamp(deadline).astimezone().isoformat(timespec="seconds")
    began = saved.get("started", now())
    origin = saved.get("origin", h["cursor"])
    base = saved.get("from_stage", h["stage"])
    session_stage = h["stage"]
    records = [curve(h)]
    count = saved.get("demonstrations", 0)
    stream = lessons(rows, count) if course is None else course.stream(count)
    pos = h["cursor"]
    corpus = DATA / "train.txt"
    reference = corpus.stat()
    with (DATA / "validation.txt").open("rb") as f:
        validation = f.read(2048)

    observations = []
    baseline = None

    def progress(phase="混合训练"):
        info = {
            "stage": h["stage"],
            "phase": phase,
            "from_stage": base,
            "started": began,
            "until": end,
            "cursor": pos,
            "committed": h["cursor"],
            "heard": pos - origin,
            "demonstrations": count,
            "bank": len(rows),
            "elapsed": round(time.time() - start),
        }
        bg.status("mixed", **info)
        dashboard.update({**info, "curve": records, "observations": observations})

    def finished():
        return bg.STOPPING or time.time() >= deadline or time.monotonic() >= limit

    def sample():
        from .growth import measure

        nonlocal baseline
        resources()
        progress("只读测验")
        result, baseline = measure(h, baseline)
        observations.append(result)
        progress()

    limit = time.monotonic() + min(duration, deadline - start)
    progress()
    next_sample = start + 900  # one early read before hourly checks
    if observe and not finished():
        sample()
    with corpus.open("rb") as f:
        f.seek(pos)
        while not finished():
            with exclusive(HOME):
                if load_head(HOME) != h or len(list(HOME.glob("stage-*"))) != 1:
                    raise RuntimeError("Live changed during session")
                if (
                    digest(BANK) != bank_hash
                    or corpus.stat().st_mtime_ns != reference.st_mtime_ns
                    or not os.path.samestat(reference, corpus.stat())
                ):
                    raise RuntimeError("Training material changed")
                with Network(checkpoint=HOME / "live/model.npz") as n:
                    check(n, h)
                    t = time.monotonic()
                    reason = None
                    for _ in range(16):
                        if finished() or time.monotonic() - t >= CHECKPOINT:
                            break
                        try:
                            if not bg.STOP.is_file():
                                raise RuntimeError("Background pause removed")
                            resources()
                        except RuntimeError as exc:
                            reason = str(exc)
                            break
                        block = f.read(CHARS)
                        if len(block) != CHARS:
                            reason = "insufficient-prose"
                            break
                        cycle(n, block, stream, count)
                        count += DEMOS
                        pos += CHARS
                        progress()
                        if course is not None and count in course.points and not finished():
                            progress("只读测验")
                            course.measure(n, count)
                            progress()
                        if course is not None and count == len(rows):
                            reason = "course exhausted"
                            break
                    if pos != h["cursor"]:
                        n.pulses([REST] * 96, readout=False)
                        details = {
                            "from_stage": base,
                            "origin": origin,
                            "started": began,
                            "until": end,
                            "heard": pos - origin,
                            "demonstrations": count,
                            "bank": len(rows),
                            "course_sha256": bank_hash,
                            "seed": SEED,
                            "noise": RATE,
                            "chunk_chars": CHARS,
                            "chunk_demos": DEMOS,
                        }
                        if course is not None:
                            details["ordered_course"] = course.identity
                            details["session_from_stage"] = session_stage
                            details["session_offset"] = course.offset
                        h = publish(
                            HOME,
                            n,
                            h,
                            pos,
                            "mixed",
                            time.monotonic() - t,
                            h["corpus"],
                            validation,
                            details=details,
                        )
                        bg.pin(h)
                        records.append(curve(h))
                        print("CURVE", json.dumps(dict(stage=h["stage"], demos=count,
                              elapsed=round(time.time()-start), validation=h["validation"]["correct"],
                              chars=h["validation"]["chars"])), flush=True)
                        progress()
                    if reason:
                        return reason
            if (
                observe
                and not finished()
                and time.time() >= next_sample
                and deadline - time.time() > 300
            ):
                sample()
                next_sample += 3600
    if observe and not bg.STOPPING:
        if not observations or observations[-1]["stage"] != h["stage"]:
            sample()
        progress("已完成")
    return "stopped" if bg.STOPPING else "completed"


def main(course=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect", required=True)
    parser.add_argument("--materials", required=True)
    parser.add_argument("--commit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--minutes", type=int, choices=range(1, 601), metavar="1..600")
    args = parser.parse_args()
    if args.resume and args.minutes:
        parser.error("resume keeps the original deadline")
    if course is not None and (args.resume or args.observe):
        parser.error("ordered course requires a new session and its own frozen samples")
    duration = 60 * args.minutes if args.minutes else DURATION
    with exclusive(LOG):
        path, h = current()
        if h["sha256"] != args.expect or len(list(HOME.glob("stage-*"))) != 1:
            raise RuntimeError("Unexpected live parent")
        idle(h)
        if (
            catalog()["splits"]["train"]["sha256"] != h["corpus"]
            or digest(BANK) != args.materials
        ):
            raise RuntimeError("Corpus mismatch")
        rows = list(read_examples(BANK))
        if not rows or len(rows) != len(dict(rows)) or digest(BANK) != args.materials:
            raise ValueError("Duplicate or changed demonstrations")
        if course is not None:
            course.prepare(rows)
            rows = course.rows
        offset = 0
        if course is not None and (h.get("details") or {}).get("ordered_course"):
            prev = resume_state(h, args.materials, len(rows))
            if prev["ordered_course"] != course.identity:
                raise RuntimeError("Ordered course fingerprint changed")
            offset = prev["demonstrations"]
            if not 0 < offset < len(rows):
                raise RuntimeError("No remaining ordered demonstrations")
            course.continue_at(offset)
        if args.resume:
            if (h.get("details") or {}).get("ordered_course"):
                raise RuntimeError("Cannot shuffle an ordered course on resume")
            saved = resume_state(h, args.materials, len(rows))
            if datetime.fromisoformat(saved["until"]).timestamp() <= time.time():
                raise RuntimeError("Original deadline already passed")
            offset = saved["demonstrations"]
        with Network(checkpoint=path) as n:
            check(n, h)
            if args.commit and course is not None and offset:
                course.measure(n, offset)
            if not args.commit:
                with (DATA / "train.txt").open("rb") as f:
                    f.seek(h["cursor"])
                    print(
                        "dry run ticks:",
                        cycle(n, f.read(CHARS), lessons(rows, offset) if course is None else course.stream(offset), offset),
                    )
                n.audit()
                return
        signal.signal(signal.SIGTERM, bg.stopping)
        signal.signal(signal.SIGINT, bg.stopping)
        dashboard.start(PORT, Path(__file__).with_suffix(".html"))
        reason = "interrupted"
        awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        try:
            reason = run(h, rows, args.materials, args.resume, args.observe,
                         duration=duration, course=course)
            if course is not None and reason == "completed":
                path, final = current()
                if final["stage"] != h["stage"]:
                    count = final["details"]["demonstrations"]
                    if count not in course.points or count != course.last:
                        with Network(checkpoint=path) as n:
                            check(n, final)
                            course.measure(n, count)
        finally:
            awake.terminate()
            awake.wait(timeout=5)
            last = load_head(HOME)
            if last["stage"] == json.loads(bg.WATERMARK.read_text())["stage"]:
                bg.status("paused", stage=last["stage"], mixed=reason)

    # The finished page is memory-only; release both locks and the power assertion first.
    if args.observe and reason == "completed":
        while not bg.STOPPING:
            time.sleep(2)


if __name__ == "__main__":
    main()
