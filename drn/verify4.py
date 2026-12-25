"""Read-only DRN validation: batching parity and cross-engine parity/throughput."""

import argparse
import json
import statistics
import time

import numpy as np

from .atlas import PAUSE, QUIET
from .core import Network
from .corpus import DATA
from .lineage import HOME
from .monitor import now
from .stream import aligned_events, feed


def check(a, b, count):
    if a.time != b.time:
        raise AssertionError("clock")
    for key in (
        "contact",
        "branch",
        "soma",
        "episode",
        "context",
        "association",
        "instruction",
        "routing",
        "collateral",
        "bindings",
        "marks",
        "field",
        "plastic",
        "drive",
        "raster",
    ):
        x, y = a.state[key], b.state[key]
        if key == "raster":
            x, y = x[:count], y[:count]
        if not np.array_equal(x, y):
            idx = tuple(np.argwhere(x != y)[0])
            raise AssertionError((a.time, key, idx, x[idx], y[idx]))


def compare_batch(single, batched, events):
    rows = []
    for event in events:
        single.pulses([event], readout=False)
        rows.append(single.state["raster"][0].copy())
    batched.pulses(events, readout=False)
    check(single, batched, 0)
    np.testing.assert_array_equal(rows, batched.state["raster"][: len(events)])


def _live_stream(size):
    path = (HOME / "live").resolve()
    head = json.loads((path / "report.json").read_text())
    if not head["cursor"] or not 0 < size <= 131072:
        raise ValueError("Expected a forward English stream interval")
    with (DATA / "train.txt").open("rb") as f:
        f.seek(head["cursor"] - 1)
        prev = f.read(1)[0]
        data = f.read(size)
    if len(data) != size:
        raise ValueError("Not enough data")
    return path / "model.npz", head, prev, data


def verify_stream(size=8192):
    """Compare single-tick and batched execution of the same engine."""
    checkpoint, head, prev, data = _live_stream(size)
    events = list(
        aligned_events(data, prev if head["mode"] in ("stream", "base") else None)
    )
    with (
        Network(checkpoint=checkpoint) as a,
        Network(checkpoint=checkpoint) as b,
    ):
        for i in range(0, len(events), 256):
            compare_batch(a, b, events[i : i + 256])
        compare_batch(a, b, [(QUIET, False, i in (0, 7, 31)) for i in range(64)])
        a.audit()
        b.audit()
        result = dict(
            at=now(),
            stage=head["stage"],
            parent=head["sha256"],
            engine=b.engine,
            kernel=b.kernel_hash,
            chars=size,
            raster_ticks=len(events) + 64,
            state_checks=(len(events) + 255) // 256 + 1,
            comparison="single tick vs batch",
        )
        print(result)


def verify_engines():
    """Compare DRN-4.2 and DRN-4.3 on the same sealed snapshot."""
    checkpoint, head, prev, data = _live_stream(9216)
    events = []
    for c in data[:1024]:
        if prev == c:
            events.append((PAUSE, True, False))
        events.append((c - 32, True, False))
        prev = c
    events.extend((QUIET, False, i % 7 == 0) for i in range(32))
    with (
        Network(engine="DRN-4.2", checkpoint=checkpoint) as a,
        Network(engine="DRN-4.3", checkpoint=checkpoint) as b,
    ):
        for event in events:
            for net in (a, b):
                net.pulses([event], readout=False)
            check(a, b, 1)
        rates = {net.engine: [] for net in (a, b)}
        for i in range(1, 9):
            for net in (a, b) if i % 2 else (b, a):
                start = time.perf_counter()
                feed(net, data[i * 1024 : i * 1024 + 1024], data[i * 1024 - 1])
                rates[net.engine].append(round(1024 / (time.perf_counter() - start), 1))
            check(a, b, 256)
        a.audit()
        b.audit()
        print(
            dict(
                at=now(),
                parent=head["sha256"],
                stage=head["stage"],
                kernel=b.kernel_hash,
                exact_ticks=len(events),
                rates=rates,
                median={engine: statistics.median(v) for engine, v in rates.items()},
            )
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="在封存快照的内存副本上验证 DRN")
    commands = parser.add_subparsers(dest="mode")
    commands.add_parser("batch", help="验证同一引擎的逐拍与批处理一致性（默认）")
    commands.add_parser("engines", help="对比 DRN-4.2 与 DRN-4.3 的一致性和吞吐")
    if parser.parse_args(argv).mode == "engines":
        verify_engines()
    else:
        verify_stream(1024)


if __name__ == "__main__":
    main()
