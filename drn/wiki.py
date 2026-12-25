"""Forward WikiText input. CPU prepares immutable frames, Metal owns neural time."""

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError

import numpy as np

from . import background as bg
from .atlas import QUIET
from .corpus import DATA, FILES, digest
from .lineage import HOME, advance, exclusive, load_head, require_paused
from .listening import _validate

# One block of lookahead. Dispatch boundaries match listen(batch=128).
BLOCK = 4096


def catalog():
    manifest = json.loads((DATA / "manifest.json").read_text())
    if manifest["raw"] != FILES:
        raise ValueError("Unexpected WikiText source")
    for k, h in FILES.items():
        if digest(DATA / "raw" / (k + ".parquet")) != h:
            raise ValueError(f"Raw checksum mismatch: {k}")
    for split in ("train", "validation", "test"):
        f = DATA / (split + ".txt")
        meta = manifest["splits"][split]
        if f.stat().st_size != meta["bytes"] or digest(f) != meta["sha256"]:
            raise ValueError(f"Invalid split: {split}")
    return manifest


def _encode(data, seed, tick):
    # Same uint4 ABI, random keys, channels and local raster offsets as
    # Network.pulses. No token-dependent padding, imitation or reward.
    if not 0 < len(data) <= BLOCK:
        raise ValueError("Invalid input block")
    _validate(data)
    index = np.arange(2 * len(data), dtype=np.uint32)
    cmd = np.zeros((len(index), 4), np.uint32)
    cmd[:, 0] = (index + ((tick + 1) & 0xFFFFFFFF)) * np.uint32(0x9E3779B9) + (
        seed & 0xFFFFFFFF
    )
    cmd[::2, 2] = QUIET
    cmd[1::2, 2] = np.frombuffer(data, np.uint8) - 32
    cmd[:, 3] = index % 256
    return cmd


def feed_passive(net, data, *, progress=None):
    """Single owner dispatch. Never prefetch state or advance the next clock."""
    _validate(data)
    if not net.handle or net.lesion:
        raise RuntimeError("Expected an open, unablated network")
    start = net.time

    def submit(pool, pos):
        return pool.submit(_encode, data[pos : pos + BLOCK], net.seed, start + 2 * pos)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="wiki-encode") as pool:
        future = submit(pool, 0)
        for pos in range(0, len(data), BLOCK):
            cmd = future.result()
            if pos + BLOCK < len(data):
                future = submit(pool, pos + BLOCK)
            for j in range(0, len(cmd), 256):
                part = cmd[j : j + 256]
                if net.time != start + 2 * pos + j:
                    raise RuntimeError("Concurrent clock change")
                if net.lib.advance(net.handle, part.ctypes.data, len(part)):
                    raise RuntimeError(net.lib.reason().decode())
                net.time += len(part)
                done = (net.time - start) // 2
                if (
                    progress
                    and (done % 1024 == 0 or done == len(data))
                    and progress(done)
                ):
                    return done
    return len(data)


def idle(head):
    # Clear holds the writer lock only inside a batch; its dashboard also
    # identifies inter-batch validation. Never infer idle from PAUSE alone.
    require_paused(head, bg)
    status = json.loads(bg.STATUS.read_text())
    if status["stage"] != head["stage"]:
        raise RuntimeError("Unsealed stage")
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765/api", timeout=2) as r:
            state = json.load(r)["state"]
    except URLError as e:
        if not isinstance(e.reason, ConnectionRefusedError):
            raise
    else:
        if state not in ("全部完成", "只读测验完成"):
            raise RuntimeError("Another course is active")
    from .clear_run import ready

    ready(head)


def commit(n, expected):
    if not expected or not 0 < n <= bg.STAGE:
        raise ValueError("Specify a bounded input and the current SHA-256")
    with exclusive(bg.LOG):
        last = load_head(HOME)
        idle(last)
        if last["sha256"] != expected:
            raise RuntimeError("Live changed")
        bg.pin(last)
        head = advance(
            size=n,
            expected=expected,
            passive=True,
            progress=lambda net, pos, elapsed: elapsed >= bg.CHECKPOINT_SECONDS,
        )
        bg.pin(head)
        bg.status("paused", stage=head["stage"])
        return head


def main():
    p = argparse.ArgumentParser(description="WikiText 旁听：默认仅校验语料")
    p.add_argument("--commit", action="store_true")
    p.add_argument("--expect")
    p.add_argument("--chars", type=int)
    a = p.parse_args()
    if a.commit:
        if not a.expect or not a.chars:
            p.error("写入须显式指定 --expect 和 --chars")
        commit(a.chars, a.expect)
    elif a.expect is not None or a.chars is not None:
        p.error("未指定 --commit")
    else:
        print(json.dumps(catalog(), indent=2))


if __name__ == "__main__":
    main()
