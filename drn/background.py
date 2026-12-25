"""User LaunchAgent for one continuous, forward-only Metal lineage."""

import json
import os
import re
import shutil
import signal
import subprocess
import traceback

from .lineage import DATA, HOME, WriterBusy, advance, exclusive, load_head
from .monitor import LOG, now, write

STAGE = 131072
CHECKPOINT_SECONDS = 300
STOP = LOG / "PAUSE"
STATUS = LOG / "status.json"
WATERMARK = LOG / "watermark.json"
STOPPING = False


def stopping(*_):
    global STOPPING
    STOPPING = True


def guard(head, highest):
    if not head:
        raise RuntimeError("A sealed live model is required")
    if highest is None:
        return
    if (
        head["stage"] < highest["stage"]
        or head["cursor"] < highest["cursor"]
        or head["ticks"] < highest["ticks"]
    ):
        raise RuntimeError("Regression against high water mark")
    if head["stage"] == highest["stage"] and any(
        head[k] != highest[k] for k in ("sha256", "ticks", "cursor")
    ):
        raise RuntimeError("Fork detected")
    if head["stage"] > highest["stage"] and (
        head["stage"] != highest["stage"] + 1
        or head.get("parent") != highest["sha256"]
        or head["ticks"] <= highest["ticks"]
    ):
        raise RuntimeError("Not the direct successor of the high water mark")


def blocked():
    if STOPPING or STOP.exists():
        return "paused"
    if shutil.disk_usage(HOME).free < 12 * (1 << 30):
        return "low-space"
    power = subprocess.check_output(
        ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=6
    )
    percent = re.search(r"(\d+)%", power)
    if "Battery Power" in power and (not percent or int(percent[1]) <= 25):
        return "low-battery"
    return None


def status(state, **kw):
    write(
        STATUS,
        json.dumps(dict(at=now(), pid=os.getpid(), state=state, **kw), indent=2) + "\n",
    )


def pin(head):
    old = json.loads(WATERMARK.read_text()) if WATERMARK.exists() else None
    guard(head, old)
    write(
        WATERMARK,
        json.dumps({k: head[k] for k in ("stage", "ticks", "cursor", "sha256")}),
    )


def main():
    LOG.mkdir(exist_ok=True)
    os.environ["DRN_ENGINE"] = "DRN-4.3"
    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    limit = (DATA / "train.txt").stat().st_size
    with exclusive(LOG):
        while True:
            last = load_head(HOME)
            pin(last)
            stage = last["stage"]
            idle = blocked()
            if idle:
                status(idle, stage=stage)
                return
            if last["cursor"] >= limit:
                status("complete", stage=stage)
                return
            if last["mode"] == "ask":
                status("awaiting-feedback", stage=stage)
                return
            status("loading", stage=stage)

            def progress(net, pos, elapsed, stage=stage, last=last):
                status(
                    "training",
                    stage=stage,
                    device=net.device,
                    engine=net.engine,
                    committed=last["cursor"],
                    cursor=pos,
                    ticks=net.time,
                    chars_per_second=round((pos - last["cursor"]) / elapsed, 1),
                )
                return elapsed >= CHECKPOINT_SECONDS or blocked() is not None

            new = advance(size=STAGE, expected=last["sha256"], progress=progress)
            pin(new)
            status("committed", stage=new["stage"], cursor=new["cursor"])


if __name__ == "__main__":
    try:
        main()
    except WriterBusy:
        # A paused manual writer owns status and high-water updates.
        pass
    except Exception:
        status("error", detail=traceback.format_exc())
        raise
