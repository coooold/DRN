"""Single-writer DRN lineage. No restore/best checkpoint command."""

import fcntl
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .atlas import WIDTH
from .core import CHECKPOINT_VERSION, Network
from .corpus import DATA, ROOT, digest
from .stream import PROTOCOL, feed, probe_stream

HOME = ROOT / "evolution"
BASE_CHARS = 65536

# Audited append-only field extension. Never permit an arbitrary shader change
# or an engine switch during unattended sensory exposure.
V18_UPGRADE = (
    "feaf5af4e52d63550e79ee382feb245b94e04d47e5bc4e11ab5f30ea188912a6",
    "0a2f300d19ce778c3d242dcf5ce234d80d53f0913ae856947d179babd7956563",
)


V19_UPGRADE = (
    V18_UPGRADE[1],
    "d0ea719690b12da213913082b6f354a69d05916e71da4cb1095d8d870754190e",
)


V20_UPGRADE = (
    V19_UPGRADE[1],
    "3c3852c46fea716d7e8644da32035a1c5836907c434949cbef3d04c3e74418c6",
)


V21_UPGRADE = (
    V20_UPGRADE[1],
    "0300758b560138a2255f8d47685529c19332ad3a2496977b1a8e792bc8f59e74",
)


V22_UPGRADE = (
    V21_UPGRADE[1],
    "c566862a4ae0fc7bd10c61ade86201c7875e41041caba7b9c636b078cdb1230a",
)


V23_UPGRADE = (
    V22_UPGRADE[1],
    "09110dd8a8338daebf3287e5a42165270e4b87adcc1410211d2ffb3d473a72cb",
)


V24_UPGRADE = (
    V23_UPGRADE[1],
    "a5c76cd646f34776c130e555cc540a2d73c29751d906bc4563d304c9c2624857",
)


V25_UPGRADE = (
    V24_UPGRADE[1],
    "30de0f6fa038c231aebc73f5216288538ec7f2ebb355aa7cfc01f1ca4f2f42de",
)


V26_UPGRADE = (
    V25_UPGRADE[1],
    "85f1859ee5cef51077f2c0fe4174941f27fea21115b5e2a66227e560bfc4e65c",
)


# v24 -> v25 storage: keep the seal's membrane and learned terminals.
V27_UPGRADE = (
    V26_UPGRADE[1],
    "fa3f72aad39f857156320180e38b01f48ac109ca39a9c38b4a91f2a0fc5f1e48",
)


# Scatter both axes of v25's symmetric tiles; no learned entry is dropped.
V28_UPGRADE = (
    V27_UPGRADE[1],
    "783aa28d71bf5e606f4d2af169cbd4c9706bee4dd78863998d0a46fad1619389",
)


def compatible_kernel(last, net):
    return net.engine == last["engine"] and (
        net.kernel_hash == last["kernel"]
        or (
            last.get("checkpoint_version") == 25
            and (last["kernel"], net.kernel_hash) == V28_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 24
            and (last["kernel"], net.kernel_hash) == V27_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 23
            and (last["kernel"], net.kernel_hash) == V26_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 22
            and (last["kernel"], net.kernel_hash) == V25_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 21
            and (last["kernel"], net.kernel_hash) == V24_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 20
            and (last["kernel"], net.kernel_hash) == V23_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 20
            and (last["kernel"], net.kernel_hash) == V22_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 20
            and (last["kernel"], net.kernel_hash) == V21_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 19
            and (last["kernel"], net.kernel_hash) == V20_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 18
            and (last["kernel"], net.kernel_hash) == V19_UPGRADE
        )
        or (
            last.get("checkpoint_version") == 17
            and (last["kernel"], net.kernel_hash) == V18_UPGRADE
        )
    )


class WriterBusy(RuntimeError):
    """Another process owns the advisory lock."""


@contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise WriterBusy("A writer is already advancing this lineage") from e
        yield


def load_head(root):
    dirs = sorted(root.glob("stage-*"))
    link = root / "live"
    if not dirs:
        if any(os.path.lexists(root / x) for x in ("live", "base")) or (
            root == HOME and (ROOT / "research/watermark.json").exists()
        ):
            raise RuntimeError("Missing lineage; refusing to initialize")
        return None
    last = None
    for path in dirs:
        i = int(path.name.removeprefix("stage-"))
        if path.is_symlink() or (path / "report.json").is_symlink():
            raise RuntimeError("Unexpected symlink in checkpoint chain")
        r = json.loads((path / "report.json").read_text())
        if (
            path.name != f"stage-{i:08d}"
            or r["stage"] != i
            or (last and (i != last["stage"] + 1 or r["parent"] != last["sha256"]))
            or (i == 0) != (r["parent"] is None)
            or r["ticks"] <= (last["ticks"] if last else 0)
            or r["cursor"] < (last["cursor"] if last else 0)
        ):
            raise RuntimeError("Broken checkpoint chain")
        last = r
    if not link.is_symlink() or os.readlink(link) != dirs[-1].name:
        raise RuntimeError("Head mismatch; never roll back automatically")
    if (link / "model.npz").is_symlink() or digest(link / "model.npz") != last[
        "sha256"
    ]:
        raise RuntimeError("Live checkpoint digest mismatch")
    if root == HOME:
        from .background import WATERMARK, guard

        if WATERMARK.exists():
            guard(last, json.loads(WATERMARK.read_text()))
    return last


def _retire(root, head):
    """Writer lock required. Only known files from authenticated stages are eligible."""
    if not head or load_head(root) != head:
        raise RuntimeError("Refusing to retire against a stale head")
    live = root / "live/model.npz"
    with Network(checkpoint=live) as check:
        if check.time != head["ticks"]:
            raise RuntimeError("Published clock mismatch")
        check.audit()

    base = root / "base"
    if os.path.lexists(base) and (
        not base.is_symlink() or os.readlink(base) != "stage-00000000"
    ):
        raise RuntimeError("Unexpected legacy base link")
    folders = sorted(root.glob("stage-*"))[:-1]
    retired = sorted(root.glob(".retired-stage-*"))
    # TemporaryDirectory normally handles this. After a killed writer,
    # only its exact staging layout can be removed under the same lock.
    pending = list(root.glob(".pending-*"))
    for folder in pending:
        if (
            folder.is_symlink()
            or not folder.is_dir()
            or not re.fullmatch(r"\.pending-[a-z0-9_]{8}", folder.name)
            or any(
                f.name not in {"model.npz.tmp", "model.npz", "report.json", "report.md"}
                or f.is_symlink()
                or not f.is_file()
                for f in folder.iterdir()
            )
        ):
            raise RuntimeError(f"Unexpected staging layout: {folder}")
    for folder in folders + retired:
        if folder.is_symlink() or not folder.is_dir():
            raise RuntimeError("Unexpected stage link")
        if folder in retired:
            suffix = folder.name.removeprefix(".retired-stage-")
            if not (
                len(suffix) == 8 and suffix.isdecimal() and int(suffix) < head["stage"]
            ):
                raise RuntimeError("Invalid retired stage")
        for f in folder.iterdir():
            if (
                f.name not in {"model.npz", "report.json", "report.md"}
                or f.is_symlink()
                or not f.is_file()
            ):
                raise RuntimeError(f"Unexpected file in retired stage: {f}")
        model = folder / "model.npz"
        if model.exists() and (
            model.samefile(live)
            or digest(model)
            != json.loads((folder / "report.json").read_text())["sha256"]
        ):
            raise RuntimeError(f"Unverified checkpoint: {folder}")
    if root == HOME:
        from .background import pin

        pin(head)
    base.unlink(missing_ok=True)
    # A crash after a rename cannot leave a half-deleted stage in the chain.
    for folder in folders:
        dest = root / (".retired-" + folder.name)
        folder.rename(dest)
        retired.append(dest)
    for folder in retired:
        for name in ("model.npz", "report.md", "report.json"):
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()
    for folder in pending:
        for f in folder.iterdir():
            f.unlink()
        folder.rmdir()
    return {"retired": len(retired), "pending": len(pending)}


def cleanup():
    """Idempotent migration/retry of the single-checkpoint policy."""
    from . import background as bg

    with exclusive(bg.LOG), exclusive(HOME):
        head = load_head(HOME)
        require_paused(head, bg)
        return _retire(HOME, head)


def require_paused(head, bg):
    if not bg.STOP.is_file() or json.loads(bg.STATUS.read_text())["state"] != "paused":
        raise RuntimeError("Pause background training and wait for commit first")
    if head is None or head["mode"] == "ask":
        raise RuntimeError("Expected a committed head without pending feedback")


def commit_instruction(action, *, expected=None):
    """Append exactly one natural-language batch, never a selectable fork."""
    from . import background as bg

    with exclusive(bg.LOG):
        head = load_head(HOME)
        require_paused(head, bg)
        bg.pin(head)
        new = advance(extra=("instruct", action), expected=expected or head["sha256"])
        bg.pin(new)
        bg.status("paused", stage=new["stage"])
        return new


def publish(
    root,
    net,
    last,
    cursor,
    mode,
    elapsed,
    manifest,
    validation,
    *,
    details=None,
    expected_digest=None,
):
    if load_head(root) != last:
        raise RuntimeError("Publish requires the current head")
    if last and not compatible_kernel(last, net):
        raise RuntimeError("Unverified kernel or engine transition")
    net.audit()
    i = 0 if last is None else last["stage"] + 1
    if net.time <= (last["ticks"] if last else 0) or cursor < (
        last["cursor"] if last else 0
    ):
        raise RuntimeError("Non-forward update")
    name = f"stage-{i:08d}"
    with tempfile.TemporaryDirectory(dir=root, prefix=".pending-") as tmp:
        tmp = Path(tmp)
        file = tmp / "model.npz"
        net.save(file)
        if expected_digest is not None and digest(file) != expected_digest:
            raise RuntimeError("Unexpected model digest before commit")
        with Network(checkpoint=file) as probe:
            metrics = probe_stream(probe, validation, measure=True)
        r = dict(
            stage=i,
            mechanism="compact-rise-28",
            compact_width=WIDTH,
            checkpoint_version=CHECKPOINT_VERSION,
            protocol={
                "instruct": "natural-instruct",
                "listen": "sensory-only-rest1-v1",
                "mixed": "sensory-only-rest1+natural-instruct-v1",
            }.get(mode, PROTOCOL),
            kernel=net.kernel_hash,
            engine=net.engine,
            bridge=digest(ROOT / "drn/bridge.mm"),
            chars_per_second=round(
                (cursor - (last["cursor"] if last else 0)) / elapsed, 1
            )
            if elapsed and mode in ("base", "stream", "listen")
            else None,
            parent=last["sha256"] if last else None,
            sha256=digest(file),
            cursor=cursor,
            corpus=manifest,
            mode=mode,
            seconds=round(elapsed, 3),
            validation=metrics,
            details=details,
            **net.stats(),
        )
        (tmp / "report.json").write_text(json.dumps(r, indent=2) + "\n")
        for p in tmp.iterdir():
            with p.open("rb") as f:
                os.fsync(f.fileno())
            p.chmod(0o444)
        os.rename(tmp, root / name)
    (root / ".next").symlink_to(name)
    os.replace(root / ".next", root / "live")
    # A new file is durable and readable before its predecessor is removed.
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _retire(root, r)
    print(f"stage={i} ticks={net.time} sha256={r['sha256']}", flush=True)
    return r


def advance(
    stages=1, size=32768, extra=None, *, progress=None, expected=None, passive=False
):
    if stages < 1 or size < 1:
        raise ValueError("Positive stages and size required")
    if passive:
        if not expected or extra is not None or stages != 1 or size > 131072:
            raise ValueError(
                "Listening requires one bounded stage and a verified parent"
            )
        from .wiki import feed_passive
    with exclusive(HOME):
        last = load_head(HOME)
        if expected is not None and (not last or last["sha256"] != expected):
            raise RuntimeError("Live head changed before acquiring the writer lock")
        if last and last["mode"] == "ask" and (not extra or extra[0] != "feedback"):
            raise RuntimeError("Pending feedback; cannot overwrite the only ask state")
        if not last and extra:
            raise RuntimeError("Initialize with train before online learning")
        info = json.loads((DATA / "manifest.json").read_text())["splits"]
        corpus = info["train"]["sha256"]
        if last and last["corpus"] != corpus:
            raise RuntimeError("Corpus changed")
        for split in ("train", "validation"):
            if digest(DATA / (split + ".txt")) != info[split]["sha256"]:
                raise RuntimeError("Invalid corpus checksum")
        valid = (DATA / "validation.txt").read_bytes()[:2048]
        pos = last["cursor"] if last else 0
        with (
            Network(checkpoint=HOME / "live/model.npz" if last else None) as n,
            open(DATA / "train.txt", "rb") as f,
        ):
            if last and n.time != last["ticks"]:
                raise RuntimeError("Clock mismatch")
            if passive and not compatible_kernel(last, n):
                raise RuntimeError(
                    "Listening must preserve the current engine and kernel"
                )
            for _ in range(stages):
                t = time.monotonic()
                if extra:
                    mode, action = extra
                    details = action(n, last)
                else:
                    mode = "base" if not last else "stream"
                    amount = BASE_CHARS if not last else size
                    f.seek(max(pos - 1, 0))
                    prev = (
                        f.read(1)[0]
                        if pos and last["mode"] in ("base", "stream")
                        else None
                    )
                    f.seek(pos)
                    data = f.read(amount)
                    if not data:
                        raise EOFError("Corpus consumed; no automatic rewind")

                    def report(count, pos=pos, t=t):
                        if progress is not None:
                            return progress(n, pos + count, time.monotonic() - t)
                        print(f"cursor={pos + count} ticks={n.time}", flush=True)
                        return False

                    if passive:
                        mode = "listen"
                        pos += feed_passive(n, data, progress=report)
                    else:
                        pos += feed(n, data, prev, progress=report)
                last = publish(
                    HOME,
                    n,
                    last,
                    pos,
                    mode,
                    time.monotonic() - t,
                    corpus,
                    valid,
                    details=details if extra else None,
                )

        return last
