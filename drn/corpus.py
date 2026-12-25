"""Materialize the official English WikiText-103 splits. No QA extraction."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "corpus"
# Fixed byte offsets for the disjoint stimulus panels, independent of live.
RECALL_START = 6461440
CAPACITY_START = RECALL_START + 32768
COMPLETION_START = CAPACITY_START + 32768
INSTRUCT_START = COMPLETION_START + 32768
SOURCE = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/"
FILES = {
    "validation-00000-of-00001": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test-00000-of-00001": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    "train-00000-of-00002": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "train-00001-of-00002": "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize(line):
    line = line.translate(str.maketrans("‘’“”–—", "''\"\"--"))
    ascii_text = unicodedata.normalize("NFKD", line).encode("ascii", "ignore")
    return b" ".join(ascii_text.split()).translate(None, bytes(range(32)) + b"\x7f")


def restore_parts(src, checksum):
    """Prefer the bundled bytes; only a missing bundle permits download."""
    parts = sorted((ROOT / "data" / "wikitext").glob(src.name + ".[0-9][0-9][0-9]"))
    if not parts:
        return False
    with tempfile.TemporaryDirectory(dir=src.parent) as directory:
        tmp = Path(directory) / src.name
        with tmp.open("wb") as out:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, out)
        if digest(tmp) != checksum:
            raise ValueError(f"Incomplete or corrupt WikiText parts: {src.name}")
        os.replace(tmp, src)
    return True


def main():
    import pyarrow.parquet as pq

    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": SOURCE,
        "raw": FILES,
        "splits": {},
        "format": "ASCII paragraphs, space delimited, NFKD, v1",
    }
    for split in ("validation", "test", "train"):
        out = DATA / (split + ".txt")
        tmp = out.with_suffix(".part")
        rows = 0
        with open(tmp, "wb") as f:
            for name, checksum in FILES.items():
                if not name.startswith(split + "-"):
                    continue
                src = raw / (name + ".parquet")
                if (not src.exists() or digest(src) != checksum) and not restore_parts(
                    src, checksum
                ):
                    subprocess.run(
                        [
                            "curl",
                            "--fail",
                            "-LsS",
                            "--retry",
                            "3",
                            SOURCE + src.name,
                            "-o",
                            src,
                        ],
                        check=True,
                    )
                if digest(src) != checksum:
                    raise ValueError(f"Download mismatch: {src}")
                for batch in pq.ParquetFile(src).iter_batches(8192, columns=["text"]):
                    for line in batch.column(0).to_pylist():
                        text = normalize(line)
                        if text:
                            f.write(text + b" ")
                            rows += 1
        os.replace(tmp, out)
        manifest["splits"][split] = {
            "bytes": out.stat().st_size,
            "paragraphs": rows,
            "sha256": digest(out),
        }
        print(split, manifest["splits"][split], flush=True)
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
