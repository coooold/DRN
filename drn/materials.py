"""Text-only corpora. No neural state, question generation or answer inference."""

import hashlib
import json
from pathlib import Path
from .corpus import ROOT

TRAIN = ROOT / "examples/training"
EVAL = ROOT / "examples/evaluation"


def validate(text):
    if not isinstance(text, str):
        raise TypeError("Expected text")
    if not (text.strip() and text.isascii() and text.isprintable()):
        raise ValueError("Expected nonempty printable ASCII text")
    return text


def read_examples(path):
    with Path(path).open(encoding="utf-8") as f:
        yield from parse_examples(f, path)


def parse_examples(lines, path):
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or row.keys() != {
                "instruction",
                "response",
            }:
                raise ValueError("Expected only instruction and response")
            yield validate(row["instruction"]), validate(row["response"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc


def paired_examples(path):
    rows = list(read_examples(path))
    if not rows or len(rows) % 2:
        raise ValueError("Expected a nonempty even number of prompts")
    if any(a == b for (_, a), (_, b) in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("Each pair must have different answers")
    return rows


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def course(name, index):
    if not name.isidentifier():
        raise ValueError("Invalid course name")
    data, plan = TRAIN / f"{name}.jsonl", TRAIN / f"{name}.json"
    if any(path.resolve().parent != TRAIN.resolve() for path in (data, plan)):
        raise ValueError("Course must be in the training directory")
    rows = list(read_examples(data))
    schedules = json.loads(plan.read_text())
    if (
        not isinstance(schedules, list)
        or type(index) is not int
        or index not in range(len(schedules))
    ):
        raise ValueError("Unknown schedule")
    order = schedules[index]
    if not isinstance(order, list) or not order:
        raise ValueError("Expected a nonempty schedule")
    if any(type(i) is not int or not 0 <= i < len(rows) for i in order):
        raise ValueError("Invalid demonstration index")
    return [dict(instruction=rows[i][0], response=rows[i][1]) for i in order]


class Panel(dict):
    """Scoring metadata stays with the external examiner, not the prompts."""

    def __init__(self, groups, schema):
        super().__init__(groups)
        self.schema = schema


def panel(name):
    if not name.isidentifier():
        raise ValueError("Invalid panel name")
    rows = list(read_examples(EVAL / f"{name}.jsonl"))
    schema = json.loads((EVAL / f"{name}.json").read_text())
    result = Panel({}, schema)
    start = 0
    for key, meta in schema["groups"].items():
        count = meta["size"]
        if not 0 < count <= len(rows) - start:
            raise ValueError("Invalid group size")
        group = rows[start : start + count]
        if meta.get("paired") and (
            count % 2
            or any(
                a == b for (_, a), (_, b) in zip(group[::2], group[1::2], strict=True)
            )
        ):
            raise ValueError("Invalid contrast pair")
        for field in ("alternate", "prefixes"):
            if field in meta and len(meta[field]) != count:
                raise ValueError("Incomplete scoring data")
        result[key] = group
        start += count
    if start != len(rows):
        raise ValueError("Unassigned examples")
    return result
