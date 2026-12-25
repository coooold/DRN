"""Offline assessment. No simulation, state, motor feedback or training imports."""

import re
from functools import lru_cache

LIMIT = 16
SLOTS = LIMIT + 2


@lru_cache(maxsize=1)
def vocabulary():
    """Fixed scoring-only lexicon. Do not feed vocabulary or candidates to V/PM."""
    from .corpus import DATA

    # Covers the original and expanded teaching intervals. Ignore the
    # possibly clipped last token; no validation or test text is used.
    with (DATA / "train.txt").open("rb") as f:
        words = re.findall(rb"[a-z]+", f.read(9 * 1024 * 1024).lower())[:-1]
    return frozenset(w.decode("ascii") for w in words if 2 <= len(w) <= LIMIT)


def valid_completion(prefix, row, words):
    """A contiguous, strictly longer attested word, followed only by silence."""
    if len(row) != SLOTS:
        raise ValueError("Expected a complete response window")
    if not (prefix and prefix.isascii() and prefix.isalpha()):
        raise ValueError("Expected an English prefix")
    end = next((i for i, x in enumerate(row) if x is None), SLOTS)
    if not len(prefix) < end <= LIMIT or any(x is not None for x in row[end:]):
        return False
    if not all(33 <= x <= 58 or 65 <= x <= 90 for x in row[:end]):
        return False
    word = "".join(chr(x + 32) for x in row[:end]).lower()
    return word.startswith(prefix.lower()) and word in words


def score_window(row):
    """Adapt a free response to the old metric, never to its reference length."""
    if len(row) > SLOTS:
        return [None] * SLOTS  # any overflow fails
    return list(row) + [None] * (SLOTS - len(row))


def rule_score(prefixes, rows, *, accepted=()):
    """Only the evaluator sees the corpus and any additional course words."""
    words = vocabulary().union(w.lower() for w in accepted)
    outcomes = [
        valid_completion(p, row, words) for p, row in zip(prefixes, rows, strict=True)
    ]
    return {"hits": sum(outcomes), "trials": len(outcomes), "correct": outcomes}


def paired(g, predictions):
    ended, outputs = zip(*predictions, strict=True)
    correct = [outputs[i] == w for i, (_, w) in enumerate(g)]
    return dict(
        trials=len(correct),
        hits=sum(correct),
        by_direction=[sum(correct[::2]), sum(correct[1::2])],
        paired=sum(x and y for x, y in zip(correct[::2], correct[1::2], strict=True)),
        ended_correct=sum(v and ended[i] for i, v in enumerate(correct)),
        empty=outputs.count(""),
        identical_pairs=sum(
            a == b for a, b in zip(outputs[::2], outputs[1::2], strict=True)
        ),
    )


def grade(pairs, predictions, meta, alternate=False):
    ended, outputs, rows = zip(*predictions, strict=True)
    answers = [w for _, w in pairs]
    if alternate and "alternate" in meta:
        answers = meta["alternate"]
    exact = [o == w for o, w in zip(outputs, answers, strict=True)]
    result = dict(
        trials=len(rows),
        exact=sum(exact),
        hits=sum(exact),
        outputs=list(outputs),
        ended=ended,
        correct=exact,
    )
    if "prefixes" in meta:
        valid = rule_score(
            meta["prefixes"], [score_window(r) for r in rows], accepted=answers
        )
        result.update(hits=valid["hits"], correct=valid["correct"])
    return result
