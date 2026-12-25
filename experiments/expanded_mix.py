"""Predeclared, task-blind network exposure to real expanded corpus rows."""

import random
import re
from collections import Counter, defaultdict

from drn.materials import TRAIN, read_examples
from examples.source.expand import COPY


def expand(old, warm, tests, seed):
    rng = random.Random(90117)  # fixed split, independent of training order
    original = set(old + warm)
    deny = {q for group in tests[2:] for q, a in group}
    pool = [
        (q, a)
        for q, a in read_examples(TRAIN / "expanded.jsonl")
        if len(a) in (4, 5, 6, 7) and (q, a) not in original and q not in deny
    ]
    buckets = defaultdict(list)
    for q, a in pool:
        if q.startswith(COPY) and q[: -len(a)] in COPY:
            buckets[len(a)].append((q, a))
        elif "_" in q:
            buckets["clue"].append((q, a))
        elif "color" in q:
            buckets["color"].append((q, a))
        else:
            buckets["place"].append((q, a))
    # Remove all alternate phrasings of a held word, and prevent standalone
    # occurrences in the other training streams. Do not synthesize prompts.
    used = set(
        re.findall(
            "[a-z]+",
            " ".join(
                q + " " + a
                for q, a in old
                + warm
                + buckets["clue"]
                + buckets["place"]
                + buckets["color"]
            ).lower(),
        )
    )
    used.update(re.findall("[a-z]+", " ".join(COPY).lower()))
    extra = []
    held = set()
    for length in range(4, 8):
        rows = buckets[length]
        candidates = sorted({a for q, a in rows} - used)
        words = rng.sample(candidates, 96)
        held.update(words)
        group = [(COPY[i % len(COPY)] + a, a) for i, a in enumerate(words)]
        assert set(group) <= set(rows)
        extra.append(group)
    mixed = []
    for key in (4, 5, 6, "clue", "color", "place"):
        byword = defaultdict(list)
        for q, a in buckets[key]:
            if a not in held:
                byword[a].append((q, a))
        for rows in byword.values():
            rng.shuffle(rows)
        count = 1024 if isinstance(key, int) else 3072
        batch = []
        while len(batch) < count:
            keys = [k for k, v in byword.items() if v]
            if not keys:
                raise ValueError((key, len(batch)))
            rng.shuffle(keys)
            batch.extend(byword[k].pop() for k in keys[: count - len(batch)])
        mixed += batch
    random.Random(seed).shuffle(mixed)
    train = old + warm + mixed
    assert len({q for q, a in train}) == len(train)
    assert not held.intersection(
        re.findall("[a-z]+", " ".join(q + " " + a for q, a in train).lower())
    )
    assert not {q for q, a in train} & {q for g in tests[2:] + extra for q, a in g}
    assert {len(a) for q, a in train} == {2, 4, 5, 6}
    print(
        "expanded",
        len(train),
        len({a for q, a in train}),
        Counter(len(a) for q, a in train),
        flush=True,
    )
    return tests[:5] + extra, mixed
