"""Offline compiler for the clear course. No model, inference or test scores."""

import json
import random
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
TRAIN = SOURCE.parent / "training"
EVAL = SOURCE.parent / "evaluation"
# Reserve whole pairs, not just a particular wording.
RESERVED = {
    "dra",
    "win",
    "bi",
    "mu",
    "fa",
    "soa",
    "ta",
    "ric",
    "san",
    "mai",
    "rai",
    "moo",
    "mil",
    "lea",
    "bel",
    "pea",
    "for",
    "shi",
    "hil",
    "pai",
}
FORMS = (
    "Write the whole word. Clue: {}. Fill in {}.",
    "Complete {} and write the full word. Clue: {}.",
    "Which word means {}? Complete {}.",
    "Give the full word for {}: {}.",
    "Finish the word for {}: {}.",
    "Fill the blank in {}. Hint: {}. Write the word.",
)
REVERSE = {1, 5}
OBJECTS = [
    "cup",
    "hat",
    "box",
    "bag",
    "pen",
    "toy",
    "sock",
    "ball",
    "coat",
    "flag",
    "plate",
    "bowl",
    "shoe",
    "shirt",
    "lamp",
    "key",
    "button",
    "drum",
    "cap",
    "jar",
    "dress",
    "clock",
    "glove",
    "scarf",
    "pillow",
    "vase",
    "doll",
    "spoon",
    "ribbon",
    "folder",
    "brush",
    "bucket",
    "pencil",
    "basket",
    "candle",
    "comb",
    "pot",
    "towel",
    "lid",
    "coin",
    "card",
    "notebook",
    "pouch",
    "flute",
    "watch",
    "marble",
    "napkin",
    "block",
    "bottle",
    "crayon",
]
COLORS = [
    "red",
    "blue",
    "green",
    "pink",
    "black",
    "white",
    "gold",
    "gray",
    "brown",
    "yellow",
]
PLACES = [
    "desk",
    "shelf",
    "bed",
    "floor",
    "chair",
    "table",
    "rug",
    "bench",
    "mat",
    "tray",
]


def source():
    rows = [line.split("|") for line in (SOURCE / "clues.txt").read_text().splitlines()]
    assert len(rows) == 200 and len({r[0][:-1] for r in rows}) == 100
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        assert a[0][:-1] == b[0][:-1] and a[0] != b[0]
        assert len(set(a[1:] + b[1:])) == 4
        for w, c, d in (a, b):
            assert w.isalpha() and w.islower() and w not in (c + d).lower(), w
        yield a, b


def prompt(word, clue, i):
    blank = word[:-1] + "_"
    return FORMS[i].format(*((blank, clue) if i in REVERSE else (clue, blank)))


def build():
    base = [json.loads(x) for x in (TRAIN / "basics.jsonl").read_text().splitlines()]
    groups = {}
    bank = {}

    def add(q, a):
        assert q not in bank, q
        bank[q] = a

    def exam(k, q, a):
        groups.setdefault(k, []).append((q, a))

    # Retain the short repetition and factual demonstrations, never bare completions.
    for row in base:
        q, a = row["instruction"], row["response"]
        if q.startswith(("Please complete", "Complete", "Finish the word")):
            continue
        add(q, a)
    assert len(bank) == 816
    pairs = list(source())
    train = [pair for pair in pairs if pair[0][0][:-1] not in RESERVED]
    assert len(train) == 80
    single = {a[0][:-1] for a, b in random.Random(821).sample(train, 20)}
    for a, b in pairs:
        for w, c, d in (a, b):
            if w[:-1] in RESERVED:
                exam("new_material", prompt(w, c, 0), w)
                continue
            for i in range(len(FORMS)):
                add(prompt(w, c, i), w)
                if w[:-1] not in single:
                    add(prompt(w, d, i), w)
            if w[:-1] in single:
                exam("new_clue", prompt(w, d, 0), w)
            exam("review_completion", prompt(w, c, 0), w)
            exam(
                "new_wording",
                f"Use this hint: {c}. Write the complete word: {w[:-1]}_.",
                w,
            )
    words = [w for pair in train for w, c, d in pair]
    fragments = sorted({w[:-1] for w in words})
    for w in dict.fromkeys(words + fragments):
        for q in (
            "Copy this: ",
            "Please copy: ",
            "Repeat exactly: ",
            "Write this again: ",
            "Echo this: ",
            "Say this back: ",
        ):
            add(q + w, w)
    for w in random.Random(817).sample(words, 40):
        exam("review_repeat", "Copy this: " + w, w)
        exam("repeat_wording", "Write it as given: " + w, w)
    for pair in pairs:
        for w, c, d in pair:
            if w[:-1] in RESERVED:
                exam("repeat_material", "Copy this: " + w, w)
    # Vary the fact for the very same object; withhold a whole binding across forms.
    objects = list(dict.fromkeys(o for o in OBJECTS if o not in PLACES))
    for i, obj in enumerate(objects[:50]):
        for j, color in enumerate(COLORS):
            q = f"The {obj} is {color}. What color is it?"
            if i % 10 == j:
                exam("color_binding", q, color)
            else:
                add(q, color)
                add(f"I see a {color} {obj}. What color is the {obj}?", color)
                if (i + 1) % 10 == j:
                    exam("review_color", q, color)
        for j, place in enumerate(PLACES):
            q = f"The {obj} is on the {place}. What is it on?"
            if (i + 5) % 10 == j:
                exam("place_binding", q, place)
            else:
                add(q, place)
                add(f"I put the {obj} on the {place}. What is the {obj} on?", place)
                if (i + 6) % 10 == j:
                    exam("review_place", q, place)
    assert len(objects) >= 50
    for name, group in groups.items():
        for q, w in group:
            if name.startswith("review_"):
                assert bank[q] == w
            else:
                assert q not in bank
    # Split by answer as well as by instruction, including other task types.
    tokens = set(re.findall("[a-z]+", " ".join(bank).lower())) | set(bank.values())
    assert not tokens.intersection(w for _, w in groups["new_material"])
    return bank, groups


def files():
    bank, groups = build()

    def lines(rows):
        return "".join(
            json.dumps({"instruction": q, "response": w}) + "\n" for q, w in rows
        )

    schema = {
        "groups": {
            k: {
                "size": len(g),
                "review": k.startswith("review_"),
                "paired": k
                in {"review_completion", "new_clue", "new_wording", "new_material"},
            }
            for k, g in groups.items()
        }
    }

    def encode(x):
        return json.dumps(x, separators=(",", ":")) + "\n"

    # Two complete passes per interval. No validation-driven sampling.
    schedule = []
    for seed in range(7600, 7604):
        rng = random.Random(seed)
        responses = list(bank.values())
        order = []
        recent = []
        for _ in range(2):
            block = rng.sample(range(len(bank)), len(bank))
            for pos in range(len(block)):
                # Space repeated answers without altering their frequency.
                for k in range(pos, len(block)):
                    if responses[block[k]] not in recent:
                        block[pos], block[k] = block[k], block[pos]
                        break
                order.append(block[pos])
                recent = (recent + [responses[block[pos]]])[-10:]
        schedule.append(order)
    return {
        TRAIN / "clear.jsonl": lines(bank.items()),
        TRAIN / "clear.json": encode(schedule),
        EVAL / "clear.jsonl": lines(pair for g in groups.values() for pair in g),
        EVAL / "clear.json": encode(schema),
    }


if __name__ == "__main__":
    for path, data in files().items():
        path.write_text(data)
        print(path.name, len(data.splitlines()))
