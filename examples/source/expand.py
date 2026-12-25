"""Offline expansion of Clear training material; no evaluator or network access."""

import json
import random
import re
from collections import Counter

from drn.corpus import DATA
from drn.materials import TRAIN, read_examples, validate
from examples.source.build import COLORS, OBJECTS, PLACES, RESERVED, source

OUT = TRAIN / "expanded.jsonl"
# Everyday items not in the original object-binding grid.
ITEMS = [
    "book",
    "pad",
    "eraser",
    "ruler",
    "marker",
    "stamp",
    "envelope",
    "diary",
    "postcard",
    "poster",
    "tape",
    "magnet",
    "clip",
    "pin",
    "badge",
    "ticket",
    "map",
    "photo",
    "puzzle",
    "sticker",
    "boot",
    "sandal",
    "slipper",
    "jacket",
    "sweater",
    "vest",
    "garment",
    "tie",
    "mitten",
    "backpack",
    "wallet",
    "purse",
    "suitcase",
    "blanket",
    "quilt",
    "cushion",
    "sheet",
    "curtain",
    "cloth",
    "apron",
    "sponge",
    "mop",
    "broom",
    "rag",
    "pan",
    "kettle",
    "jug",
    "ladle",
    "spatula",
    "whisk",
    "saucer",
    "tumbler",
    "teapot",
    "platter",
    "canister",
    "coaster",
    "container",
    "tin",
    "flask",
    "carton",
    "truck",
    "train",
    "plane",
    "boat",
    "rocket",
    "robot",
    "kite",
    "balloon",
    "puppet",
    "bear",
    "sword",
    "crown",
    "wand",
    "mask",
    "helmet",
    "shield",
    "bat",
    "racket",
    "wheel",
    "engine",
    "phone",
    "tablet",
    "laptop",
    "camera",
    "radio",
    "speaker",
    "cable",
    "charger",
    "battery",
    "mouse",
    "remote",
    "printer",
    "screen",
    "keyboard",
    "timer",
    "alarm",
    "flashlight",
    "lantern",
    "compass",
    "mirror",
]
COPY = (
    "Read this back: ",
    "Please echo: ",
    "Copy exactly: ",
    "Repeat after me: ",
    "Write this back: ",
    "Say this once: ",
)


def additions(rows):
    # Same clue partition as Clear. Do not promote held-out meanings or pairs.
    pairs = [p for p in source() if p[0][0][:-1] not in RESERVED]
    single = {p[0][0][:-1] for p in random.Random(821).sample(pairs, 20)}
    for pair in pairs:
        for w, c, d in pair:
            for clue in [c] if w[:-1] in single else [c, d]:
                for lead in ("Clue", "Hint", "Word clue", "Your clue", "One hint"):
                    for verb in (
                        "Finish",
                        "Complete",
                        "Fill in",
                        "Can you finish",
                        "Can you complete",
                        "Please complete",
                    ):
                        part = f"{verb} {w[:-1]}_" + (
                            "?" if verb.startswith("Can") else "."
                        )
                        for request in (
                            "Write the full word.",
                            "Give the whole word.",
                            "Say the complete word.",
                            "Write the answer in full.",
                        ):
                            yield f"{lead}: {clue}. {part} {request}", w
    if len(set(ITEMS)) != 100 or set(ITEMS) & set(OBJECTS + PLACES):
        raise ValueError("Expected 100 fresh objects")
    for obj in ITEMS:
        for color in COLORS:
            for fact in (
                f"The {obj} is {color}.",
                f"I see a {color} {obj}.",
                f"This {obj} is {color}.",
            ):
                for q in (
                    "What color is it?",
                    f"What color is the {obj}?",
                    "Name its color.",
                    f"Tell me the color of the {obj}.",
                    "Which color do you see?",
                    "What is its color?",
                ):
                    yield fact + " " + q, color
        for place in PLACES:
            for fact in (
                f"The {obj} is on the {place}.",
                f"I left the {obj} on the {place}.",
                f"I see the {obj} on the {place}.",
            ):
                for q in (
                    "What is it on?",
                    f"What is the {obj} on?",
                    f"Where is the {obj}?",
                    "What is underneath it?",
                    f"What is under the {obj}?",
                    "Which surface is it on?",
                ):
                    yield fact + " " + q, place

    # Only earlier training prose; no future cursor, validation or test text.
    with (DATA / "train.txt").open("rb") as f:
        text = f.read(6000000).decode("ascii")
    counts = Counter(re.findall(r"\b[a-z]{2,7}\b", text))
    omit = {w for p in source() for w, _, _ in p} | set(rows.values())
    words = [w for w, n in counts.most_common() if n >= 2 and w not in omit]
    for w in words[:6507]:
        for form in COPY:
            yield form + w, w


def build():
    base = dict(read_examples(TRAIN / "clear.jsonl"))
    bank = base.copy()
    for q, a in additions(base):
        if q in bank:
            raise ValueError(f"Duplicate instruction: {q}")
        bank[validate(q)] = validate(a)
    hidden = {w for p in source() for w, _, _ in p if w[:-1] in RESERVED}
    leaked = hidden & (
        set(re.findall("[a-z]+", " ".join(bank).lower())) | set(bank.values())
    )
    if leaked or len(bank) != 20 * len(base):
        raise ValueError((leaked, len(bank)))
    return bank


if __name__ == "__main__":
    bank = build()
    with OUT.open("x") as f:
        for q, a in bank.items():
            f.write(json.dumps({"instruction": q, "response": a}) + "\n")
    print(len(bank), len(set(bank.values())))
