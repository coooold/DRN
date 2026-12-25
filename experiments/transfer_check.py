"""Fresh arbitrary associations, not in Clear. No checkpoints or publication."""

import random
import tempfile
from fifth import NEW, build, clone, demonstration, interface, ROOT, _frames


def run(core, seed, mode):
    rng = random.Random(seed)
    names = "basalt kettle breeze cactus ivory robin spruce thistle citrus ember paper garden shell linen violet arrow".split()
    codes = list("acfghjkmnprstuvx")
    rng.shuffle(codes)
    forms = (
        "Tell me the mark for {}.",
        "What mark belongs to {}?",
        "State the mark assigned to {}.",
    )
    lessons = [(forms[0].format(w), a) for w, a in zip(names, codes, strict=True)]
    tests = [(f.format(w), a) for f in forms for w, a in zip(names, codes, strict=True)]
    order = rng.sample(range(len(tests)), len(tests))
    core.MODE = mode
    with core.Network(seed=seed) as net, (ROOT / "corpus/train.txt").open("rb") as f:
        f.seek(8200000 + seed * 128)
        net.pulses(list(_frames(f.read(2048))), readout=False)
        for epoch in range(1, 5):
            net.pulses(
                [
                    e
                    for q, a in rng.sample(lessons, len(lessons))
                    for e in demonstration(q, a)
                ],
                readout=False,
            )
            if epoch == 3:
                continue
            hits = [0, 0, 0]
            with clone(core, net, mode) as test:
                for i in order:
                    q, a = tests[i]
                    hits[i // 16] += int(interface(test, q)[0] == a)
                test.audit()
            print(seed, "next" if mode else "v25", epoch, hits, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        core = build(tmp)
        for seed in (509, 631, 827):
            for mode in (b"", NEW):
                run(core, seed, mode)
