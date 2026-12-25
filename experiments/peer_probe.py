"""Direct local prediction diagnostic. No feedback from the measurement."""

import argparse
from fifth import (
    BASE,
    NEW,
    ROOT,
    _frames,
    build,
    clone,
    course,
    demonstration,
    np,
    random,
    tempfile,
)


def inspect(core, net, offset):
    with clone(
        core, net, NEW + b"#define PROBE_PEER 1\n#define FREEZE_AFFERENTS 1\n"
    ) as test:
        f = test.state["field"]
        x, y = [], []
        with (ROOT / "corpus/validation.txt").open("rb") as stream:
            stream.seek(offset)
            for i, e in enumerate(_frames(stream.read(512))):
                f[BASE + 181000 : BASE + 181832] = 0
                test.pulses([e], readout=False)
                target = f[BASE + 181000 : BASE + 181832]
                if np.any(target):
                    assert (target == 416).sum() == 156
                    x.append(f[BASE + 180000 : BASE + 180832].copy())
                    y.append(target.copy())
        np.testing.assert_array_equal(
            f[BASE + 26 : BASE + 180000], net.state["field"][BASE + 26 : BASE + 180000]
        )
        np.testing.assert_array_equal(
            f[BASE + 183000 : BASE + 184200],
            net.state["field"][BASE + 183000 : BASE + 184200],
        )
        assert len(x) == 512
        print(
            "qualified",
            int(np.count_nonzero(f[BASE + 183000 : BASE + 183832] > 64)),
            "of 832",
        )
        test.audit()
    x, y = np.array(x, float), np.array(y, float)
    # Shifting rows preserves every neuron's marginal frequency.
    mse = np.mean((x - y) ** 2)
    shift = np.mean((np.roll(x, len(x) // 2, axis=0) - y) ** 2)
    print(
        "samples",
        len(x),
        "zero",
        np.mean(y * y),
        "MSE",
        mse,
        "shift",
        shift,
        "skill %",
        100 * (1 - mse / np.mean(y * y)),
        "context %",
        100 * (1 - mse / shift),
        flush=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        core = build(tmp)
        parser = argparse.ArgumentParser()
        parser.add_argument("--held", type=int)
        args = parser.parse_args()
        seed = args.held or 17
        rng = random.Random(seed)
        rows = course(
            seed, {q for row in course(17) for q, _ in row} if args.held else ()
        )
        core.MODE = NEW
        with core.Network(seed=seed) as n, (ROOT / "corpus/train.txt").open("rb") as f:
            f.seek(6500000 + seed * 128)
            for epoch in range(1, 9):
                n.pulses(list(_frames(f.read(2048))), readout=False)
                n.pulses(
                    [
                        e
                        for q, a in rng.sample(rows[0], 64)
                        for e in demonstration(q, a)
                    ],
                    readout=False,
                )
                if epoch in (1, 8):
                    n.audit()
                    print("epoch", epoch, n.time, flush=True)
                    inspect(core, n, 90000 if not args.held else 180000)
