"""Short development run. Identical protocol, fewer intermediate probes."""

import argparse
from fifth import (
    NEW,
    ROOT,
    _frames,
    build,
    course,
    demonstration,
    json,
    measure,
    random,
    tempfile,
    parity,
)


def trial(core, seed, mode, checks, cut, exclude):
    core.MODE = mode
    rows = course(seed, exclude)
    rng = random.Random(seed)
    with core.Network(seed=seed) as net, (ROOT / "corpus/train.txt").open("rb") as f:
        f.seek(6500000 + seed * 128)
        for epoch in range(1, max(checks) + 1):
            net.pulses(list(_frames(f.read(2048))), readout=False)
            net.pulses(
                [e for q, a in rng.sample(rows[0], 64) for e in demonstration(q, a)],
                readout=False,
            )
            if epoch in checks:
                net.audit()
                for label, switch in [("next" if mode else "v25", mode)] + (
                    [("noPeer", mode + b"#define CUT_PEER 1\n"), ("noNew", b"")]
                    if cut and mode and epoch == max(checks)
                    else []
                ):
                    d, _ = measure(core, net, switch, rows, seed)
                    print(seed, label, epoch, net.time, json.dumps(d), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--checks", type=int, nargs="+", default=[2, 8])
    p.add_argument("--cut", action="store_true")
    p.add_argument("--held", action="store_true")
    p.add_argument("--pair", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        core = build(tmp)
        exclude = {q for row in course(17) for q, _ in row} if args.held else set()
        for seed in args.seeds:
            assert not (exclude & {q for row in course(seed, exclude) for q, _ in row})
        modes = (b"", NEW) if args.pair else (NEW,)
        for mode in modes:
            parity(core, mode)
        for seed in args.seeds:
            for mode in modes:
                trial(core, seed, mode, args.checks, args.cut, exclude)
