"""Paired, disposable DRN comparison. Never load, save or publish a checkpoint."""

import importlib
import json
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drn.english import REST
from drn.instruct import demonstration, render, stimulus
from drn.listening import _frames
from drn.materials import panel

def active_ids(fifths):
    return [i for i in range(128) if i % 32 < fifths * (6 + (i < 64))]


IDS = active_ids(1)
BASE = 11225688


def build(tmp, fifths=1):
    if fifths not in (1, 2):
        raise ValueError("supported fractions: 1/5 and 2/5")
    ids = active_ids(fifths)
    groups = len(ids)
    # Keep address padding for the inactive columns. No inactive column may
    # contribute to sensing, motor voting, state updates or lateral input.
    dst = Path(tmp) / "mini"
    dst.mkdir()
    sizes = {
        80001: 16000 * fifths + 1,
        **{
            x: x // 5 * fifths
            for x in [
                40000,
                80000,
                320000,
                400000,
                800000,
                1200000,
                1600000,
                2000000,
                10000000,
                37000,
                3000,
            ]
        },
    }
    for f in (ROOT / "drn").iterdir():
        if f.suffix not in (".mm", ".py", ".metal"):
            continue
        s = f.read_text()
        if f.suffix in (".mm", ".metal"):
            s = re.sub(
                r"(?<!\w)(\d+)(?=u?\b)",
                lambda m: str(sizes.get(int(m[1]), int(m[1]))),
                s,
            )
        if f.name == "atlas.py":
            s = (
                s.replace("N = 40000", f"N = {8000*fifths}")
                .replace("MAIN_RISE = True", "MAIN_RISE = False")
                .replace("FIELD_SIZE = RISE_TRACE + 1", "FIELD_SIZE = V24_END")
                .replace("OFF =", f"SIZES = tuple(x//5*{fifths} for x in SIZES)\nOFF =")
                .replace("256, 3000", f"256, {600*fifths}")
                .replace("TUTOR + N", "TUTOR + 40000")
            )
        if f.name == "core.py":
            s = s.replace("reshape(-1, 30,", f"reshape(-1, {6*fifths},").replace(
                "field[a.PLATEAUS :]", "field[a.PLATEAUS : a.FIELD_SIZE]"
            )
            s = s.replace(
                "self.kernel_hash =",
                'shader=shader.replace(b"#include",MODE+b"#include",1)\n        self.kernel_hash =',
            )
        if f.name == "association.metal":
            s = re.sub(r"#ifndef NO_COLONY.*?// LIVE_COLONY\n#endif", "", s, flags=re.S)
            s = (
                s.replace("50u,60u,70u,60u,50u,50u", ",".join(f"{x*fifths}u" for x in (10,12,14,12,10,10)))
                .replace(">=18u", f">={4*fifths}u")
                .replace("((lane+13u)&31u)", f"((lane+{3*fifths}u)%{7*fifths}u)")
            )
            s = s.replace(
                "kernel void associate",
                f"constant uint groups[{groups}]={{"
                + ",".join(map(str, ids))
                + "};\nkernel void associate",
            )
            s = s.replace(
                "pool+=32u) {",
                "pool+=32u) {\n        if(lane>=" + str(fifths) + "u*(6u+uint(pool<64u))) continue;",
            )
            assert s.count("j<128u;j++) {") == 2
            s = s.replace(
                "for(uint j=0;j<128u;j++) {",
                f"for(uint g=0;g<{groups}u;g++) {{uint j=groups[g];",
            )
            # Scale population currents before the original shunts.
            s = s.replace("evidence/=4;", f"evidence=evidence*128/({groups}*4);").replace(
                "int tonic=field",
                f"current=current*128/{groups};coincident=coincident*128/{groups};\n        int tonic=field",
            )
            s = s.replace(
                "memory_order_relaxed))/4", f"memory_order_relaxed))*128/({groups}*4)"
            ).replace("memory_order_relaxed))/2", f"memory_order_relaxed))*128/({groups}*2)")
            s = s.replace(
                "    // Read after the population update.",
                (ROOT / "experiments/ensemble.metal").read_text()
                + (ROOT / "drn/develop.metal").read_text().replace("// COLONY_INCLUDE",(ROOT/"drn/colony.metal").read_text())
                + "\n    // Read after the population update.",
            )
            s = s.replace(
                "        int avg=field",
                """#ifdef ENSEMBLE
        evidence=min(512,evidence+aux[k]/256);
#endif
        int avg=field""",
            ).replace(
                "        signals[k/32u]=current;",
                """#ifdef ENSEMBLE
#ifdef SOLO
        current=aux[100u+k]/256;
#else
        current+=aux[100u+k]/256;
#endif
#endif
        signals[k/32u]=current;""",
            )
        (dst / f.name).write_text(s)
    sys.path.insert(0, tmp)
    return importlib.import_module("mini.core")


def interface(net, q):
    net.pulses(stimulus(q), readout=False)
    f = net.state["field"]
    fifths = net.state["raster"].shape[1] // 600
    ids = active_ids(fifths)
    units = np.concatenate([f[i : i + 32] for i in (352, 40840, 41524, 107456)])[ids]
    mask = f[BASE : BASE + len(ids)].copy().view(np.uint32)
    peak = int(f[487])
    out = []
    silent = 0
    for _ in range(16):
        for row in net.pulses([REST] * 8):
            k = int(row.argmax())
            if row[k] < 3 * fifths or (row == row[k]).sum() != 1:
                silent += 1
                if silent >= 4:
                    return render(out), units, mask, peak
            elif k == 97:
                return render(out), units, mask, peak
            else:
                out.append(k)
                silent = 0
    return render(out), units, mask, peak


def clone(core, net, mode):
    core.MODE = mode
    copy = core.Network(seed=net.seed)
    copy.time = net.time
    for k in core.SAVED:
        copy.state[k][:] = net.state[k]
    return copy


def parity(core, mode):
    core.MODE = mode
    events = demonstration("Signal for amber.", "x") * 3
    with core.Network(engine="DRN-4") as a, core.Network() as b, core.Network() as c:
        x = a.pulses(events)
        y = b.pulses(events)
        z = np.vstack([c.pulses([e]) for e in events])
        for n in (a, b, c):
            n.audit()
        assert np.array_equal(x, y) and np.array_equal(y, z)
        for k in (*core.SAVED, "drive"):
            assert np.array_equal(a.state[k], b.state[k]) and np.array_equal(
                b.state[k], c.state[k]
            ), k
        print("parity", mode, len(events), a.state["soma"].shape, flush=True)


NEW = b"#define ENSEMBLE 1\n"


def course(seed, exclude=()):
    p = panel("clear")
    rng = random.Random(seed)
    seen = []
    changed = []
    novel = []
    for a, b in [
        ("review_repeat", "repeat_wording"),
        ("review_completion", "new_wording"),
        ("review_color", "color_binding"),
        ("review_place", "place_binding"),
    ]:
        for i in rng.sample(
            [
                i
                for i in range(len(p[a]))
                if p[a][i][0] not in exclude and p[b][i][0] not in exclude
            ],
            16,
        ):
            seen.append(p[a][i])
            changed.append(p[b][i])
    for name in ("repeat_material", "new_material"):
        novel.extend(
            rng.sample([item for item in p[name] if item[0] not in exclude], 16)
        )
    assert len(set(q for q, _ in seen + changed + novel)) == 160
    assert not set(a for _, a in novel) & set(a for _, a in seen)
    return seen, changed, novel


def measure(core, net, mode, rows, seed):
    items = sum(rows, [])
    order = list(range(len(items)))
    random.Random(seed + 99).shuffle(order)
    results = [None] * len(order)
    with clone(core, net, mode) as test:
        for i in order:
            results[i] = interface(test, items[i][0])
        test.audit()
    hits = np.array([x[0] == item[1] for x, item in zip(results, items)])

    def margin(index):
        x = np.stack([r[index] for r in results])
        a, b = x[:32], x[64:96]
        # Within task, all mismatched labels are foils, not just a random pair.
        m = []
        for i in (0, 16):
            u, v = a[i : i + 16], b[i : i + 16]
            same = (
                (u[:, None] == v[None, :])
                if index == 1
                else np.bitwise_count(u[:, None] & v[None, :]) / 6
            )
            sim = same.mean(2)
            good = np.eye(16, dtype=bool)
            bad = np.array(
                [[r[1] != t[1] for t in items[i : i + 16]] for r in items[i : i + 16]]
            )
            m.append(sim[good].mean() - sim[bad].mean())
        return round(100 * float(np.mean(m)), 3)

    f = net.state["field"]
    tips = f[BASE + 26 + 832 : BASE + 26 + 832 * 9]
    w = f[BASE + 26 + 832 * 9 : BASE + 26 + 832 * 9 + 832 * 200]
    assert abs(tips).max() <= 6144 and w.min() >= -512 and w.max() <= 512
    if mode:
        np.testing.assert_array_equal(
            w.reshape(832, 200).sum(0), f[BASE + 184000 : BASE + 184200]
        )
        assert abs(f[BASE + 183000 : BASE + 183832]).max() <= 4096
        assert np.isin(
            np.bitwise_count(f[BASE : BASE + 26].view(np.uint32)), [0, 6]
        ).all()
    return dict(
        hit=hits.reshape(-1, 16).sum(1).tolist(),
        silent=sum(not x[0] for x in results),
        group=margin(1),
        overlap=margin(2),
        peer=int(np.count_nonzero(tips)),
        eff=int(np.count_nonzero(w)),
        distinct=len(set(x[0] for x in results)),
    ), hits


def run(core, seed, mode):
    core.MODE = mode
    rows = course(seed)
    rng = random.Random(seed)
    with (ROOT / "corpus/train.txt").open("rb") as f:
        f.seek(6500000 + seed * 128)
        text = f.read(16384)
    with core.Network(seed=seed) as net:
        last = None
        for epoch in range(9):
            if epoch:
                net.pulses(
                    list(_frames(text[2048 * (epoch - 1) : 2048 * epoch])),
                    readout=False,
                )
                seq = [
                    e for q, a in rng.sample(rows[0], 64) for e in demonstration(q, a)
                ]
                net.pulses(seq, readout=False)
            if epoch not in (0, 1, 2, 4, 8):
                continue
            net.audit()
            d, h = measure(core, net, mode, rows, seed)
            if last is not None:
                d.update(
                    lost=int((last[:64] & ~h[:64]).sum()),
                    gained=int((~last[:64] & h[:64]).sum()),
                )
            last = h
            print(
                seed,
                "next" if mode else "v25",
                epoch,
                net.time,
                json.dumps(d),
                flush=True,
            )
        if mode:
            for label, switch in [
                ("noPeer", mode + b"#define CUT_PEER 1\n"),
                ("noNew", b""),
            ]:
                d, h = measure(core, net, switch, rows, seed)
                print(seed, label, 8, net.time, json.dumps(d), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="drn-fifth-") as tmp:
        core = build(tmp)
        for m in (b"", NEW):
            parity(core, m)
        for seed in (17, 41, 83):
            for m in (b"", NEW):
                run(core, seed, m)
