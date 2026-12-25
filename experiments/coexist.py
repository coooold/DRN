"""Matched mixed exposures on disposable synthetic networks only."""

import argparse
import random
import tempfile

from fifth import BASE, ROOT, build, clone, interface, parity
from generations import feed

from drn.materials import TRAIN, panel, read_examples

LINK = BASE + 487000
CONFIG = {
    "base": b"",
    "shunt": b"#define SHUNT 1\n",
    "both": b"#define SHUNT 1\n#define FORWARD 1\n#define REVERSE 1\n",
}
CONFIG["protect"] = CONFIG["both"] + b"#define PROTECT 1\n"
CONFIG["local"] = CONFIG["protect"] + b"#define DENDRITES 1\n"


CONFIG["no_exchange"] = CONFIG["shunt"] + b"#define DENDRITES 1\n"


def prepare(tmp, fifths=1):
    c = build(tmp, fifths)
    p = c.ROOT / "association.metal"
    s = p.read_text()
    orig = (ROOT / "drn/association.metal").read_text()
    layer = orig[
        orig.index("#ifndef NO_COLONY") : orig.index(
            "    // Read after the population update."
        )
    ]
    s = (
        s[: s.index("#ifdef ENSEMBLE")]
        + layer
        + s[s.index("    // Read after the population update.") :]
    )
    # Wide compact synapses extend through 532800; keep proposal tags outside.
    link_offset = 487000 if fifths == 1 else 635000
    s = s.replace(
        "    bool external=",
        f"    constexpr uint links=11225688u+{link_offset}u;\n    bool external=",
    )
    s = s.replace(
        "        if(external && field[484]) {",
        """#ifdef REVERSE
        if(external && field[links+1]==int(mi)+1 && field[links]!=int(mi)+1){
            advised=true;
            if(!pool)field[links+3]++;
        }
#endif
        if(external && field[484]) {""",
    )
    s = s.replace("        current+=aux[100u+k]/256;", "")
    s = s.replace(
        "    peak=simd_max(peak);\n    uint ties=",
        (ROOT / "experiments/reciprocal.metal").read_text()
        + "\n    peak=simd_max(peak);\n    uint ties=",
    )
    assert "maxOld" in s
    p.write_text(s)
    p = c.ROOT / "colony.metal"
    p.write_text(
        (ROOT / "drn/colony.metal")
        .read_text()
        .replace(
            "            int tutor=",
            """#ifdef FORWARD
            if(h && field[links]==int(actual)+1 && field[links+1]!=int(actual)+1 && !direct){
#ifndef PROTECT
                direct=true;
#endif
                field[links+4+g]++;
            }
#endif
            int tutor=""",
        )
    )
    p.write_text(
        p.read_text().replace(
            "            lesson3[lane]=lesson;",
            """
#ifdef PROTECT
            // A reliable alternative reduces the local error budget.
            if(h && field[links]==int(actual)+1)
                rate3[lane]=min(rate3[lane],1);
#endif
            lesson3[lane]=lesson;""",
        )
    )
    p = c.ROOT / "develop.metal"
    p.write_text(
        (ROOT / "drn/develop.metal")
        .read_text()
        .replace(
            "        curr[b]=clamp(newX[i]-inhibition/1024,-768,768);",
            """
        int charge=newX[i]-inhibition/1024;
#ifdef DENDRITES
        // Local branch coincidence. Persistent coactivity, not external
        // labels, changes the gain of a heterogeneous subset of dendrites.
        uint partner=(i+32u*(1u+mix32(i)%25u))%832u;
        if(mix32(i+127u)&1u)
            charge=charge*clamp(128+newX[partner],0,256)/128;
#endif
        curr[b]=clamp(charge,-768,768);""",
        )
    )
    return c


def data(seed, rounds):
    rng = random.Random(seed)
    pool = [
        (q, a) for q, a in read_examples(TRAIN / "clear.jsonl") if len(a) in (2, 4, 5)
    ]
    old = [row for row in pool if "?" not in row[0]]
    warm = [row for row in pool if "?" in row[0]]
    rng.shuffle(old)
    rng.shuffle(warm)
    mix = []
    for _ in range(rounds):
        mix.extend(rng.sample(pool, len(pool)))
    groups = panel("clear")
    sets = [
        ("review_repeat", "review_completion"),
        ("review_color", "review_place"),
        ("repeat_wording", "new_wording", "new_clue"),
        ("repeat_material", "new_material"),
        ("color_binding", "place_binding"),
    ]
    tests = [
        [r for k in keys for r in groups[k] if len(r[1]) in (4, 5)] for keys in sets
    ]
    tests.append([r for rows in groups.values() for r in rows if len(r[1]) == 6])
    assert all(set(rows) <= set(pool) for rows in tests[:2])
    assert not {q for q, a in pool} & {q for rows in tests[2:] for q, a in rows}
    long_words = [(q, a) for q, a in panel("legacy")["repeat"] if len(a) >= 6]
    assert long_words and not {q for q, a in pool} & {q for q, a in long_words}
    tests.append(long_words)
    print("sizes", len(old), len(warm), len(mix), list(map(len, tests)), flush=True)
    return tests, old, warm, mix


def exam(c, n, mode, tests):
    with clone(c, n, mode + b"#define FREEZE_AFFERENTS 1\n") as t:
        scores = []
        for rows in tests:
            out = [interface(t, q)[0] for q, a in rows]
            scores.append(
                (
                    sum(x == a for x, (_, a) in zip(out, rows)),
                    sum(x[:1] == a[0] for x, (_, a) in zip(out, rows)),
                    sum(len(x) == len(a) for x, (_, a) in zip(out, rows)),
                )
            )
        t.audit()
        return scores


def run(c, args):
    tests, old, warm, mix = data(args.seed, 0 if args.expanded else args.rounds)
    if args.expanded:
        from expanded_mix import expand

        tests, mix = expand(old, warm, tests, args.seed)
    off = b"#define NO_COLONY 1\n"
    c.MODE = off
    with c.Network(seed=args.seed) as n:
        for i in range(0, len(old), 32):
            feed(n, old[i : i + 32])
        print("old", exam(c, n, off, tests[:1]), flush=True)
        with clone(c, n, b"") as shared:
            for i in range(0, len(warm), 32):
                feed(shared, warm[i : i + 32])
            print("start", exam(c, shared, b"", tests), flush=True)
            for label in args.modes:
                mode = CONFIG[label]
                with clone(c, shared, mode) as t:
                    for i in range(0, len(mix), 32):
                        feed(t, mix[i : i + 32])
                        if i + 32 in (
                            (3072, 6144) if args.expanded else (1024, 3392)
                        ) or i + 32 >= len(mix):
                            t.audit()
                            print(
                                label,
                                min(i + 32, len(mix)),
                                exam(c, t, mode, tests),
                                t.state["field"][LINK + 3 : LINK + 7].tolist(),
                                flush=True,
                            )
                    for cut in ["OLD", "NEW"]:
                        print(
                            label,
                            cut,
                            exam(c, t, mode + f"#define CUT_{cut} 1\n".encode(), tests),
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seed", type=int, default=4157)
    p.add_argument(
        "--modes", nargs="+", choices=list(CONFIG), default=["local", "base"]
    )
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        c = prepare(tmp)
        parity(c, CONFIG[args.modes[0]])
        run(c, args)
