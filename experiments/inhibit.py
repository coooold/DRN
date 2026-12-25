"""Disposable 1/5 structural assays, no live model writes."""

import argparse
import re
import tempfile

import numpy as np
from coexist import BASE, ROOT, clone, data, feed, interface, prepare
from expanded_mix import expand

from drn.instruct import stimulus

IP = b"#define IP 1\n"
FREEZE = b"#define FREEZE_AFFERENTS 1\n"


# Wide disposable layout: 200 x 1664 synapses at 200000, followed by
# 100 x 832 rounding tails, release, then two packed triangular rows.
WIDE_ROW = 832 * 833
WIDE_START = 640000
WIDE_END = WIDE_START + 2 * WIDE_ROW


def wide_compact(source):
    slot = "(addr<116000u?72000u+addr:264000u+addr)"
    assert source.count(slot) == 2
    source = source.replace(slot, f"({WIDE_START}u+addr)")
    # Each dot fits int32, but the difference of opposite signs may not.
    # Saturate only where the subsequent clamp already fixes the result.
    source = source.replace("simd_sum(matched)-simd_max(alternate)",
                            "max(0,simd_sum(matched))-simd_max(alternate)")
    source = source.replace("strongest-simd_sum(ownMin)",
                            "strongest-max(-4194304,simd_sum(ownMin))")
    sizes = {416: 832, 832: 1664, 440000: 540000, 485000: 630000,
             490000: WIDE_START + WIDE_ROW}
    return re.sub(r"\b(416|832|440000|485000|490000)(?=u?\b)",
                  lambda m: str(sizes[int(m[1])]), source)


def build(tmp, fifths=1, precision="A"):
    c = prepare(tmp, fifths)
    # Second FP32 tile rows in the disposable network only.
    c.a.FIELD_SIZE = BASE + (663472 if fifths == 1 else WIDE_END)
    path = c.ROOT / "association.metal"
    s = path.read_text()
    refractory = "    if(act && ev.z==255u) {"
    assert s.count(refractory) == 1
    s = s.replace(refractory, refractory + """
#if defined(JOINT_CORRECTION) && !defined(FREEZE_AFFERENTS)
        for(uint k=lane;k<100u;k+=32u)field[past+160000u+k]=0;
#endif""")
    for mark, src in (
        ("    // LIVE_COLONY", "inhibitory"),
        ("        signals[k/32u]=x+y;", "interneurons"),
    ):
        assert s.count(mark) == 1
        s = s.replace(
            mark, (ROOT / f"experiments/{src}.metal").read_text() + "\n" + mark
        )
    path.write_text(s)
    path = c.ROOT / "develop.metal"
    s = path.read_text()
    s = s.replace(
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);",
    )
    # Shared input plasticity: read the opposite trace before this volley.
    begin = "        int nx=x,ny=y;"
    drive = "                ny+=w*drive/256;"
    finish = "        newX[i]=field[membrane+i]=clamp(nx,-640,640);"
    assert all(s.count(token) == 1 for token in (begin, drive, finish))
    s = s.replace(begin, begin + """
#ifdef SHARED_INPUT
        // Two local, leaky dendritic branches carry the centered random
        // currents of independent populations. No channel matching.
        uint branchS=past+36000u+i*8u;
        int2 tx=int2(field[branchS],field[branchS+1]);
        int2 ty=int2(field[branchS+2],field[branchS+3]);
        int2 sx=int2(0), sy=int2(0);
#endif""")
    s = s.replace(drive, drive + "\n" + (ROOT / "experiments/shared.metal").read_text())
    s = s.replace(finish, """#if defined(SHARED_INPUT) && !defined(FREEZE_AFFERENTS) && !defined(PROBE_PEER) && !defined(STATIC_INPUT)
        tx=tx*7/8+sx; ty=ty*7/8+sy;
        field[branchS]=tx.x;field[branchS+1]=tx.y;
        field[branchS+2]=ty.x;field[branchS+3]=ty.y;
#endif
""" + finish)
    # Snapshot the complete population before recurrent inputs are read.
    load = """        int x=field[membrane+i], y=field[membrane+416u+i];
        oldX[i]=x;oldX[416u+i]=y;"""
    entry = "    int normsLocal[2]={0,0};"
    end = "        } else if(!field[484]||field[484]>2)"
    assert all(s.count(token) == 1 for token in (entry, load, end))
    s = s.replace(entry, entry + """
#if defined(RECURRENT_INPUT) || defined(SLOW_FEATURE)
    constexpr uint recurrent=past+20000u;
    for(uint j=lane;j<832u;j+=32u)oldX[j]=field[membrane+j];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
#endif""")
    s = s.replace(load, """#if defined(RECURRENT_INPUT) || defined(SLOW_FEATURE)
        int x=oldX[i], y=oldX[416u+i];
#else
""" + load + "\n#endif")
    s = s.replace(end, (ROOT / "experiments/recurrent.metal").read_text() + end)
    charge = "        int charge=newX[i]-inhibition/1024;"
    assert s.count(charge) == 1
    s = s.replace(charge, charge + "\n" + (ROOT / "experiments/slow.metal").read_text())
    mark = "        curr[b]=clamp(charge,-768,768);"
    assert s.count(mark) == 1
    # Only change release into the existing readout and lateral learning.
    # The recurrent membrane and the stored state layout do not change.
    release = """
#ifdef NONLINEAR_RELEASE
        charge=charge*(2*abs(charge))/(128+abs(charge));
#endif
"""
    path.write_text(
        s.replace(mark, (ROOT / "experiments/basket.metal").read_text() + release + mark)
    )
    mark = "    int raw=abs(charge);"
    s = path.read_text()
    assert s.count(mark) == 1
    path.write_text(
        s.replace(
            mark,
            mark
            + "\n    int rawSigned=charge;\n"
            + (ROOT / "experiments/contrast.metal").read_text(),
        )
    )
    path = c.ROOT / "colony.metal"
    s = path.read_text()
    start = s.index("    for(uint h=0;h<2;h++)if(h?external:observed)")
    end = s.index("    threadgroup_barrier", s.index("field[q]=clamp(prior", start))
    # Replace proposals and credibility tracking, not the prediction,
    # normalization, synaptic update or peripheral readout.
    path.write_text(s[:start] + """
#ifdef LOCAL_OUTCOME
    if(lane<6u){
        uint h=lane/3u, g=lane%3u;
        if(h?external:observed){
            uint metric=trace3+40u*h;
            lesson3[lane]=int(h?mi:vi);
            rate3[lane]=12;
            field[metric+18u+g]++;
            field[metric+33u+g]++;
        }
    }
#else
""" + s[start:end] + "#endif\n" + s[end:])
    source = path.read_text()
    a = "    for(uint k=lane;k<200u;k+=32u)if(k<100u?observed:external){\n        float step3[3];"
    b = "            int err=clamp((who==int(k%100u)?1048576:0)-votes3[200u*g+k],-2097152,2097152);"
    assert source.count(a)==source.count(b)==1
    source = source.replace(a, (ROOT / "experiments/margin.metal").read_text() + a)
    path.write_text(source.replace(b, """#ifdef MARGIN_UPDATE
            uint slotM=3u*(k/100u)+g;
            int err=correctionM[slotM]*(int(who==int(k%100u))-int(opponentM[slotM]==int(k%100u)));
#else
""" + b + "\n#endif"))
    path = c.ROOT / "develop.metal"
    compact = (ROOT / "drn/compact.metal").read_text()
    compact = compact.replace("    // METRIC_UPDATE", (ROOT / "drn/metric.metal").read_text())
    if precision != "A":
        from precision import specialize
        compact = specialize(compact, precision)
    if fifths == 2:
        compact = wide_compact(compact)
    path.write_text("#ifdef COMPACT_LAYER\n" + compact + "#else\n" + path.read_text() + "\n#endif\n")
    return c


def train(t, rows):
    for j in range(0, len(rows), 32):
        feed(t, rows[j : j + 32])
    t.audit()


def repertoire(c, n, mode, tests):
    # Frozen measurements at the same peripheral boundary. Report response
    # diversity, not a classification score or proof of specialization.
    with clone(c, n, mode + FREEZE) as t:
        x = []
        for rows in tests[:5]:
            for q, _ in rows[:16]:
                t.pulses(stimulus(q), readout=False)
                x.append(t.state["field"][BASE + 485000 : BASE + 485832].copy())
        x = np.array(x, dtype=float)
        x -= x.mean(axis=0)
        gram = x @ x.T
        print(
            "effective dimension",
            round(float(np.trace(gram) ** 2 / max(1, (gram**2).sum())), 2),
            flush=True,
        )
        t.audit()


def exam(c, n, mode, tests, ref=None):
    before = n.state["field"][BASE : BASE + 18000].copy()
    with clone(c, n, mode + FREEZE) as t:
        hits = []
        stats = []
        for rows in tests:
            answers = [interface(t, q)[0] for q, a in rows]
            pairs = list(zip(answers, [a for q, a in rows], strict=True))
            mask = np.array([x == a for x, a in pairs])
            hits.append(mask)
            stats.append(
                [
                    int(mask.sum()),
                    sum(x[:1] == a[0] for x, a in pairs),
                    sum(len(x) == len(a) for x, a in pairs),
                ]
            )
        t.audit()
        np.testing.assert_array_equal(before, t.state["field"][BASE : BASE + 18000])
    print(
        "scores",
        stats,
        "kept",
        [int((x & y).sum()) for x, y in zip(hits, ref or [])],
        flush=True,
    )
    if len(tests) > 2:
        repertoire(c, n, mode, tests)
    return hits


def micro(n):
    f = n.state["field"][BASE:]
    if f[16000]:
        print(
            "contrast norms",
            np.percentile(
                np.linalg.norm(f[15000:15832].reshape(26, 32), axis=1), [10, 50, 90]
            )
            .round()
            .tolist(),
            "contrast fraction",
            round(float(f[17000:17832].sum() / max(1, f[12000:12832].sum())), 4),
            flush=True,
        )
    if f[12000:12832].any():
        w = f[2000:8656]
        rates = f[1000:1832] / 16384
        print(
            "basket contacts/quantiles",
            int((w > 0).sum()),
            np.percentile(w, [10, 50, 90]).tolist(),
            "activity",
            np.percentile(rates, [10, 50, 90]).round(3).tolist(),
            "inhibited",
            round(float(f[13000:13832].sum() / f[12000:12832].sum()), 4),
            flush=True,
        )
    w = f[:200].reshape(2, 100)
    print(
        "IP active/mean/max",
        [(int((x > 0).sum()), round(float(x.mean()), 2), int(x.max())) for x in w],
        "shunted",
        round(float(f[500:600].sum() / max(1, f[400:500].sum())), 4),
        flush=True,
    )


def exposure(n):
    f = n.state["field"]
    return np.array([
        [m[:9].sum(), m[9:18].sum(), m[18:21].sum(), m[33:36].sum()]
        for i in (BASE + 373000, BASE + 373040)
        for m in [f[i:i+36]]
    ])


def transition(c, seed, old, warm, tests):
    """Separate early transfer from immediate competition at readout."""
    off = b"#define NO_COLONY 1\n"
    for history in (False, True):
        c.MODE = off
        with c.Network(seed=seed) as n:
            if history:
                train(n, old)
            ref = exam(c, n, off, tests[:2])
            with clone(c, n, b"") as t:
                train(t, warm[:128])
                print("history", history, 128, flush=True)
                exam(c, t, b"", tests[:2], ref)
                if history:
                    train(t, warm[128:])
                    for cut in ("", "NEW", "OLD"):
                        mode = f"#define CUT_{cut} 1\n".encode() if cut else b""
                        print("warm cut", cut, flush=True)
                        exam(c, t, mode, tests[:2], ref)


PRIOR_SETS = ("none", "S", "M", "P", "SM", "SP", "MP", "SMP")


def prior_mode(mode, active):
    return mode if active is None else mode + b"".join(
        f"#define HOLD_{site} 1\n".encode() for site in "SMP" if site not in active
    )


def check_prior(prior, active):
    if active is not None:
        f = prior.state["field"][BASE:]
        for site, spans in {"S": [(200000, 283200)],
                            "M": [(283200, 366400), (440000, 481600)],
                            "P": [(72000, 188000), (380000, 437472),
                                  (490000, 663472)]}.items():
            assert any(f[a:b].any() for a, b in spans) == (site in active), site


def efficiency(c, args, old, warm, tests):
    """Compare identical new examples after a prior course vs equal elapsed silence."""
    from collections import Counter
    from drn.instruct import REST, demonstration

    ticks = sum(len(demonstration(q, a)) for q, a in old[:128])
    # A fixed disjoint question set and the independently held combinations.
    groups = (warm[128:192], tests[4])
    assert not {q for q, _ in old[:128] + warm[:128]} & {
        q for group in groups for q, _ in group
    }
    for label in args.modes:
        mode = MODES[label]
        active = getattr(args, "prior_plastic", None)
        for history in (("quiet", "prior") if active is None else ("prior:" + active,)):
            # Diagnostic ablation only. No weights are erased. From the first
            # new exposure on all groups have exactly the same learning rule.
            c.MODE = prior_mode(mode, active)
            with c.Network(seed=args.seed) as prior:
                if history == "quiet":
                    prior.pulses([REST] * ticks, readout=False)
                else:
                    train(prior, old[:128])
                assert prior.time == ticks
                check_prior(prior, active)
                with clone(c, prior, mode) as n:
                    previous = 0
                    for count in (0, 16, 64, 128):
                        if count:
                            train(n, warm[previous:count])
                        previous = count
                        hits = []
                        for group in groups:
                            with clone(c, n, mode + FREEZE) as t:
                                outputs = [interface(t, q)[0] for q, _ in group]
                                hits.append(sum(x == a for x, (_, a) in zip(outputs, group, strict=True)))
                        if history != "quiet" and count in (0, 128):
                            # Score the taught old items independently, without changing training.
                            with clone(c, n, mode + FREEZE) as t:
                                old_mask = np.array([interface(t, q)[0] == a for q, a in old[:128]])
                            if count == 0:
                                acquired = old_mask
                            print(label, history, count, "old exact/retained",
                                  old_mask.sum(), (old_mask & acquired).sum(), flush=True)
                        # The last group is the balanced binding panel. Labels stay offline.
                        correct = {a for x, (_, a) in zip(outputs, groups[-1], strict=True) if x == a}
                        print(label, args.seed, history, count, "held/binding", *hits,
                              "distinct correct bindings", len(correct),
                              "most frequent outputs", Counter(outputs).most_common(3), flush=True)


def metric_range(n):
    """Unpack FP32 tile rows read-only; never repair the trajectory."""
    f = n.state["field"][BASE:].view(np.float32)
    if len(f) == WIDE_END:
        width = 832
        first, second = f[WIDE_START:].reshape(2, WIDE_ROW)
    else:
        assert len(f) == 663472
        width = 416
        first = np.concatenate((f[72000:188000], f[380000:437472]))
        second = f[490000:663472]
    blocks = np.stack((first.reshape(-1, 2), second.reshape(-1, 2)), axis=1)
    if not np.isfinite(blocks).all():
        return False
    i, j = np.tril_indices(width)
    matrix = np.empty((width, width, 2, 2))
    matrix[i, j] = blocks
    matrix[j, i] = blocks.transpose(0, 2, 1)
    matrix = matrix.transpose(0, 2, 1, 3).reshape(2*width, 2*width) + np.eye(2*width)
    skew = abs(matrix - matrix.T).max()
    values = np.linalg.eigvalsh((matrix + matrix.T) * .5)
    print("metric eigen range", values[0], values[-1], "nonpositive",
          (values <= 0).sum(), "skew", skew, flush=True)
    return values[0] > 0 and skew == 0


def screen(c, args, old, warm, mix, tests):
    """Short natural-language curriculum, with exact per-item intersections."""
    sequence = args.screen in ("sequence", "extended", "curve", "scale")
    if args.screen == "wide" or sequence:
        panels = [old[:128], warm[:128], *tests[2:5]]
    else:
        panels = [old[:24], warm[:24], *(rows[:24] for rows in tests[2:])]
    print("panels", list(map(len, panels)), flush=True)

    def score(n, mode, groups, *, detail=False):
        from collections import Counter
        hits = []
        with clone(c, n, mode + FREEZE) as t:
            for rows in groups:
                answers = [interface(t, q)[0] for q, _ in rows]
                mask = np.array([x == a for x, (_, a) in zip(answers, rows, strict=True)])
                if detail:
                    # Entirely post hoc: no changes to the autonomous response,
                    # test order, exact scoring or training trajectory.
                    refs = [a for _, a in rows]
                    length = len(refs[0])
                    assert all(len(a) == length for a in refs)
                    pairs = list(zip(answers, refs, strict=True))
                    prefix = [sum(x[:j] == a[:j] for x, a in pairs)
                              for j in range(1, length + 1)]
                    starts = [sum(x[:2] == a[j:j+2] for x, a in pairs)
                              for j in range(length - 1)]
                    print("held length", length, "prefix", *prefix, "initial bigram at", *starts,
                          "short/equal/long", sum(len(x) < length for x in answers),
                          sum(len(x) == length for x in answers),
                          sum(len(x) > length for x in answers), flush=True)
                if rows is tests[4]:
                    print("binding", int(mask.sum()), "distinct correct answers",
                          len({x for x, ok in zip(answers, mask) if ok}),
                          "top", Counter(answers).most_common(2), flush=True)
                hits.append(mask)
        return hits

    for label in args.modes:
        mode = c.MODE = MODES[label]
        with c.Network(seed=args.seed) as n:
            if label == "sparse":
                n.state["field"][BASE + 373091] = 511
            train(n, old[:128])
            first = score(n, mode, panels[:1])[0]
            train(n, warm[:128])
            early = score(n, mode, panels[:2])
            if sequence:
                print(label, "before mix", end=" ", flush=True)
                score(n, mode, [tests[4]])
            print(label, args.seed, "before mix", first.sum(), *(x.sum() for x in early))
            previous = 0
            budgets = {"curve": (192, 512, 1024), "extended": (512,),
                       "scale": (512, 1024, 2048, 3072)}
            if args.screen == "scale":
                limit = getattr(args, "limit", 3072)
                if limit > len(mix):
                    raise ValueError("scale limit exceeds distinct mixed examples")
                budgets["scale"] += tuple(k for k in (6144, 12288) if k <= limit)
            for count in budgets.get(args.screen, (192,)):
                train(n, mix[previous:count])
                previous = count
                if args.screen in ("curve", "scale"):
                    print(label, args.seed, "mixed", count, "ticks", n.time, flush=True)
                if args.screen == "scale" and b"#define FIT_WIDTH " in mode:
                    if not metric_range(n):
                        print("stop: indefinite or asymmetric metric", flush=True)
                        break
                if sequence:
                    print(label, "after mix isolated", end=" ", flush=True)
                    score(n, mode, [tests[4]])
                end = score(n, mode, panels)
                print(label, args.seed, "end", *(x.sum() for x in end),
                      "kept", (first & early[0] & end[0]).sum(),
                      (early[1] & end[1]).sum(), flush=True)
                if sequence:
                    with clone(c, n, mode + FREEZE) as t:
                        pairs = [(interface(t, q)[0], a) for rows in tests[5:]
                                 for q, a in rows[:24]]
                    print(label, "exact by length 4/5/6/7 (24 each)",
                          *(sum(x == a for x, a in pairs if len(a) == length)
                            for length in range(4, 8)), flush=True)
                    print(label, "prefix", *[sum(x[:k] == a[:k] for x, a in pairs)
                                              for k in (1, 2, 3, 4)],
                          "exact", sum(x == a for x, a in pairs), "n", len(pairs), flush=True)
                    if args.screen == "scale":
                        # Independent copy so the short panel and its order remain unchanged.
                        full = score(n, mode, tests[5:], detail=True)
                        print(label, "full exact 4/5/6/7 (96 each)",
                              *(x.sum() for x in full), flush=True)


def run(c, args):
    tests, old, warm, _ = data(args.seed, 0)
    tests, mix = expand(old, warm, tests, args.seed)
    if args.screen == "efficiency":
        return efficiency(c, args, old, warm, tests)
    if args.screen:
        return screen(c, args, old, warm, mix, tests)
    if args.transition:
        return transition(c, args.seed, old, warm, tests)
    off = b"#define NO_COLONY 1\n"
    c.MODE = off
    with c.Network(seed=args.seed) as n:
        train(n, old)
        oldhit = exam(c, n, off, tests[:1])
        with clone(c, n, b"") as start:
            train(start, warm)
            print("warm exposure", exposure(start).tolist(), flush=True)
            newhit = exam(c, start, b"", tests, oldhit)
            ref = [oldhit[0], newhit[1]]
            for label in args.modes:
                mode = MODES[label]
                with clone(c, start, mode) as t:
                    if label == "sparse":
                        t.state["field"][BASE + 373091] = 511
                    before = exposure(t)
                    for i in range(0, args.limit, 3072):
                        stop = min(i + 3072, args.limit)
                        train(t, mix[i:stop])
                        if label in ("ip", "basket", "contrast"):
                            micro(t)
                        if stop in (256, 3072, 6144, args.limit):
                            print(label, stop, "exposure", (exposure(t)-before).tolist(), flush=True)
                            exam(c, t, mode, tests, ref)
                    for cut in args.cuts:
                        print(label, "cut", cut, flush=True)
                        exam(c, t, mode + f"#define CUT_{cut} 1\n".encode(), tests, ref)


MODES = {
    "contrast": b"#define BASKET 1\n#define CONTRAST 1\n",
    "base": b"",
    "compact": b"#define COMPACT_LAYER 1\n",
    "compact_only": b"#define COMPACT_LAYER 1\n#define CUT_OLD 1\n",
    "feature": b"#define NONLINEAR_RELEASE 1\n",
    "recur": b"#define NONLINEAR_RELEASE 1\n#define RECURRENT_INPUT 1\n",
    "slow": b"#define NONLINEAR_RELEASE 1\n#define SLOW_FEATURE 1\n",
    "sparse": b"",
    "direct": b"#define LOCAL_OUTCOME 1\n",
    "ip": IP,
    "basket": IP + b"#define BASKET 1\n#define VALIDATED 1\n",
}
MODES["compact_power"] = MODES["compact"] + b"#define LOCAL_POWER 1\n"
MODES["compact_orth"] = MODES["compact"] + b"#define COMMON_ORTH 1\n"
MODES["compact_predict"] = MODES["compact"] + b"#define PREDICTIVE_WRITE 1\n"
MODES["compact_feedback"] = MODES["compact_predict"] + b"#define MOTOR_RESIDUAL 1\n"
MODES["compact_decor"] = MODES["compact_feedback"] + b"#define LOCAL_DECOR 1\n"
MODES["compact_radial"] = MODES["compact_decor"] + b"#define RADIAL_RELEASE 1\n"
MODES["compact_gain"] = MODES["compact_radial"] + b"#define SHARED_GAIN 1\n"
MODES["compact_linear"] = MODES["compact_gain"] + b"#define LINEAR_DRIVE 1\n"
MODES["compact_square"] = MODES["compact_linear"] + b"#define QUADRATIC_RELEASE 1\n"
MODES["compact_metric"] = MODES["compact_square"] + b"#define FIT_WIDTH 416u\n"
MODES["compact_whiten"] = MODES["compact_linear"] + b"#define FIT_WIDTH 416u\n"
MODES["compact_leak"] = MODES["compact_whiten"] + b"#define PREDICT_LEAK_ONLY 1\n"
MODES["compact_dual"] = MODES["compact_leak"].replace(
    b"#define MOTOR_RESIDUAL 1\n", b"#define BOTH_PERIPHERIES 1\n"
)
MODES["compact_solo"] = MODES["compact_dual"] + b"#define CUT_OLD 1\n"
MODES["compact_simple"] = MODES["compact_solo"] + b"#define DIRECT_LOCAL 1\n"
MODES["compact_rms"] = MODES["compact_simple"] + b"#define INSTANT_GAIN 1\n"
MODES["compact_split"] = MODES["compact_rms"] + b"#define SPLIT_PAIR 1\n"
MODES["compact_peer"] = MODES["compact_split"] + b"#define PEER_PRODUCT 1\n"
MODES["compact_independent"] = MODES["compact_split"] + b"#define INDEPENDENT_CURRENTS 1\n"
MODES["compact_local"] = MODES["compact_split"] + b"#define LOCAL_CURRENTS 1\n"
MODES["compact_turn"] = MODES["compact_independent"] + b"#define LOCAL_TURN 1\n"
MODES["compact_step"] = MODES["compact_local"] + b"#define MOTOR_STEP 1\n"
MODES["compact_pair"] = MODES["compact_step"] + b"#define PAIR_INVARIANTS 1\n"
MODES["compact_counter"] = MODES["compact_pair"] + b"#define MOTOR_COUNTERTURN 1\n"
MODES["compact_matched"] = MODES["compact_counter"] + b"#define MATCHED_TURN 1\n"
MODES["compact_rise"] = MODES["compact_matched"] + b"#define RISING_LEAK 1\n"
MODES["compact_fit"] = MODES["compact_metric"] + b"#define METRIC_LMS 1\n"
MODES["compact_fit32"] = MODES["compact_square"] + b"#define FIT_WIDTH 16u\n#define METRIC_LMS 1\n"
MODES["compact_fit416"] = MODES["compact_square"] + b"#define FIT_WIDTH 208u\n#define METRIC_LMS 1\n"
MODES["compact_prob"] = MODES["compact_square"] + b"#define MOTOR_PROBABILITY 1\n"
MODES["compact_agree"] = MODES["compact_linear"] + b"#define LOCAL_AGREEMENT 1\n"
MODES["compact_half"] = MODES["compact_linear"] + b"#define HALF_REQUEST 1\n"
MODES["compact_both"] = MODES["compact_predict"] + b"#define BOTH_PERIPHERIES 1\n"
MODES["compact_signed"] = MODES["compact"] + b"#define SIGNED_COMPACT 1\n"
MODES["compact_joint"] = MODES["compact_signed"] + b"#define JOINT_CORRECTION 1\n"
MODES["margin"] = MODES["slow"] + b"#define MARGIN_UPDATE 1\n"
MODES["shared"] = MODES["margin"] + b"#define SHARED_INPUT 1\n"
MODES["variance"] = MODES["slow"] + b"#define VARIANCE_ONLY 1\n"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    assay = p.add_mutually_exclusive_group()
    assay.add_argument("--transition", action="store_true")
    assay.add_argument("--screen", choices=("small", "wide", "sequence", "efficiency", "curve", "extended", "scale"))
    p.add_argument("--seed", type=int, default=9137)
    p.add_argument("--limit", type=int, choices=(256, 3072, 6144, 12288))
    p.add_argument("--modes", nargs="+", choices=list(MODES))
    p.add_argument("--cuts", nargs="*", default=["IP", "OLD", "NEW"])
    p.add_argument("--prior-plastic", choices=PRIOR_SETS)
    p.add_argument("--fifths", type=int, choices=(1, 2), default=1)
    p.add_argument("--precision", choices=("A", "B", "C", "D"), default="A")
    args = p.parse_args()
    if args.precision != "A":
        if args.fifths != 1 or args.screen != "scale" or args.modes != ["compact_rise"]:
            p.error("precision assays require 1/5 --screen scale --modes compact_rise")
        print("precision", args.precision, flush=True)
    if args.fifths == 2:
        if args.screen != "scale" or args.modes != ["compact_rise"]:
            p.error("2/5 requires --screen scale --modes compact_rise")
        MODES["compact_rise"] = MODES["compact_rise"].replace(
            b"FIT_WIDTH 416u", b"FIT_WIDTH 832u")
    if args.limit is None:
        args.limit = 3072 if args.screen == "scale" else 12288
    if args.screen == "scale" and args.limit < 3072:
        p.error("--screen scale requires at least 3072 examples")
    if args.prior_plastic and (args.screen != "efficiency" or not args.modes or
                               not set(args.modes) <= {"compact_split", "compact_peer"}):
        p.error("--prior-plastic requires efficiency with compact_split or compact_peer")
    if not args.modes:
        args.modes = ["base", "feature"] if args.screen else ["ip"]
    if not args.screen and any(m.startswith("compact") for m in args.modes):
        p.error("compact modes require --screen and fresh in-memory training")
    with tempfile.TemporaryDirectory() as tmp:
        c = build(tmp, args.fifths, args.precision)
        run(c, args)
