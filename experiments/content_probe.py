"""Offline character decodability on disjoint words and prompt forms."""
import argparse
import tempfile

import numpy as np
from inhibit import PRIOR_SETS, prior_mode, check_prior
from inhibit import BASE, FREEZE, MODES, build, clone, data, expand, interface, stimulus, train
from drn.core import symbol


def decode(x, labels, forms, folds=3):
    # Center and regularize using only the fitting fold. Never feed predictions back.
    out = np.empty_like(labels)
    for fold in range(folds):
        test = forms % folds == fold
        if not test.any():
            continue
        a, b = x[~test], x[test]
        mean = a.mean(0)
        a, b = a - mean, b - mean
        gram = a @ a.T
        ridge = max(1e-8, 0.1 * gram.trace() / len(a))
        y = np.eye(100)[labels[~test]].reshape(len(a), -1)
        pred = b @ a.T @ np.linalg.solve(gram + ridge * np.eye(len(a)), y - y.mean(0))
        out[test] = (pred + y.mean(0)).reshape(len(b), -1, 100).argmax(2)
    return out


def binding_report(rows, states, answers):
    """Decode whole bindings within each balanced panel, not between prompt types."""
    from collections import Counter
    from drn.materials import panel

    groups = panel("clear")
    for key in ("color_binding", "place_binding"):
        members = set(groups[key])
        ids = [i for i, row in enumerate(rows) if row in members]
        targets = [rows[i][1] for i in ids]
        assert set(Counter(targets).values()) == {5}
        _, labels = np.unique(targets, return_inverse=True)
        folds = np.empty(len(ids), int)
        for label in np.unique(labels):
            folds[labels == label] = np.arange(5)
        print(key, len(ids), "full response", sum(answers[i] == rows[i][1] for i in ids),
              "most frequent", Counter(answers[i] for i in ids).most_common(2))
        for name, values in states:
            x = values[ids]
            hits = decode(x, labels[:, None], folds, 5).ravel() == labels
            variation = np.linalg.norm(x - x.mean(0)) / max(1., np.linalg.norm(x))
            print(name, "decoded", hits.sum(), "relative variation", round(variation, 4))


def probe(c, mode, seed, bindings=False):
    groups, old, warm, _ = data(seed, 0)
    groups, mix = expand(old, warm, groups, seed)
    if bindings:
        rows = groups[4].copy()
        np.random.default_rng(3409).shuffle(rows)
    else:
        rows = sum(groups[5:], [])
        forms = np.arange(len(rows)) % 6
        assert len({a for q, a in rows}) == 384
        assert len({(f, q[:-len(a)]) for f, (q, a) in zip(forms, rows)}) == 6
        labels = np.array([[symbol(a[k]) for k in (0, 1, -1)] for q, a in rows])
    # Observe the actual signed projection and rectified current before fusion.
    path = c.ROOT / "colony.metal"
    code = path.read_text()
    mark = "        aux[k]=max(0,out3)/(selected==3u?48:16);"
    assert code.count(mark) == 1
    path.write_text(code.replace(mark, mark + """
#ifdef CONTENT_PROBE
        field[past+70000u+k-100u]=out3;
        field[past+70100u+k-100u]=aux[k];
#endif"""))
    c.MODE = mode
    with c.Network(seed=seed) as n:
        for batch in (old[:128], warm[:128], *([] if bindings else [mix[:192]])):
            train(n, batch)
        with clone(c, n, mode + FREEZE + b"#define CONTENT_PROBE 1\n") as t:
            f = t.state["field"][BASE:]
            states, currents = [], []
            for q, _ in rows:
                t.pulses(stimulus(q), readout=False)
                states.append([f[i:i+832].copy() for i in (190000, 485000)])
                currents.append(f[70000:70200].copy())
            mem, release = np.asarray(states, float).transpose(1, 0, 2)
            raw, drive = np.split(np.asarray(currents, float), 2, axis=1)
            weights = f[283200:366400].reshape(100, 832)
            perm = np.random.default_rng(7103).permutation(832)
            x = release[:, perm]
            shuffled = x @ weights.astype(float).T
        with clone(c, n, mode + FREEZE) as t:
            answers = [interface(t, q)[0] for q, _ in rows]
    states = (("prior", np.zeros((len(rows), 1))), ("membrane", mem),
                    ("release", release), ("shuffled", shuffled),
                    ("projection", raw), ("motor", drive))
    if bindings:
        return binding_report(rows, states, answers)
    # Matching 288-word fitting folds. Keep prompt forms balanced in both splits.
    lengths = np.array([len(a) for _, a in rows])
    mixed = (np.arange(len(rows)) // 6) % 4
    for name, x in states:
        if name in ("membrane", "release", "prior"):
            for group, ids in (("mixed lengths", mixed), ("held length", lengths)):
                hits = decode(x, labels, ids, 4) == labels
                print(name, group, "first second last", hits.sum(0), "first by length",
                      hits[:, 0].reshape(4, 96).sum(1))
        hits = decode(x, labels, forms) == labels
        print(name, "first second last", hits.sum(0), "first by length",
              hits[:, 0].reshape(4, 96).sum(1))
    exact = np.array([x == a for x, (_, a) in zip(answers, rows, strict=True)])
    # Score only completed autonomous outputs. Every held word has >=4 letters.
    for k in range(1, 5):
        eligible = [(x, a) for x, (_, a) in zip(answers, rows, strict=True)
                    if x[:k-1] == a[:k-1]]
        stopped = sum(len(x) < k for x, a in eligible)
        correct = sum(x[:k] == a[:k] for x, a in eligible)
        print("prefix", k, "correct", correct, "stopped", stopped,
              "wrong", len(eligible) - stopped - correct)
    from collections import Counter
    seen = {a for _, a in old[:128] + warm[:128] + mix[:192]}
    print("outputs", len(answers), "distinct", len(set(answers)),
          "in trained answers", sum(x in seen for x in answers),
          "most frequent", Counter(answers).most_common(5))
    print("exact by length 4..7", exact.reshape(4, 96).sum(1))
    print("unique motor peak", ((drive.argmax(1) == labels[:, 0]) &
          ((drive == drive.max(1, keepdims=True)).sum(1) == 1)).sum(),
          "spoken first", sum(x[:1] == a[0] for x, (_, a) in zip(answers, rows)),
          "exact", exact.sum())


def correlation_report(x, y, z, report):
    """One forward pass through recorded training releases, no test feedback."""
    for width in (1, 32, 208, 416, 832):
        m = np.tile(np.eye(width), (832 // width, 1, 1))
        w = np.zeros((832, 100))
        for a, target in zip(x, y, strict=True):
            u = a.reshape(-1, width)
            v = np.einsum("ijk,ik->ij", m, u)
            local = np.einsum("ij,ij->i", v, u)
            gain = v.ravel() / (.2 + local.sum())
            w += gain[:, None] * (target - a @ w)[None, :]
            m -= np.einsum("ij,ik->ijk", v / (.2 + local[:, None]), v)
        report(f"width {width}", z @ w)
    direct = np.linalg.solve(x.T @ x + .2 * np.eye(832), x.T @ y)
    report("direct", z @ direct)
    print("max deviation", abs(w - direct).max())


def interaction_report(examples, targets, held, weights, panels, correlation=False):
    """Same motor events and activity for all degrees; no feedback into the model."""
    x = np.asarray(examples, float)[:, 1]
    z = np.asarray(held, float)[:, 1]
    labels = np.array([symbol(a[0]) for rows in panels for _, a in rows])
    boundaries = np.cumsum(list(map(len, panels)))[:-1]

    def report(name, scores):
        hits = (scores.argmax(1) == labels) & (scores.max(1) > 0)
        print(name, [int(h.sum()) for h in np.split(hits, boundaries)], flush=True)

    print("training events", len(x), "panels", list(map(len, panels)))
    report("actual projection", z @ weights.T)
    a = x / np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))
    b = z / np.maximum(1, np.linalg.norm(z, axis=1, keepdims=True))
    y = np.eye(100)[targets]
    if correlation:
        return correlation_report(a, y, b, report)
    gram, cross = (1 + a @ a.T) / 2, (1 + b @ a.T) / 2
    for degree in (1, 2, 3):
        kernel = gram**degree
        kernel.flat[::len(x)+1] += .1
        report(f"degree {degree}", cross**degree @ np.linalg.solve(kernel, y))


def online_probe(c, mode, seed, interactions=False, correlation=False, mixed=192, axes=False):
    """Fit only on states seen during the original training stream."""
    from drn.instruct import demonstration, MOTOR_ONLY

    groups, old, warm, _ = data(seed, 0)
    groups, mix = expand(old, warm, groups, seed)
    rows = sum(groups[5:], [])
    panels = [old[:128], warm[:128], groups[4], rows] if interactions else [rows]
    c.MODE = mode
    examples, targets, initial = [], [], []
    with c.Network(seed=seed) as n:
        f = n.state["field"][BASE:]
        for batch in (old[:128], warm[:128], mix[:512 if interactions else mixed]):
            for q, a in batch:
                events = demonstration(q, a)
                start = 0
                for i, (token, kind, _) in enumerate(events):
                    if kind != MOTOR_ONLY:
                        continue
                    n.pulses(events[start:i], readout=False)
                    examples.append([f[j:j+832].copy() for j in (190000, 485000)])
                    targets.append(token)
                    initial.append(start == 0)
                    start = i
                n.pulses(events[start:], readout=False)
            n.audit()
        held = []
        for panel in panels:
            with clone(c, n, mode + FREEZE) as t:
                f = t.state["field"][BASE:]
                for q, _ in panel:
                    t.pulses(stimulus(q), readout=False)
                    held.append([f[j:j+832].copy() for j in (190000, 485000)])
                weights = f[283200:366400].reshape(100, 832).astype(float)
        if interactions:
            return interaction_report(examples, targets, held, weights, panels, correlation)
        with clone(c, n, mode + FREEZE) as t:
            answers = [interface(t, q)[0] for q, _ in rows]

    labels = np.array([symbol(a[0]) for _, a in rows])
    x, z = np.array(examples, float), np.array(held, float)
    assert sum(initial) == 256 + mixed and len(labels) == 384
    views = [("membrane", 0, slice(None)), ("release", 1, slice(None))]
    if axes:
        signed, contrast = split_axes()
        views.extend([("signed", 1, signed), ("contrast", 1, contrast)])
    for name, mask in (("all events", np.ones(len(x), bool)), ("onset only", np.array(initial))):
        y = np.eye(100)[np.array(targets)[mask]]
        print(name, len(y), "prior", (labels == y.sum(0).argmax()).sum())
        for layer, k, site in views:
            a, b = x[mask, k][:, site], z[:, k][:, site]
            mean = a.mean(0)
            a = a - mean
            gram = a.T @ a
            ridge = max(1e-8, 0.1 * gram.trace() / len(a))
            w = np.linalg.solve(gram + ridge * np.eye(len(gram)), a.T @ (y - y.mean(0)))
            pred = (b - mean) @ w + y.mean(0)
            hits = pred.argmax(1) == labels
            print(layer, "first", hits.sum(), "by length", hits.reshape(4, 96).sum(1))
    scores = z[:, 1] @ weights.T
    peak = scores.max(1)
    print("positive unique first", ((peak > 0) & (scores.argmax(1) == labels) &
          ((scores == peak[:, None]).sum(1) == 1)).sum(),
          "spoken first", sum(x[:1] == a[0] for x, (_, a) in zip(answers, rows)),
          "exact", sum(x == a for x, (_, a) in zip(answers, rows)))


def pooled_probe(states, labels, folds, count):
    """Offline shared readout controls; center and scale on fitting words only."""
    x = states.reshape(-1, states.shape[-1])
    y = np.eye(100)[labels.ravel()]
    which = np.repeat(folds % count, states.shape[1])
    hits = np.zeros((3, *labels.shape), bool)
    for fold in range(count):
        test = which == fold
        if not test.any():
            continue
        mean = x[~test].mean(0)
        a, b = x[~test] - mean, x[test] - mean
        scale = (a * a).sum() / len(a)
        gram, cross = a @ a.T / scale, b @ a.T / scale
        mu = y[~test].mean(0)
        for i, (degree, penalty) in enumerate(((1, .1), (1, 1.), (2, .1))):
            # Normalized polynomial, identical constant-free linear baseline.
            k, z = ((gram, cross) if degree == 1 else
                    ((2 * gram + gram**2) / 3, (2 * cross + cross**2) / 3))
            coeff = np.linalg.solve(k + penalty * np.eye(len(k)), y[~test] - mu)
            hits[i, folds % count == fold] = ((z @ coeff + mu).argmax(1) ==
                                              labels.ravel()[test]).reshape(-1, labels.shape[1])
    return hits.sum(1)


def cross_volley(states, labels, folds, count):
    """Fit one observed state, test every state of unseen words, offline only."""
    hits = np.zeros((4, 4), dtype=int)
    for fold in range(count):
        test = folds % count == fold
        if not test.any():
            continue
        for i in range(4):
            x = states[~test, i]
            center = x.mean(0)
            a = x - center
            y = np.eye(100)[labels[~test, i]]
            gram = a @ a.T
            ridge = max(1e-8, .1 * gram.trace() / len(a))
            w = a.T @ np.linalg.solve(gram + ridge * np.eye(len(a)), y - y.mean(0))
            scores = (states[test] - center) @ w + y.mean(0)
            hits[i] += (scores.argmax(2) == labels[test]).sum(0)
    return hits


def local_keys(x):
    # Reproduce the Metal projection key offline, never write to the network.
    x = np.array(x, dtype=np.uint32, copy=True)
    x ^= x >> 16
    x *= np.uint32(0x7feb352d)
    x ^= x >> 15
    x *= np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def split_axes():
    i = np.arange(416, dtype=np.uint32)
    radial = local_keys(i + 0x6215) & 1
    return i + 416 * (1 - radial), i + 416 * radial


def motion_probe(c, mode, seed, mixed=192, paired=False, axes=False):
    """Observe onset and three spontaneous motor volleys without supplying a prefix."""
    tests, old, warm, _ = data(seed, 0)
    tests, mix = expand(old, warm, tests, seed)
    rows = sum(tests[5:], [])
    c.MODE = mode
    with c.Network(seed=seed) as n:
        for batch in (old[:128], warm[:128], mix[:mixed]):
            train(n, batch)
        from contextlib import ExitStack
        with ExitStack() as stack:
            t = stack.enter_context(clone(c, n, mode + FREEZE))
            if paired:
                cut = stack.enter_context(clone(c, n, mode + FREEZE + b"#define CUT_MOTOR_DRIVE 1\n"))
            f = t.state["field"][BASE:]
            weights = f[283200:366400].reshape(100, 832).astype(float)

            def snapshot(net):
                f = net.state["field"][BASE:]
                return f[190000:190832].copy(), f[485000:485832].copy()

            class Monitor:
                def __init__(self, net):
                    self.net = net
                    self.state = net.state

                def pulses(self, events, readout=True):
                    if not readout:
                        if self.net is t:
                            t.pulses(events, readout=False)
                            if paired:
                                # Branch at the exact same prompt; only t continues
                                # to the next question. Never feed the prompt twice.
                                cut.time = t.time
                                for key in c.SAVED:
                                    cut.state[key][:] = t.state[key]
                        self.before = snapshot(self.net)
                        self.after = []
                        return
                    if len(self.after) >= 3:
                        return self.net.pulses(events)
                    out = []
                    for i, event in enumerate(events):
                        row = self.net.pulses([event])[0]
                        out.append(row)
                        if row.max() >= 3 and (row == row.max()).sum() == 1:
                            if row.argmax() != 97:
                                self.after.append(snapshot(self.net))
                                if len(self.after) < 3:
                                    continue
                            if i + 1 < len(events):
                                out.extend(self.net.pulses(events[i+1:]))
                            break
                    return np.asarray(out)

            observer = Monitor(t)
            if paired:
                counter = Monitor(cut)
                ablated = []
            samples = []
            for q, _ in rows:
                answer = interface(observer, q)[0]
                samples.append((answer, observer.before, observer.after))

                if paired:
                    answer = interface(counter, q)[0]
                    assert all(np.array_equal(a, b) for a, b in
                               zip(observer.before, counter.before, strict=True))
                    ablated.append((answer, counter.before, counter.after))

    if paired:
        print("frozen cut", len(ablated), "first/second/exact",
              *(sum(x[:k] == a[:k] for (x, _, _), (_, a) in zip(ablated, rows))
                for k in (1, 2, None)), flush=True)
        for k in (1, 2, 3):
            ids = [i for i, (left, right) in enumerate(zip(samples, ablated, strict=True))
                   if min(len(left[2]), len(right[2]), len(left[0]), len(right[0])) >= k
                   and left[0][:k] == right[0][:k]]
            if len(ids) < 8:
                continue
            lengths = np.array([len(rows[i][1]) for i in ids])
            if len(set(lengths)) < 2:
                continue
            labels = np.array([[symbol(rows[i][1][k])] for i in ids])
            for tag, group in (("full", samples), ("cut", ablated)):
                features = np.array([group[i][2][k-1][1] for i in ids], float)
                hits = decode(features, labels, lengths, 4) == labels
                print("same prefix", k, tag, len(ids), "length-held decode / spoken next",
                      hits.sum(), sum(group[i][0][:k+1] == rows[i][1][:k+1] for i in ids),
                      flush=True)

    print("all", len(samples), "spoken first/second prefix/exact",
          *(sum(x[:k] == a[:k] for (x, _, _), (_, a) in zip(samples, rows))
            for k in (1, 2, None)))
    if axes:
        # Fixed trained contacts, not a fitted decoder. Compare the same
        # prompt-end release without perturbing future motor states.
        release = np.array([before[1] for _, before, _ in samples], float)
        target = np.array([symbol(a[0]) for _, a in rows])
        lengths = np.array([len(a) for _, a in rows])
        signed, joint = split_axes()
        for name, site in (("signed", signed), ("contrast", joint), ("both", np.arange(832))):
            scores = release[:, site] @ weights[:, site].T
            own = scores[np.arange(len(rows)), target].copy()
            scores[np.arange(len(rows)), target] = -np.inf
            gap = own - np.maximum(0., scores.max(1))
            for size in sorted(set(lengths)):
                mask = lengths == size
                print("onset", name, size, "nonpositive / wins / median gap",
                      (own[mask] <= 0).sum(), (gap[mask] > 0).sum(),
                      round(float(np.median(gap[mask])) / 1048576., 3), flush=True)
    # On identical words, can one linear map serve successive motor states?
    # Keep every state of a word in the same fold. No word is chosen by score.
    ids = np.array([i for i, (answer, _, after) in enumerate(samples)
                    if len(answer) >= 3 and len(after) >= 3], dtype=int)
    if len(ids) >= 8:
        states = np.array([[samples[i][1][1], *(z[1] for z in samples[i][2][:3])]
                           for i in ids], float)
        labels = np.array([[symbol(ch) for ch in rows[i][1][:4]] for i in ids])
        for split, folds, count in (("forms", ids % 6, 3),
                                    ("lengths", np.array([len(rows[i][1]) for i in ids]), 4)):
            if len(set(folds % count)) < 2:
                continue
            separate = np.column_stack([decode(states[:, j], labels[:, j:j+1], folds, count)
                                        for j in range(4)])
            shared, regularized, nonlinear = pooled_probe(states, labels, folds, count)
            print("paired", split, len(ids), "separate / shared / stronger ridge / quadratic",
                  (separate == labels).sum(0), shared, regularized, nonlinear, flush=True)
            if axes:
                signed, radial = split_axes()
                for name, site in (("signed", signed), ("contrast", radial),
                                   ("both", np.arange(832))):
                    restricted = states[:, :, site]
                    matrix = cross_volley(restricted, labels, folds, count)
                    if name == "both":
                        assert np.array_equal(matrix.diagonal(), (separate == labels).sum(0))
                    pooled = pooled_probe(restricted, labels, folds, count)[0] if name != "both" else shared
                    print("axes", split, name, "pooled", pooled, "train x test", matrix.tolist(), flush=True)
    # Pair the same words at prompt and after each emitted prefix. Never
    # supply the missing response or select the fitting set by correctness.
    for k in (1, 2, 3):
        ids = [i for i, (x, _, after) in enumerate(samples) if len(after) >= k and len(x) >= k]
        if len(ids) < 6:
            continue
        labels = np.array([[symbol(rows[i][1][k])] for i in ids])
        correct = np.array([samples[i][0][:k] == rows[i][1][:k] for i in ids])
        lengths = np.array([len(rows[i][1]) for i in ids])
        print("emitted", k, len(ids), "correct prefix", correct.sum(), "spoken next",
              sum(samples[i][0][:k+1] == rows[i][1][:k+1] for i in ids), flush=True)
        for name, x in (("prompt", [samples[i][1] for i in ids]),
                        ("after motor", [samples[i][2][k-1] for i in ids])):
            membrane, release = np.asarray(x, float).transpose(1, 0, 2)
            scores = release @ weights.T
            peak = scores.max(1)
            unique = (peak > 0) & ((scores == peak[:, None]).sum(1) == 1)
            target = (scores.argmax(1) == labels[:, 0]) & unique
            print(name, "next peak all/correct", target.sum(), target[correct].sum())
            for split, folds, count in (("forms", np.asarray(ids) % 6, 3),
                                        ("lengths", lengths, 4)):
                if len(set(folds % count)) < 2:
                    continue
                for site, features in (("membrane", membrane), ("release", release)):
                    hits = decode(features, labels, folds, count) == labels
                    print(name, site, split, "decoded next all/correct", hits.sum(), hits[correct].sum(),
                          "by length", [int(hits[lengths == j].sum()) for j in range(4, 8)], flush=True)


def sensory_probe(c, mode, seed, mixed=192):
    """Estimate isolated sensory drive from pre-event activity. No motor intervention."""
    from drn.atlas import PAUSE

    groups, old, warm, _ = data(seed, 0)
    groups, mix = expand(old, warm, groups, seed)
    c.MODE = mode
    records = []
    with c.Network(seed=seed) as n:
        for batch in (old[:128], warm[:128], mix[:mixed]):
            train(n, batch)
        with clone(c, n, mode + FREEZE) as t:
            f = t.state["field"][BASE:]
            w = f[200000:283200].reshape(100, 832).astype(float)
            for q, a in sum(groups[5:], []):
                events = stimulus(q)
                indices = [i for i, (k, _, _) in enumerate(events[:-1]) if k != PAUSE]
                indices = indices[-len(a)-1:]
                assert [events[i][0] for i in indices[1:]] == list(map(symbol, a))
                start = 0
                previous = None
                for pos, i in enumerate(indices + [len(events)-1]):
                    if i > start:
                        t.pulses(events[start:i], readout=False)
                    scores = w @ f[485000:485832]
                    k = events[i][0]
                    own = scores[k]
                    scores[k] = 0
                    margin = own - scores.max()
                    t.pulses([events[i]], readout=False)
                    start = i + 1
                    # Difference across observed prompt symbols; never pass
                    # reference offsets, predictions or margins to the network.
                    novelty = 256 - np.clip(margin // 4096, 0, 224)
                    change = novelty - previous if previous is not None else 0
                    records.append((pos if i < len(events)-1 else -1, margin, change))
                    previous = novelty
    r = np.array(records)
    for pos in sorted(set(r[:, 0].astype(int)), key=lambda j: (j < 0, j)):
        m = r[r[:, 0] == pos, 1]
        drive = 256 - np.clip(m // 4096, 0, 224)
        change = r[r[:, 0] == pos, 2]
        print(pos, len(m), "positive", (m > 0).sum(), "mean novelty", round(drive.mean(), 1),
              "mean margin", round(m.mean()), end="")
        if pos:
            print(" rise/fall/flat", (change > 0).sum(), (change < 0).sum(), (change == 0).sum(),
                  "mean rise", round(np.maximum(change, 0).mean(), 1))
        else:
            print()


def transfer_probe(c, mode, seed, trace=False, prelude="both", active=None, retain=False):
    """Separate reproduction of a lesson, another formulation, and a held word."""
    from examples.source.expand import COPY
    from drn.materials import TRAIN, read_examples

    tests, old, warm, _ = data(seed, 0)
    tests, mix = expand(old, warm, tests, seed)
    batches = (old[:128], warm[:128], mix[:512])
    used = {q for batch in batches for q, _ in batch}
    available = set(read_examples(TRAIN / "expanded.jsonl"))
    seen, reworded, positions = [], [], []
    for pos, (q, a) in enumerate(batches[-1]):
        if q[:-len(a)] not in COPY or not q.endswith(a):
            continue
        start = COPY.index(q[:-len(a)])
        for i in range(1, len(COPY)):
            other = COPY[(start+i) % len(COPY)] + a
            if other not in used and (other, a) in available:
                positions.append(pos)
                seen.append((q, a))
                reworded.append((other, a))
                break
    assert [a for _, a in seen] == [a for _, a in reworded] and seen
    from contextlib import ExitStack
    c.MODE = prior_mode(mode, active)
    with ExitStack() as stack:
        n = stack.enter_context(c.Network(seed=seed))
        from drn.instruct import REST, MOTOR_ONLY, demonstration
        expected = 0
        for kind, batch in zip(("old", "warm"), batches[:2], strict=True):
            ticks = sum(len(demonstration(q, a)) for q, a in batch)
            expected += ticks
            if prelude in ("both", kind):
                train(n, batch)
            else:
                n.pulses([REST] * ticks, readout=False)
            assert n.time == expected
        check_prior(n, active)
        if active is not None:
            n = stack.enter_context(clone(c, n, mode))
        print("prelude", prelude, active, "ticks", n.time, flush=True)
        # Identical isolated order per cohort at acquisition and at the end.
        cohorts = [[row for row, i in zip(seen, positions, strict=True)
                    if start <= i < start + 32] for start in range(0, 512, 32)]

        def respond(rows, capture=None):
            if not rows:
                return []
            with clone(c, n, mode + FREEZE) as t:
                if capture is None:
                    return [interface(t, q)[0] for q, _ in rows]

                class Monitor:
                    state = t.state

                    def pulses(self, events, readout=True):
                        if not readout:
                            t.pulses(events, readout=False)
                            capture.append([])
                            return
                        out = []
                        for event in events:
                            x = t.state["field"][BASE+485000:BASE+485832].copy()
                            row = t.pulses([event])[0]
                            out.append(row)
                            if row.max() >= 3 and (row == row.max()).sum() == 1:
                                capture[-1].append(x)
                        return np.asarray(out)

                observer = Monitor()
                return [interface(observer, q)[0] for q, _ in rows]

        def compare_emissions(capture, answers, examples, tag):
            w = n.state["field"][BASE+283200:BASE+366400].reshape(100, 832).astype(float)
            for i in range(4):
                stats = []
                for states, output, (x, ids), (_, word) in zip(
                        capture, answers, examples, seen, strict=True):
                    if len(output) <= i or output[:i] != word[:i]:
                        continue
                    a, b = np.asarray(x[i], float), np.asarray(states[i], float)
                    similarity = a @ b / max(1., np.linalg.norm(a) * np.linalg.norm(b))
                    scores = np.stack((a, b)) @ w.T
                    k = ids[i]
                    own = scores[:, k].copy()
                    scores[:, k] = -np.inf
                    good = own > np.maximum(0., scores.max(1))
                    stats.append((similarity, good[0], good[1], output[i] == word[i]))
                if stats:
                    data = np.array(stats)
                    print(tag, "emission", i+1, "n", len(stats), "cos", round(data[:, 0].mean(), 3),
                          "demo peak / autonomous peak / spoken", data[:, 1:].sum(0).astype(int),
                          flush=True)

        # Diagnostic only: all x are sampled before an actual training pulse.
        # No activity, answer, or alternative projection is fed into inference.
        def measure(records):
            w = n.state["field"][BASE+283200:BASE+366400].reshape(100, 832).astype(float)
            margins = []
            for x, ids in records:
                scores = np.asarray(x, float) @ w.T
                idx = np.arange(len(ids)), ids
                own = scores[idx].copy()
                scores[idx] = -np.inf
                margins.append(own - np.maximum(0, scores.max(1)))
            return margins

        def taught_mask(rows):
            return np.array([x == a for x, (_, a) in zip(respond(rows), rows, strict=True)])

        if retain:
            initial = [taught_mask(batch) for batch in batches[:2]]
        def currents(x, token):
            # Integer projections actually used at inference. Read before and
            # after a real demonstration spike; never run a synthetic event.
            scores = np.einsum("ij,j->i", f[283200:366400].reshape(100, 832),
                               x, dtype=np.float64) / 1048576
            own = scores[token]
            scores[token] = 0
            return own, scores.max()

        changes = []
        recent, records, early_margin = [], [], []
        for start, cohort in zip(range(0, 512, 32), cohorts, strict=True):
            batch = batches[-1][start:start+32]
            if not trace:
                train(n, batch)
            else:
                f = n.state["field"][BASE:]
                for q, a in batch:
                    events = demonstration(q, a)
                    if (q, a) not in cohort:
                        n.pulses(events, readout=False)
                        continue
                    x, ids = [], []
                    spikes = [i for i, (_, kind, _) in enumerate(events) if kind == MOTOR_ONLY]
                    n.pulses(events[:spikes[0]], readout=False)
                    for i, end in zip(spikes, spikes[1:] + [len(events)], strict=True):
                        token = events[i][0]
                        x.append(f[485000:485832].copy())
                        ids.append(token)
                        before = currents(x[-1], token)
                        n.pulses(events[i:end], readout=False)
                        after = currents(x[-1], token)
                        changes.append((end == len(events), *before, *after))
                    records.append((x, ids))
                n.audit()
                if cohort:
                    early_margin.extend(measure(records[-len(cohort):]))
            recent.extend(respond(cohort))
        if trace:
            rows = np.asarray(changes)
            for stop, label in enumerate(("letters", "end")):
                own, rival, updated, competitor = rows[rows[:, 0] == stop, 1:].T
                print("single volley", label, len(own), "pre own/rival post own/rival median",
                      np.round(np.median([own, rival, updated, competitor], axis=1), 3),
                      "pre negative / pre win / post win / post nonpositive",
                      (own < 0).sum(), (own > rival).sum(), (updated > competitor).sum(),
                      (updated <= 0).sum(), flush=True)
            for key, margins in (("recent", early_margin), ("later", measure(records))):
                assert len(margins) == len(seen)
                print("offline", key, "positive peaks first/second/all letters/with end",
                      sum(v[0] > 0 for v in margins), sum(v[1] > 0 for v in margins),
                      sum(v[:-1].min() > 0 for v in margins), sum(v.min() > 0 for v in margins),
                      "out of", len(margins), flush=True)
        if retain:
            for label, before, batch in zip(("old", "warm"), initial, batches[:2], strict=True):
                after = taught_mask(batch)
                print(label, "initial/final/both", before.sum(), after.sum(), (before & after).sum(), flush=True)
        capture = [] if trace else None
        later = [answer for cohort in cohorts for answer in respond(cohort, capture)]
        if trace:
            compare_emissions(capture, later, records, "later")
        for name, rows in (("recent", seen), ("later", seen), ("reworded", reworded),
                           ("held", sum(tests[5:], []))):
            answers = recent if name == "recent" else later if name == "later" else respond(rows)
            for length in sorted({len(a) for _, a in rows}):
                pairs = [(x, a) for x, (_, a) in zip(answers, rows, strict=True)
                         if len(a) == length]
                print(name, length, len(pairs), "prefix",
                      *(sum(x[:i] == a[:i] for x, a in pairs) for i in range(1, length+1)),
                      "exact", sum(x == a for x, a in pairs), flush=True)

        both = [len(a) for x, y, (_, a) in zip(recent, later, seen, strict=True)
                if x == y == a]
        print("seen exact both", len(both), "by length", [both.count(k) for k in (4, 5, 6)],
              flush=True)


def drift(c, mode, seed, mixed):
    """Cross frozen observations offline; no interventions in the live trajectory."""
    tests, old, warm, _ = data(seed, 0)
    tests, mix = expand(old, warm, tests, seed)

    def sample(rows):
        with clone(c, n, mode + FREEZE) as t:
            f = t.state["field"][BASE:]
            w = f[283200:366400].reshape(100, 832).astype(float)
            x = []
            for q, _ in rows:
                t.pulses(stimulus(q), readout=False)
                x.append(f[485000:485832].copy())
        with clone(c, n, mode + FREEZE) as t:
            hit = np.array([interface(t, q)[0] == a for q, a in rows])
        return np.array(x, float), w, hit

    def compare(name, rows, before, after):
        labels = np.array([symbol(a[0]) for _, a in rows])
        print(name, len(rows), "exact pre/post/both", before[2].sum(), after[2].sum(),
              (before[2] & after[2]).sum(), flush=True)
        for key, x, w in (("pre", before[0], before[1]), ("state", after[0], before[1]),
                          ("weights", before[0], after[1]), ("post", after[0], after[1])):
            scores = x @ w.T
            idx = np.arange(len(rows)), labels
            own = scores[idx].copy()
            scores[idx] = -np.inf
            margin = own - np.maximum(0, scores.max(1))
            print(key, "positive unique first", (margin > 0).sum(),
                  "mean margin", round(margin.mean()), flush=True)

    c.MODE = mode
    with c.Network(seed=seed) as n:
        train(n, old[:128])
        initial = sample(old[:128])
        train(n, warm[:128])
        panels = (old[:128], warm[:128], tests[4])
        early = [sample(rows) for rows in panels]
        compare("old across warm", panels[0], initial, early[0])
        train(n, mix[:mixed])
        for key, rows, start in zip(("old", "warm", "binding"), panels, early):
            compare(key + " across mix", rows, start, sample(rows))


def wording_probe(c, mode, seed, bands=False):
    """Cross held words and actual prompt forms. No scores are fed back."""
    from examples.source.expand import COPY
    from drn.materials import read_examples, TRAIN
    tests, old, warm, _ = data(seed, 0)
    tests, mix = expand(old, warm, tests, seed)
    available = set(read_examples(TRAIN / "expanded.jsonl"))
    words = [[a for _, a in group[:16]] for group in tests[5:]]
    rows = [(i, j, k, form + a, a) for i, group in enumerate(words)
            for j, a in enumerate(group) for k, form in enumerate(COPY)]
    assert all((q, a) in available for _, _, _, q, a in rows)
    np.random.default_rng(7127).shuffle(rows)
    shape = len(words), len(words[0]), len(COPY)
    membrane, release = (np.empty((*shape, 832)) for _ in range(2))
    c.MODE = mode
    with c.Network(seed=seed) as n:
        for batch in (old[:128], warm[:128], mix[:512]):
            train(n, batch)
        with clone(c, n, mode + FREEZE) as t:
            f = t.state["field"][BASE:]
            w = f[283200:366400].reshape(100, 832).astype(float)
            for i, j, k, q, _ in rows:
                t.pulses(stimulus(q), readout=False)
                membrane[i, j, k] = f[190000:190832]
                release[i, j, k] = f[485000:485832]
    if bands:
        index = np.arange(416, dtype=np.uint32)
        keys = local_keys((index & ~np.uint32(1)) + 991)
        band = (keys & 65535) // 16384
        signed, joint = split_axes()
        for k in range(4):
            mask = band == k
            section = membrane[..., np.tile(mask, 2)]
            print("angle quartile", k, "pairs", int(mask.sum()),
                  "membrane rms", round(np.sqrt(np.mean(section**2)), 2),
                  "clipped", int((np.abs(section) == 640).sum()))
            for site, ix in (("signed", signed), ("joint", joint)):
                x = release[..., ix[mask]]
                mean = x.mean((1, 2), keepdims=True)
                y = x - mean
                word = y.mean(2, keepdims=True)
                form = y.mean(1, keepdims=True)
                parts = (mean, word, form, y - word - form)
                print(site, "power mean/word/form/remainder",
                      np.round([np.mean(v*v) for v in parts], 1), flush=True)
    for site, tensor in (("membrane", membrane), ("release", release),
                         ("projection", release @ w.T)):
        for length, x in enumerate(tensor, 4):
            y = x - x.mean(axis=(0, 1))
            content = y.mean(axis=1, keepdims=True)
            form = y.mean(axis=0, keepdims=True)
            residual = y - content - form
            fractions = [np.mean(a*a) / max(1.e-12, np.mean(y*y))
                         for a in (content, form, residual)]
            print(site, length, "variance word/form/remainder", np.round(fractions, 3))


def coincidence_probe(seed):
    """Statistics of the teaching stream only; never instantiate a network."""
    from string import ascii_lowercase
    from drn.instruct import demonstration, MOTOR_ONLY
    from drn.atlas import PAUSE, QUIET

    tests, old, warm, _ = data(seed, 0)
    _, mix = expand(old, warm, tests, seed)
    recent = np.zeros(100)
    counts = np.zeros(100)
    joint = np.zeros((100, 100))
    letters = np.array([symbol(ch) for ch in ascii_lowercase])
    for j, (q, a) in enumerate(old[:128] + warm[:128] + mix[:3072], 1):
        for token, kind, _ in demonstration(q, a):
            if kind == MOTOR_ONLY:
                joint[token] += recent
                counts[token] += 1
            recent *= .875
            if kind != MOTOR_ONLY and token not in (QUIET, PAUSE):
                recent[token] += 1
        if j not in (128, 256, 768, 1280, 2304, 3328):
            continue
        product = counts[:, None] * joint.sum(0)
        centered = joint - product / counts.sum()
        scale = np.sqrt(np.maximum(1, product))
        # The matching indices are used only for scoring, after fitting.
        def hits(mat):
            x = mat[letters]
            peak = x.max(1, keepdims=True)
            return int(((x.argmax(1) == letters) & (peak[:, 0] > 0)
                        & ((x == peak).sum(1) == 1)).sum())
        print(j, "motor letters observed", (counts[letters] > 0).sum(),
              "raw / normalized / centered / both / both reverse",
              *(hits(w) for w in (joint, joint / scale, centered, centered / scale,
                                   (centered / scale).T)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="slow")
    p.add_argument("--seed", type=int, default=9137)
    group = p.add_mutually_exclusive_group()
    for name in ("wording", "coincidence", "bindings", "drift", "online", "motion", "sensory", "interactions", "correlation", "transfer"):
        group.add_argument("--" + name, action="store_true")
    p.add_argument("--mixed", type=int, choices=(192, 512, 1024, 3072))
    p.add_argument("--trace", action="store_true")
    p.add_argument("--prelude", choices=("quiet", "old", "warm", "both"))
    p.add_argument("--prior-plastic", choices=PRIOR_SETS)
    p.add_argument("--retain", action="store_true")
    p.add_argument("--cut-feedback", action="store_true")
    p.add_argument("--paired-cut", action="store_true")
    p.add_argument("--axes", action="store_true")
    p.add_argument("--bands", action="store_true")
    p.add_argument("--pair-ablation", choices=("unsync", "nodot", "nodet"))
    args = p.parse_args()
    pair_modes = ("compact_step", "compact_pair", "compact_counter", "compact_matched", "compact_rise")
    if args.bands and (not args.wording or args.mode not in pair_modes[1:]):
        p.error("--bands requires --wording and shared angle keys")
    if args.pair_ablation and (args.mode != "compact_pair" or not args.transfer
                               or args.cut_feedback or args.prior_plastic):
        p.error("--pair-ablation requires intact compact_pair with --transfer")
    if args.axes and (not (args.motion or args.online) or args.mode not in pair_modes):
        p.error("--axes requires --motion or --online with a split-axis compact mode")
    if args.paired_cut and (args.cut_feedback or not args.motion or args.mode not in pair_modes):
        p.error("--paired-cut requires --motion with an intact split-axis compact mode")
    if args.cut_feedback and (not (args.motion or args.transfer) or args.mode not in pair_modes):
        p.error("--cut-feedback requires a split-axis compact mode with --motion or --transfer")
    if args.retain and not args.transfer:
        p.error("--retain requires --transfer")
    if args.prior_plastic and (not args.transfer or args.mode not in pair_modes or
                               args.prelude not in (None, "both")):
        p.error("--prior-plastic requires --transfer with a split-axis compact mode and both prior courses")
    if args.prelude and not args.transfer:
        p.error("--prelude requires --transfer")
    if args.wording and not args.mode.startswith("compact"):
        p.error("--wording requires a compact mode")
    if args.trace and (not args.transfer or not args.mode.startswith("compact")):
        p.error("--trace requires --transfer with compact")
    if args.mixed and not (args.drift or args.motion or args.online or args.sensory):
        p.error("--mixed is only supported with --drift, --motion, --online or --sensory")
    if args.correlation:
        args.interactions = True
    if (args.motion or args.online or args.interactions) and not args.mode.startswith("compact"):
        p.error("--motion, --online and --interactions require a compact mode")
    if args.drift and args.mode not in ("compact_predict", "compact_linear"):
        p.error("--drift requires --mode compact_predict or compact_linear")
    if args.sensory and args.mode not in (*pair_modes, "compact_linear"):
        p.error("--sensory requires compact_linear or a split-axis compact mode")
    def assay(tmp):
        c = build(tmp)
        if args.pair_ablation:
            # Apply a single loss of function to the disposable kernel only.
            path = c.ROOT / "develop.metal"
            src = path.read_text()
            old, new = {"unsync": ("mix32((i&~1u)+991u)", "mix32(i+991u)"),
                        "nodot": ("(pxR*peerXR+pyR*peerYR)", "0"),
                        "nodet": ("(pxR*peerYR-pyR*peerXR)", "0")}[args.pair_ablation]
            assert src.count(old) == 1
            path.write_text(src.replace(old, new))
        if args.cut_feedback or args.paired_cut:
            path = c.ROOT / "develop.metal"
            src = path.read_text()
            mark = "                nx+=dx/256;ny+=dy/256;"
            assert src.startswith("#ifdef COMPACT_LAYER") and mark in src
            replacement = "                if(!h){nx+=dx/256;ny+=dy/256;}"
            if args.paired_cut:
                replacement = "#ifdef CUT_MOTOR_DRIVE\n" + replacement + "\n#else\n" + mark + "\n#endif"
            path.write_text(src.replace(mark, replacement, 1))
        return c

    with tempfile.TemporaryDirectory() as tmp:
        if args.wording:
            wording_probe(build(tmp), MODES[args.mode], args.seed, args.bands)
        elif args.coincidence:
            coincidence_probe(args.seed)
        elif args.transfer:
            transfer_probe(assay(tmp), MODES[args.mode], args.seed, args.trace, args.prelude or "both",
                           args.prior_plastic, args.retain)
        elif args.sensory:
            sensory_probe(build(tmp), MODES[args.mode], args.seed, args.mixed or 192)
        elif args.motion:
            motion_probe(assay(tmp), MODES[args.mode], args.seed, args.mixed or 192, args.paired_cut, args.axes)
        elif args.online or args.interactions:
            online_probe(build(tmp), MODES[args.mode], args.seed, args.interactions, args.correlation,
                         args.mixed or 192, args.axes)
        elif args.drift:
            drift(build(tmp), MODES[args.mode], args.seed, args.mixed or 192)
        else:
            probe(build(tmp), MODES[args.mode], args.seed, args.bindings)
