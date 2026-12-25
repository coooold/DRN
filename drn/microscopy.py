"""In-memory, stimulus-only microscopy. No target labels or training callbacks."""

import argparse
import json

import numpy as np

from .atlas import (
    RECEPTIVE,
    AFFERENT,
    DAUGHTERS,
    FORWARD,
    OFF,
    PRESSURE,
    REGIONS,
    REVERSE,
    TUTOR,
)
from .core import LESIONS, Network
from .english import REST
from .instruct import stimulus
from .monitor import current

# Offsets in field as persisted by v17. These snapshots are measurements,
# never inputs or selection criteria for the learner.
SOURCES = {
    "rapid": slice(352, 384),
    "slow": slice(40840, 40872),
    "cortical": slice(41524, 41556),
    "persistent": slice(107456, 107488),
}


def activity(net, text):
    net.pulses([REST] * 96, readout=False)
    events = stimulus(text)
    samples = []
    for e in events:
        net.pulses([e], readout=False)
        fired = (net.state["soma"].reshape(-1, 100) & 65536) != 0
        counts = [region.sum(axis=0) for region in np.split(fired, OFF[1:-1])]
        samples.append(counts)
    field = net.state["field"]
    assemblies = {key: field[slots].copy() for key, slots in SOURCES.items()}
    return np.array(samples, dtype=np.float64), assemblies


def cosine(x, y):
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return round(float(np.vdot(x, y) / scale), 4) if scale else None


def compare(net, a, b):
    # A/B/A with the same rest before each stimulus. No output is
    # clamped, no weight or membrane is restored between the trials.
    (x, u), (y, v), (z, w) = [activity(net, t) for t in (a, b, a)]
    count = min(len(x), len(y))
    regions = {}
    for i, region in enumerate(REGIONS):
        regions[region] = dict(
            spikes_per_tick=round(float(x[:, i].sum() / len(x)), 2),
            repeated=cosine(x[:, i], z[:, i]),
            different=cosine(x[-count:, i], y[-count:, i]),
        )
    recruitment = {}
    for j, k in enumerate(SOURCES):
        # Count active terminals and stable particles on the measured
        # population only, not the full sheet or inactive prior formats.
        terminal = net.state["plastic"][j * 32 + np.arange(32), w[k]]
        recruitment[k] = dict(
            # One bit represents the sign of one dendritic potential.
            # Compare per-dendrite noise to the recruitment changes it induces.
            same_sign_change=float(np.mean(np.bitwise_count(u[k] ^ w[k])) / 11),
            other_sign_change=float(np.mean(np.bitwise_count(u[k] ^ v[k])) / 11),
            same_input_change=float(np.mean(u[k] != w[k])),
            other_input_change=float(np.mean(u[k] != v[k])),
            connected=int(np.count_nonzero(terminal >> 8)),
            stable=int(np.bitwise_count(terminal >> 16).sum()),
        )
    net.audit()
    return dict(regions=regions, recruitment=recruitment)


def stable_contacts(net, assemblies):
    """Count mature outgoing contacts, not postsynaptic currents or answers."""
    pools = np.arange(assemblies.size).reshape(assemblies.shape)
    return (net.state["plastic"][pools, assemblies] & 0xFF0000) != 0


def _sample(net):
    ids = np.stack([net.state["field"][slots] for slots in SOURCES.values()])
    return ids, stable_contacts(net, ids)


def _rates(trial, mature):
    changes = np.bitwise_xor(trial[:-1], trial[1:])
    sign = np.mean(np.bitwise_count(changes), axis=2) / 11
    population = np.mean(changes != 0, axis=2)
    # Is the difference between populations still visible downstream?
    # A projection with no mature contacts has zero contrast, not
    # perfect separation. Measure its coverage independently as well.
    targets = np.sum(mature, axis=2)
    mass = (targets[1:] + targets[:-1]).sum(axis=2)
    distance = np.abs(np.diff(targets, axis=0)).sum(axis=2) / np.maximum(1, mass)
    degree = np.sum(mature, axis=-1)

    def rates(x):
        return x[1], (x[0] + x[2]) / 2

    return np.stack(
        [
            *rates(sign),
            *rates(population),
            *rates(distance),
            (degree == 0).mean(axis=(0, 2)),
            (degree > 1).mean(axis=(0, 2)),
        ]
    )


def _summary(rows):
    if not rows:
        raise ValueError("No contrast pairs")
    rates_by_pool = np.mean(rows, axis=0).T
    return {
        name: dict(
            zip(
                (
                    "repeat_sign",
                    "contrast_sign",
                    "repeat",
                    "contrast",
                    "repeat_targets",
                    "contrast_targets",
                    "no_mature",
                    "multiple_mature",
                ),
                values.tolist(),
                strict=True,
            )
        )
        for name, values in zip(SOURCES, rates_by_pool, strict=True)
    }


def separation(net, pairs):
    """Same-lag contrast after each full stimulus, without modifying its content."""
    return trajectory(net, pairs, ())[0]


def trajectory(net, pairs, tails):
    """ABBA/BAAB, sampling after each continuation and once after the boundary.

    Split the original pulse stream rather than re-encoding the chunks
    independently: a repeated character at a join still needs its pause.
    Samples and labels are never fed back.
    """
    tails = tuple(tails)
    rows = [[] for _ in range(len(tails) + 2 if tails else 1)]
    for index, (a, b) in enumerate(pairs):
        if index % 2:
            a, b = b, a
        trials = []
        for q in (a, b, b, a):
            prefix = q
            stops = []
            for tail in tails:
                stops.append(len(stimulus(prefix)) - 1)
                prefix += tail
            events = stimulus(prefix)
            if tails:
                stops.append(len(events) - 1)
            stops.append(len(events))
            net.pulses([REST] * 64, readout=False)
            start = 0
            samples = []
            for stop in stops:
                net.pulses(events[start:stop], readout=False)
                samples.append(_sample(net))
                start = stop
            trials.append(samples)
        for dest, series in zip(rows, zip(*trials, strict=True), strict=True):
            activations, mature = zip(*series, strict=True)
            dest.append(_rates(activations, mature))
    net.audit()
    return [_summary(group) for group in rows]


def teaching_sources(net):
    """Structural opportunities, not attributed spikes. Never used by a kernel."""
    state = net.state
    trust = ((state["field"][TUTOR:RECEPTIVE, None] >> np.array([0, 8])) & 31) >= 4
    mature = np.bitwise_count((state["contact"] >> 16) & 255) >= 3
    sources = state["source"] & 0x7FFFFFFF
    mature &= (state["meta"][sources] & 16) == 0
    # atlas.build initializes exactly this one homotopic slot with >=3
    # stable particles. Exclude the slot even if those particles turned over.
    scaffold = np.zeros_like(mature)
    scaffold[0, 100 * OFF[1] : 100 * OFF[-2], 6] = True
    acquired = mature & ~scaffold

    def available(mask):
        return np.column_stack(
            (mask[:, :, :6].any(axis=(0, 2)), mask[:, :, 6:].any(axis=(0, 2)))
        )

    learned = available(acquired)
    seeded = available(mature & scaffold)
    # Keep the examiner blind to channel identities; report concentration
    # over all outputs, including commonly observed non-letter signals.
    masses = np.bitwise_count(state["plastic"] >> 16).sum(axis=(0, 1))
    return {
        "motor_peak_share": float(masses.max()) / max(1, int(masses.sum())),
        "trusted": int(trust.sum()),
        "scaffold_only": int((trust & seeded & ~learned).sum()),
        "acquired_available": int((trust & learned).sum()),
        "acquired_only": int((trust & learned & ~seeded).sum()),
        "two_sided": int((trust & learned).all(axis=1).sum()),
    }


def development(field):
    """Mature targets on recruited sites, before presenting either stimulus.

    Report silent and ambiguous branches separately. A silent daughter is
    not more selective than its parent, and a tied maximum is not a choice.
    """
    active = field[PRESSURE:DAUGHTERS] >= 8
    parents = field[AFFERENT:PRESSURE].reshape(-1, 100)[active] >> 16
    children = np.bitwise_count(
        field[DAUGHTERS:FORWARD].reshape(-1, 2, 100)[active] >> 16
    )
    degree = (children > 0).sum(axis=2)
    both = (degree > 0).all(axis=1)
    unique = ((children == children.max(axis=2, keepdims=True)).sum(axis=2) == 1).all(
        axis=1
    )
    different = children[:, 0].argmax(axis=1) != children[:, 1].argmax(axis=1)

    def terminals(pool):
        mass = np.bitwise_count(pool.reshape(100, 100) >> 16)
        return {
            "sources": int((mass.max(axis=1) > 0).sum()),
            "targets": int((mass.max(axis=0) > 0).sum()),
            "contacts": int(np.count_nonzero(mass)),
            "stable": int(mass.sum()),
            "busiest_target_mass": int(mass.sum(axis=0).max()),
        }

    return {
        "recruited": int(active.sum()),
        "both_mature": int(both.sum()),
        "multiple_full": int(((children == 8).sum(axis=2) > 1).sum()),
        "mature_branches": int((degree > 0).sum()),
        "both_unique": int(unique.sum()),
        "different_winners": int((unique & different).sum()),
        # Count competition on the same subset of sites on both sides.
        "parent_multitarget": int(((parents[both] > 0).sum(axis=1) > 1).sum()),
        "daughter_multitarget": int((degree[both] > 1).sum()),
        "sensory_motor": terminals(field[FORWARD:REVERSE]),
        "motor_sensory": terminals(field[REVERSE:TUTOR]),
    }


def inspect(a, b, lesion=None, tails=()):
    path, head = current()
    with Network(checkpoint=path, lesion=lesion) as n:
        return dict(
            stage=head["stage"],
            sha256=head["sha256"],
            lesion=lesion,
            development=development(n.state["field"]),
            **(
                dict(trajectory=trajectory(n, [(a, b), (a, b)], tails))
                if tails
                else compare(n, a, b)
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="只读观察两个自然输入的 A/B/A 放电差异"
    )
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--lesion", choices=tuple(LESIONS))
    parser.add_argument(
        "--tail",
        action="append",
        default=[],
        help="共同的自然语言后文，按给定顺序拼接；每段结束和输入边界各测一次",
    )
    args = parser.parse_args()
    if any(not t.strip() for t in args.tail):
        parser.error("每段后文必须包含非空白文字")
    print(json.dumps(inspect(args.first, args.second, args.lesion, args.tail)))
