"""Passive sensory exposure and causal probes. No imitation or publication.

listen() advances only its caller's in-memory Network. The optional assay uses
short-lived, sequential probes of one verified checkpoint, never a writer.
"""

import argparse
import json
import random
from collections import Counter

import numpy as np

from .atlas import AFFERENT, EVIDENCE, PRESSURE, SIZES
from .english import REST, read


def _validate(data):
    if not isinstance(data, bytes) or not data or min(data) < 32 or max(data) > 126:
        raise ValueError("Expected nonempty printable ASCII bytes")


def _frames(data):
    # A constant sensory cadence lets the receptor recover even on doubled
    # letters. A pause *only* before repeats would reveal the next stimulus.
    for value in data:
        yield REST
        yield value - 32, False, False


def _winner(drive):
    peak = drive.max()
    return (
        int(drive.argmax())
        if peak > 0 and np.count_nonzero(drive == peak) == 1
        else None
    )


def _score(rows, block, counts, previous):
    # PM raster at the quiet tick BEFORE each character. Do not sample the
    # character's own tick, choose a latency retrospectively, or force speech.
    quiet = rows[: 2 * len(block) : 2].reshape(len(block), 30, 100)
    currents = (quiet >> 1).sum(axis=1)
    spikes = (quiet & 1).sum(axis=1)
    for value, drive, votes in zip(block, currents, spikes, strict=True):
        target = value - 32
        prediction = _winner(drive)
        spoken = read(votes)
        counts["current_covered"] += int(prediction is not None)
        counts["current_hits"] += int(prediction == target)
        counts["spike_covered"] += int(spoken is not None)
        counts["spike_hits"] += int(spoken == target)
        if previous is not None:
            counts["copy_hits"] += int(previous == target)
            if target != previous and value != 32:
                counts["noncopy_chars"] += 1
                counts["noncopy_current_hits"] += int(prediction == target)
                counts["noncopy_spike_hits"] += int(spoken == target)
        previous = target
    return previous


def _sensory_drive(net):
    # The last dendrite pass consumed the *previous* soma. In the current
    # engine the receptor is stimulated only in the following neuron pass.
    # Take raw signed branch drive, not the already-stimulated V soma.
    v = net.state["drive"][: SIZES[0] * 100 * 10]
    return _winner(v.reshape(SIZES[0], 100, 10).sum(axis=(0, 2)))


def listen(net, data, *, measure=False, batch=128, sensory=False):
    """Process one chunk of continuous text. Chunk edges add no extra ticks.

    The same events reach the network with or without measurement. Each batch
    fits the 256-tick raster, which is overwritten on the next submission.
    Sensory diagnostics use one frame per submission: drive has no history.
    """
    _validate(data)
    if type(batch) is not int or not 1 <= batch <= 128:
        raise ValueError("Expected 1..128 characters per batch")
    if sensory:
        if not measure:
            raise ValueError("Sensory diagnostics require measurement")
        batch = 1
    counts = Counter(
        noncopy_chars=0, noncopy_current_hits=0, noncopy_spike_hits=0, copy_hits=0
    )
    previous = None
    start = net.time
    for pos in range(0, len(data), batch):
        block = data[pos : pos + batch]
        net.pulses(list(_frames(block)), readout=False)
        if sensory:
            forecast = _sensory_drive(net)
            target = block[0] - 32
            counts["sensory_covered"] += int(forecast is not None)
            counts["sensory_hits"] += int(forecast == target)
            counts["noncopy_sensory_hits"] += int(
                previous is not None
                and previous != target
                and target != 0
                and forecast == target
            )
        if measure:
            previous = _score(net.state["raster"], block, counts, previous)
    if net.time - start != 2 * len(data):
        raise RuntimeError("Unexpected sensory clock")
    if measure:
        return dict(
            counts,
            chars=len(data),
            ticks=net.time - start,
            copy_trials=len(data) - 1,
            majority_hits=max(Counter(data).values()),
        )
    return len(data)


def predict(net, data):
    """Diagnostic only. Record evidence before exposing each new stimulus."""
    _validate(data)
    hits = covered = noncopy = trials = 0
    previous = None
    start = net.time
    for byte in data:
        net.pulses([REST], readout=False)
        choice = _winner(net.state["field"][EVIDENCE : EVIDENCE + 100])
        target = byte - 32
        hits += int(choice == target)
        covered += int(choice is not None)
        if previous is not None and target and target != previous:
            noncopy += int(choice == target)
            trials += 1
        net.pulses([(target, False, False)], readout=False)
        previous = target
    if net.time - start != 2 * len(data):
        raise RuntimeError("Forecast clock mismatch")
    return {
        "hits": hits,
        "covered": covered,
        "chars": len(data),
        "noncopy_hits": noncopy,
        "noncopy_trials": trials,
        "majority": max(Counter(data).values()),
    }


def _chemistry(net):
    """Net changes only. Do not count transient markers as formed contacts."""
    stats = {}
    if "field" in net.state:
        from .core import developmental_counts

        stats["development"] = developmental_counts(net.state["field"])
        terminals = net.state["field"][AFFERENT:PRESSURE].reshape(-1, 100)
        stats["afferent"] = {
            "stable": int(np.bitwise_count(terminals >> 16).sum()),
            "occupied": int(np.count_nonzero(terminals >> 8)),
            "mobile": int(np.bitwise_count(terminals & 0xFF00).sum()),
        }
    for name in ("contact", "plastic"):
        mobile = stable = active = 0
        for slab in net.state[name]:
            active += int(np.count_nonzero(slab & 0xFFFF00))
            mobile += int(np.bitwise_count(slab & 0xFF00).sum())
            stable += int(np.bitwise_count(slab & 0xFF0000).sum())
        stats[name] = {"occupied": active, "mobile": mobile, "stable": stable}
    return stats


def _quiet(net, ticks):
    while ticks:
        width = min(256, ticks)
        net.pulses([REST] * width, readout=False)
        ticks -= width


def assay(
    open_net, exposure, evaluation, *, seed=1701, rest=128, assess=None, consume=listen
):
    """Equal-time controls. The evaluation never precedes the exposure.

    Scores are online (the next stimulus is still allowed to change state).
    A rest interval reduces immediate carry-over; it does not freeze learning
    or establish that an effect was caused by permanent synaptic changes.
    """
    _validate(exposure)
    if assess is None:
        _validate(evaluation)
    if type(rest) is not int or rest < 0:
        raise ValueError("Expected nonnegative rest ticks")
    shuffled = bytearray(exposure)
    random.Random(seed).shuffle(shuffled)
    if shuffled == exposure:
        raise ValueError("No order contrast; provide more varied text")
    results = {}
    for name, signal in (
        ("quiet", None),
        ("shuffled", bytes(shuffled)),
        ("ordered", exposure),
    ):
        with open_net() as net:
            start = net.time
            before = _chemistry(net)
            if signal is None:
                _quiet(net, 2 * len(exposure))
            else:
                consume(net, signal)
            _quiet(net, rest)
            if net.time - start != 2 * len(exposure) + rest:
                raise RuntimeError("Unequal exposure clocks")
            after = _chemistry(net)
            # Sample immediately before assessment so test stimuli can't
            # contribute to the exposure's reported structural changes.
            delta = {
                sheet: {k: v - before[sheet][k] for k, v in values.items()}
                for sheet, values in after.items()
            }
            scores = (
                listen(net, evaluation, measure=True, sensory=True)
                if assess is None
                else assess(net, evaluation)
            )
            net.audit()
            results[name] = {"delta": delta, "evaluation": scores}
    return results


def _clear_study(open_net, exposure, seeds):
    """Fresh disposable state per order and condition. No guiding examples."""
    from .clear_run import summary
    from .materials import panel
    from .monitor import retention
    from .transfer import evaluate_on
    from .wiki import feed_passive

    pack = panel("clear")
    measurements = []
    for seed in seeds:

        def assess(net, groups, seed=seed):
            return evaluate_on(net, groups, shuffle_seed=seed)

        with open_net() as net:
            before = assess(net, pack)
        trial = assay(open_net, exposure, pack, assess=assess, consume=feed_passive)
        trial["before"] = {"evaluation": before}
        measurements.append(trial)
    scores = {
        name: [trial[name]["evaluation"] for trial in measurements]
        for name in measurements[0]
    }

    def outcomes(result):
        return [ok for group in result.values() for ok in group["correct"]]

    return {
        name: {
            "mean": summary(pack, rows),
            "vs_before": [
                retention(outcomes(a), outcomes(b))
                for a, b in zip(scores["before"], rows, strict=True)
            ],
            "delta": measurements[0][name].get("delta"),
        }
        for name, rows in scores.items()
    }


def probe(chars, *, clear=False, forecast=False):
    """Opt-in only, for an idle training window. No lineage writes or locks."""
    from .core import Network
    from .corpus import DATA
    from .monitor import current
    from .wiki import catalog, idle

    if clear and forecast:
        raise ValueError("Choose one assay")
    if not 1 <= chars <= 65536:
        raise ValueError("Use 1..65536 exposure characters")
    path, head = current()
    idle(head)
    if catalog()["splits"]["train"]["sha256"] != head["corpus"]:
        raise RuntimeError("Live corpus mismatch")
    with (DATA / "train.txt").open("rb") as f:
        f.seek(head["cursor"])
        exposure = f.read(chars)
    with (DATA / "validation.txt").open("rb") as f:
        f.seek(32768)
        evaluation = f.read(2048)
    if len(exposure) != chars or len(evaluation) != 2048:
        raise ValueError("Not enough corpus; refusing to rewind")

    def open_net():
        idle(head)
        if current()[1] != head:
            raise RuntimeError("Live advanced during measurement")
        net = Network(checkpoint=path, engine=head["engine"])
        if net.time != head["ticks"] or net.kernel_hash != head["kernel"]:
            net.close()
            raise RuntimeError("Clock or kernel mismatch")
        return net

    if clear:
        from .clear_run import SEEDS

        results = _clear_study(open_net, exposure, SEEDS)
    elif forecast:
        results = assay(open_net, exposure, evaluation, assess=predict)
    else:
        results = assay(open_net, exposure, evaluation)
    if current()[1] != head:
        raise RuntimeError("Live advanced during measurement")
    return {
        "stage": head["stage"],
        "sha256": head["sha256"],
        "cursor": head["cursor"],
        "exposure_chars": chars,
        "suite": "clear" if clear else ("forecast" if forecast else "prose"),
        "conditions": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅在训练空闲时执行纯感知只读对照")
    parser.add_argument("--probe", required=True, type=int, metavar="CHARS")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--forecast", action="store_true", help="每个新刺激前测感觉联想证据，不是发声"
    )
    suite.add_argument(
        "--clear", action="store_true", help="用新指令课替代正文预测测验"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            probe(args.probe, clear=args.clear, forecast=args.forecast), indent=2
        )
    )
