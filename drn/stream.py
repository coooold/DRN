"""Continuous imitation of raw English. No quiz, words, labels or history buffer."""

from .atlas import PAUSE, QUIET
from .core import MOTOR_ONLY


def probe_stream(n, data, previous=None, measure=False):
    """Synchronous reference for historical validation and replay only."""
    events = []
    targets = []
    correct = covered = 0

    def emit():
        nonlocal correct, covered
        n.pulses(events, readout=False)
        if measure:
            # Current BEFORE the sensory depolarization. Not actual output
            # spikes. The readout is diagnostic and cannot affect a dispatch.
            raw = n.state["raster"][: len(events)].reshape(-1, 30, 100)
            scores = (raw >> 1).sum(axis=1)
            for i, y in targets:
                s = scores[i]
                if s.max() > 0 and (s == s.max()).sum() == 1:
                    covered += 1
                    correct += int(s.argmax() == y)
        events.clear()
        targets.clear()

    for c in data:
        if not 32 <= c < 127:
            raise ValueError("Expected normalized printable ASCII")
        if len(events) > 254:
            emit()
        if c == previous:
            events.append((PAUSE, True, False))
        if measure:
            targets.append((len(events), c - 32))
        events.append((c - 32, True, False))
        previous = c
    if events:
        emit()
    return (
        {"chars": len(data), "correct": correct, "covered": covered}
        if measure
        else None
    )


PROTOCOL = "visual4-motor5-frame10"
REST = (QUIET, False, False)


def aligned_events(data, previous=None):
    """Generate complete ten-tick frames. A repeated letter costs a PAUSE site."""
    frame = [REST] * 10
    slot = 0
    for c in data:
        if not 32 <= c < 127:
            raise ValueError("Expected normalized printable ASCII")
        for token in ((PAUSE, c-32) if c == previous else (c-32,)):
            frame[slot] = (token, False, False)
            frame[slot+5] = (token, MOTOR_ONLY, False)
            slot += 1
            if slot == 4:
                yield from frame
                frame = [REST] * 10
                slot = 0
        previous = c
    if slot:
        yield from frame


def feed(n, data, previous=None, *, progress=None):
    """Return the exact character count sealed, excluding PAUSE and rest."""
    events = []
    consumed = reported = 0
    for event in aligned_events(data, previous):
        events.append(event)
        token, channel, _ = event
        if channel == MOTOR_ONLY and token != PAUSE:
            consumed += 1
        if len(events) == 250:  # 25 complete frames
            n.pulses(events, readout=False)
            split_repeat = events[-2][0] == PAUSE
            events = []
            if progress and consumed - reported >= 1024:
                reported = consumed
                if progress(consumed):
                    # A PAUSE at slot four belongs to the following character.
                    # Complete that character before sealing, exactly as replay
                    # would pad its final partial frame.
                    if split_repeat:
                        symbol = data[consumed] - 32
                        n.pulses([(symbol, False, False)] + [REST]*4 +
                                 [(symbol, MOTOR_ONLY, False)] + [REST]*4,
                                 readout=False)
                        consumed += 1
                    return consumed
    if events:
        n.pulses(events, readout=False)
    if progress and reported != consumed:
        progress(consumed)
    return consumed
