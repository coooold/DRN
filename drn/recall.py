"""Delayed observation of natural requests, with no task-specific response window."""

import json
from .core import Network
from .materials import panel
from .english import REST
from .instruct import stimulus, observe_response, render
from .scoring import grade


def delayed(path, prompts, gap, cue):
    observations = []
    with Network(checkpoint=path) as net:
        for text in prompts:
            events = stimulus(text)
            net.pulses(
                events[:-1] + [REST] * gap + ([events[-1]] if cue else []),
                readout=False,
            )
            ended, row = observe_response(net)
            observations.append((ended, render(row), row))
        net.audit()
    return observations


def current_score(path, *, suite="recall", gaps=(8, 16, 32)):
    items = [row for group in panel(suite).values() for row in group]
    prompts = [q for q, _ in items]
    result = dict(sequences=len(items), gaps=gaps)
    for name, cue in (("cued", True), ("quiet", False)):
        result[name] = [
            grade(items, delayed(path, prompts, gap, cue), {})["hits"] for gap in gaps
        ]
    return result


if __name__ == "__main__":
    from .monitor import current

    print(json.dumps(current_score(current()[0])))
