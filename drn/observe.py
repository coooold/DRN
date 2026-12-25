"""Free responses to regular omissions in unseen running prose, not curated prompts."""

import json

import numpy as np

from .core import Network
from .corpus import DATA
from .english import read
from .lineage import HOME, load_head
from .stream import probe_stream


def observe(path, data):
    with Network(checkpoint=path) as net:
        b = net.state["branch"]
        readiness = np.bitwise_count((b >> 16) & 15)
        selective = int(
            np.count_nonzero((readiness.min(axis=1) == 0) & (readiness.max(axis=1) > 0))
        )
        responses = correct = 0
        for j in range(0, len(data), 16):
            probe_stream(net, data[j : j + 15])
            predicted = read(net.step())
            responses += int(predicted is not None)
            correct += int(predicted == data[j + 15] - 32)
        return {
            "samples": len(data) // 16,
            "responses": responses,
            "correct": correct,
            "neurons_with_mixed_depletion": selective,
        }


def main():
    last = load_head(HOME)
    if not last:
        raise RuntimeError("Missing lineage")
    data = (DATA / "validation.txt").read_bytes()[4096:6144]
    print(
        json.dumps(
            {
                "stage": last["stage"],
                "naive": observe(None, data),
                "live": observe(
                    HOME / f"stage-{last['stage']:08d}" / "model.npz", data
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
