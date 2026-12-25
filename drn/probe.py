"""Counterfactual tests using natural text on disposable copies, never live."""

import itertools
import json

import numpy as np

from .core import Network
from .corpus import DATA
from .english import REST
from .lineage import HOME, load_head
from .stream import probe_stream


def occupancy(n):
    return (n.state["branch"] >> 28) != 0


def gap_probe(path, gap, suffix):
    with Network(checkpoint=path) as intact, Network(checkpoint=path) as lesion:
        starts = occupancy(intact)
        # The only intervention: return the four short-term particles
        # to local resting sites. All contacts, soma and RNG are identical.
        b = lesion.state["branch"]
        b[:] = (b & 0x00FFFFFF) | 0x0F000000
        lesion.audit()
        for n in (intact, lesion):
            n.pulses([REST] * gap)
        retained = int(np.count_nonzero(starts & occupancy(intact)))
        distinct = int(np.count_nonzero(occupancy(intact) != occupancy(lesion)))
        a = probe_stream(intact, suffix, measure=True)
        c = probe_stream(lesion, suffix, measure=True)
        ticks = len(suffix) + sum(x == y for x, y in itertools.pairwise(suffix))
        assert ticks <= 254
        r1 = intact.state["raster"][:ticks]
        r2 = lesion.state["raster"][:ticks]
        return {
            "gap": gap,
            "initially_held": int(starts.sum()),
            "still_occupied": retained,
            "different_branches_at_reentry": distinct,
            "different_PM_drive_samples": int(np.count_nonzero((r1 >> 1) != (r2 >> 1))),
            "different_PM_spikes": int(np.count_nonzero((r1 ^ r2) & 1)),
            "intact": a,
            "transient_removed": c,
        }


def main():
    head = load_head(HOME)
    if not head:
        raise RuntimeError("No live model")
    path = HOME / f"stage-{head['stage']:08d}" / "model.npz"
    data = (DATA / "validation.txt").read_bytes()
    with Network() as fresh:
        naive = probe_stream(fresh, data[:2048], measure=True)
    print(
        json.dumps(
            {
                "stage": head["stage"],
                "naive": naive,
                "live": head["validation"],
                "majority_space": data[:2048].count(b" "),
                "probes": [
                    gap_probe(path, i, data[2048:2175]) for i in (0, 8, 32, 128)
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
