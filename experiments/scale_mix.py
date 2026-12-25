"""Ordered scale curriculum on the single live lineage. Dry-run unless --commit."""
import hashlib
import json
import numpy as np
from coexist import data
from expanded_mix import expand
from drn import mixed
from drn.core import Network, SAVED
from drn.instruct import render, respond


class ScaleCourse:
    points = {128, 256, 768, 1280, 2304, 3328, 6400, 12544}
    offset = 0
    last = None
    first = early = None

    def prepare(self, bank):
        tests, old, warm, _ = data(681203, 0)
        tests, mix = expand(old, warm, tests, 681203)
        self.panels = [old[:128], warm[:128], *tests[2:5]]
        self.held = tests[5:]
        self.rows = old[:128] + warm[:128] + mix
        if (len(self.rows) != 12544 or len(dict(self.rows)) != len(self.rows)
                or not set(self.rows).issubset(set(bank))
                or {len(a) for _, a in self.rows} != {2, 4, 5, 6}):
            raise ValueError("Invalid scale course")
        self.identity = dict(name="scale-mix-v1", order_seed=681203, warmup=256,
            sha256=hashlib.sha256(json.dumps(self.rows).encode()).hexdigest())

    def continue_at(self, offset):
        self.offset = offset
        self.points = {offset + k for k in (256, 512, 1024, 2048, 4096, 8192)}

    def stream(self, offset):
        for q, a in self.rows[offset:]:
            yield dict(instruction=q, response=a)

    def measure(self, n, count):
        def score(groups):
            with Network(checkpoint=mixed.HOME/"live/model.npz", lesion="frozen") as t:
                t.time = n.time
                for key in SAVED:
                    t.state[key][:] = n.state[key]
                answers = [[render(respond(t, q)[1]) for q, _ in rows] for rows in groups]
                t.audit()
            return [np.array([v == a for v, (_, a) in zip(vs, rows, strict=True)])
                    for vs, rows in zip(answers, groups, strict=True)], answers

        self.last = count
        if self.offset:
            hits, _ = score(self.panels)
            held, answers = score(self.held)
            if count == self.offset:
                self.early = hits[:2]
            result = dict(count=count, ticks=n.time,
                          hits=[int(x.sum()) for x in hits+held],
                          kept=[int((x & y).sum()) for x, y in zip(self.early,hits)],
                          short=[sum(len(x)<k for x in rows) for k, rows in enumerate(answers,4)])
            print("MATCH", json.dumps(result), flush=True)
            return
        if count == 128:
            self.first = score(self.panels[:1])[0][0]
            print("OLD", self.first.sum(), flush=True)
            return
        if count < 256 or self.first is None:
            return
        hits, _ = score(self.panels)
        if count == 256:
            self.early = hits[:2]
        held, answers = score(self.held)
        result = dict(demos=count, mixed=count-256, ticks=n.time,
                      hits=[int(v.sum()) for v in hits],
                      kept=[int((self.first & self.early[0] & hits[0]).sum()),
                            int((self.early[1] & hits[1]).sum())],
                      exact=[int(v.sum()) for v in held],
                      short=[sum(len(x)<k for x in rows) for k, rows in enumerate(answers, 4)])
        print("SCALE", json.dumps(result), flush=True)


if __name__ == "__main__":
    mixed.main(ScaleCourse())
