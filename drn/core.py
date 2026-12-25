"""One time step, with optional batching across command submissions, not across time."""

import ctypes as ct
import os
import re
import subprocess
import weakref
from pathlib import Path

import numpy as np

from . import atlas as a

# Existing False/True mean visual / simultaneous. 2 addresses PM alone.
MOTOR_ONLY = 2
DEFAULT_ENGINE = "DRN-4.3"
CHECKPOINT_VERSION = 26

ROOT = Path(__file__).parent
KEYS = (
    "meta",
    "source",
    "contact",
    "branch",
    "soma",
    "drive",
    "raster",
    "episode",
    "context",
    "association",
    "instruction",
    "routing",
    "collateral",
    "bindings",
    "marks",
    "field",
    "plastic",
)
SAVED = (
    "contact",
    "branch",
    "soma",
    "episode",
    "context",
    "association",
    "instruction",
    "routing",
    "collateral",
    "bindings",
    "marks",
    "field",
    "plastic",
)


def backend():
    dylib = ROOT / "bridge.dylib"
    source = ROOT / "bridge.mm"
    if not dylib.exists() or dylib.stat().st_mtime < source.stat().st_mtime:
        tmp = dylib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-fobjc-arc",
                "-O3",
                "-dynamiclib",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                source,
                "-o",
                tmp,
            ],
            check=True,
        )
        os.replace(tmp, dylib)
    lib = ct.CDLL(str(dylib))
    ptr = ct.c_void_p
    for fn, result, params in [
        ("create", ptr, [ct.c_char_p, ptr]),
        ("destroy", None, [ptr]),
        ("device", ct.c_char_p, [ptr]),
        ("memory", ptr, [ptr, ct.c_int]),
        ("advance", ct.c_int, [ptr, ptr, ct.c_int]),
        ("reason", ct.c_char_p, []),
    ]:
        f = getattr(lib, fn)
        f.restype, f.argtypes = result, params
    return lib


def symbol(c):
    if not isinstance(c, str) or len(c) != 1 or not 32 <= ord(c) <= 126:
        raise ValueError("Expected one printable English ASCII character")
    return ord(c) - 32


class _Allocation:
    """Keep shared Metal memory alive until the last NumPy view is gone."""

    def __init__(self, lib, handle):
        weakref.finalize(self, lib.destroy, handle)


LESIONS = {
    "colony": b"#define NO_COLONY 1\n",
    "tuning": b"#define NO_TUNING 1\n",
    "peer_credit": b"#define NO_PEER_CREDIT 1\n",
    "teaching": b"#define NO_TEACHING 1\n",
    "division": b"#define NO_DIVISION 1\n",
    "afferent_motor": b"#define NO_AFFERENT_MOTOR 1\n",
    "motor_afferent": b"#define NO_MOTOR_AFFERENT 1\n",
    "reciprocal": b"#define NO_AFFERENT_MOTOR 1\n#define NO_MOTOR_AFFERENT 1\n",
    "baseline": b"#define NO_BASELINE 1\n",
    "capture": b"#define NO_AFFERENT_CAPTURE 1\n",
    "selectivity": b"#define NO_SELECTIVITY 1\n",
    "exchange": b"#define NO_EXCHANGE 1\n",
    "feedback": b"#define NO_AFFERENT_FEEDBACK 1\n",
    "frozen_cross": b"#define FREEZE_AFFERENTS 1\n#define NO_CROSS 1\n",
    "frozen_arbor": b"#define FREEZE_AFFERENTS 1\n#define NO_SHARED_ARBOR 1\n",
    "frozen": b"#define FREEZE_AFFERENTS 1\n",
    "persistent": b"#define NO_PERSISTENT 1\n",
    "scaling": b"#define NO_SCALING 1\n",
    "coherence": b"#define NO_COHERENCE 1\n",
    "habituation": b"#define NO_HABITUATION 1\n",
    "cortical": b"#define NO_INTERNEURONAL 1\n",
    "plateau": b"#define NO_PLATEAU 1\n",
    "arbors": b"#define NO_ARBOR_DRIVE 1\n",
    "tonic": b"#define NO_TONIC 1\n",
    "slow": b"#define NO_SLOW_DENDRITES 1\n",
    "inhibition": b"#define NO_FEEDBACK_INHIBITION 1\n",
    "saturation": b"#define NO_SATURATION 1\n",
}


# Orthogonal structural ablations during frozen evaluation.
for mechanism in ("division", "afferent_motor", "motor_afferent", "reciprocal"):
    LESIONS["frozen_" + mechanism] = LESIONS["frozen"] + LESIONS[mechanism]


class Network:
    """Single-threaded owner. Do not edit buffers during a dispatch."""

    def __init__(
        self, seed=17, checkpoint=None, *, engine=None, plasticity="local", lesion=None
    ):
        self.lib = backend()
        self.time = 0
        self.progress = (0, 0)
        if checkpoint:
            with np.load(checkpoint, allow_pickle=False) as z:
                version, seed, self.time, *p = z["info"].tolist()
                if version not in (
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    21,
                    22,
                    23,
                    24,
                    25,
                    26,
                ):
                    raise ValueError(
                        "Incompatible checkpoint: expected a DRN v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25 or v26 checkpoint."
                    )
                self.progress = tuple(p)
        self.seed = seed
        initial = a.build(seed)
        sizes = np.array([v.nbytes for v in initial], dtype=np.uintp)
        self.engine = engine or os.getenv("DRN_ENGINE", DEFAULT_ENGINE)
        shader = (ROOT / "dynamics.metal").read_bytes() + (
            ROOT / "association.metal"
        ).read_bytes()
        if b"// LIVE_COLONY" in shader:
            if a.MAIN_RISE:
                layer = (ROOT / "compact.metal").read_bytes().replace(
                    b"// METRIC_UPDATE", (ROOT / "metric.metal").read_bytes()
                )
                # Compact and its disposable assays share one Metal template.
                # Replace complete dimension/address tokens, never random keys.
                layout = {416: a.PAIRS, 417: a.PAIRS + 1, 832: a.WIDTH,
                          200000: a.SYN-a.COLONY, 485000: a.RELEASE-a.COLONY,
                          490000: a.METRIC-a.COLONY}
                layer = re.sub(rb"\b(416|417|832|200000|485000|490000)(?=u?\b)",
                               lambda m: str(layout[int(m[1])]).encode(), layer)
                shader = (f"#define FIT_WIDTH {a.PAIRS}u\n".encode()
                          + (ROOT / "rise.metal").read_bytes() + shader)
            else:
                layer = (ROOT / "develop.metal").read_bytes().replace(
                    b"// COLONY_INCLUDE", (ROOT / "colony.metal").read_bytes()
                )
            shader = shader.replace(b"// LIVE_COLONY", layer)
        if plasticity != "local":
            raise ValueError("Only the common local plasticity rule is available")
        self.plasticity = plasticity
        self.lesion = lesion
        if lesion is not None:
            if lesion not in LESIONS or not checkpoint:
                raise ValueError("Ablations require a known mechanism and a checkpoint")
            shader = LESIONS[lesion] + shader
        if self.engine in ("DRN-4", "DRN-4.1", "DRN-4.2", "DRN-4.3"):
            shader = (
                b"#define EVENTS 1\n" + shader + (ROOT / "events.metal").read_bytes()
            )
            if self.engine == "DRN-4.3":
                shader = b"#define TILE43 1\n" + shader
            if self.engine in ("DRN-4.2", "DRN-4.3"):
                shader = (
                    b"#define PACKED 1\n"
                    + shader
                    + (ROOT / "packed.metal").read_bytes()
                )
            if self.engine in ("DRN-4.1", "DRN-4.2", "DRN-4.3"):
                shader = b"#define HOT 1\n" + shader
        else:
            raise ValueError(self.engine)
        import hashlib

        self.kernel_hash = hashlib.sha256(shader).hexdigest()
        self.handle = self.lib.create(shader, sizes.ctypes.data)
        if not self.handle:
            raise RuntimeError(self.lib.reason().decode())
        self._allocation = _Allocation(self.lib, self.handle)
        self.device = self.lib.device(self.handle).decode()
        self.state = {}
        for i, (name, x) in enumerate(zip(KEYS, initial)):
            raw = (ct.c_byte * x.nbytes).from_address(self.lib.memory(self.handle, i))
            raw.owner = self._allocation
            v = np.frombuffer(raw, dtype=x.dtype).reshape(x.shape)
            v[:] = x
            self.state[name] = v
        for k in KEYS[:2]:
            self.state[k].flags.writeable = False
        if checkpoint:
            with np.load(checkpoint, allow_pickle=False) as z:
                for key in SAVED[
                    : {
                        3: 3,
                        4: 3,
                        5: 4,
                        6: 6,
                        7: 8,
                        8: 8,
                        9: 9,
                        10: 11,
                        11: 13,
                        12: 13,
                        13: 13,
                        14: 13,
                        15: 13,
                        16: 13,
                        17: 13,
                        18: 13,
                        19: 13,
                        20: 13,
                        21: 13,
                        22: 13,
                        23: 13,
                        24: 13,
                        25: 13,
                        26: 13,
                    }[version]
                ]:
                    v = z[key]
                    if a.MAIN_RISE and key == "field" and version in (24, 25):
                        a.widen_compact(self.state[key], v, version)
                        continue
                    if (11 <= version <= 16 and key in ("field", "plastic")) or (
                        17 <= version <= 24 and key == "field"
                    ):
                        # Extension only: all existing traces and synapses survive.
                        prior = (
                            self.state[key][
                                : 32 if version <= 12 else 64 if version <= 14 else 96
                            ]
                            if key == "plastic"
                            else self.state[key][
                                : {
                                    11: 488,
                                    12: 40488,
                                    13: 41072,
                                    14: 41172,
                                    15: 41556,
                                    16: 107104,
                                    17: a.EVIDENCE,
                                    18: a.PRESSURE,
                                    19: a.TUTOR,
                                    20: a.RECEPTIVE,
                                    21: a.CROSS,
                                    22: a.ARBOR,
                                    23: a.COLONY,
                                    24: a.V24_END,
                                }[version]
                            ]
                        )
                        if v.shape != prior.shape or v.dtype != prior.dtype:
                            raise ValueError("Invalid predecessor state")
                        prior[:] = v
                        continue
                    if (
                        v.dtype != self.state[key].dtype
                        or v.shape != self.state[key].shape
                    ):
                        raise ValueError("Invalid state")
                    if version == 3 and key == "soma" and np.any(v >> 24):
                        raise ValueError("Unexpected v3 soma metadata")
                    self.state[key][:] = v
            self.audit()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if getattr(self, "handle", None):
            self.state.clear()
            self._allocation = None
            self.handle = None

    def __del__(self):
        self.close()

    def save(self, path):
        if self.lesion:
            raise RuntimeError("Read-only ablation")
        tmp = str(path) + ".tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(
                f,
                info=[CHECKPOINT_VERSION, self.seed, self.time, *self.progress],
                **{k: self.state[k] for k in SAVED},
            )
        os.replace(tmp, path)

    def step(self, sensory=None, reward=False, imitate=False):
        token = a.QUIET if sensory is None else symbol(sensory)
        return self.pulses([(token, imitate, reward)])[0]

    def pulses(self, events, *, readout=True):
        # command encoding: scalar reward, receptor ID, peripheral imitation flag
        if not self.handle:
            raise RuntimeError("Network closed")
        if not events:
            return np.zeros((0, 100), np.int32)
        if len(events) > 256:
            if not readout:
                for j in range(0, len(events), 256):
                    self.pulses(events[j : j + 256], readout=False)
                return None
            return np.concatenate(
                [self.pulses(events[j : j + 256]) for j in range(0, len(events), 256)]
            )
        data = np.empty((len(events), 4), np.uint32)
        for j, (token, imitate, reward) in enumerate(events):
            if (
                not (
                    isinstance(token, int)
                    and (0 <= token <= a.PAUSE or token == a.QUIET)
                )
                or imitate not in (False, True, MOTOR_ONLY)
                or reward not in (False, True)
            ):
                raise ValueError("Invalid event")
            data[j] = (
                (self.seed + 0x9E3779B9 * (self.time + j + 1)) & 0xFFFFFFFF,
                int(reward),
                token + 256 * int(imitate),
                j,
            )
        if self.lib.advance(self.handle, data.ctypes.data, len(data)):
            raise RuntimeError(self.lib.reason().decode())
        self.time += len(data)
        if not readout:
            return None
        raster = self.state["raster"][: len(data)].reshape(-1, 30, 100)
        return (raster & 1).sum(axis=1, dtype=np.int32)

    def audit(self):
        field = self.state["field"]
        if (
            np.any(np.abs(field[:352].astype(np.int64)) > 8192)
            or np.any(field[352:384] < 0)
            or np.any(field[352:384] >= 2048)
            or np.any(field[384:484] < 0)
            or np.any(field[384:484] > 32)
            or np.any(field[484:40488] < 0)
            or np.any(field[488:40488] > 32)
            or np.any(np.abs(field[40488:40840].astype(np.int64)) > 49152)
            or np.any(field[40840:41172] < 0)
            or np.any(field[40840:40872] >= 2048)
            or np.any(field[40872:41072] > 128)
            or np.any(field[41072:41172] > 12288)
            or np.any(np.abs(field[41172:41524].astype(np.int64)) > 10240)
            or np.any(field[41524:41568] < 0)
            or np.any(field[41524:41556] >= 2048)
        ):
            raise AssertionError("invalid local dynamics")
        joint, possible = field[41556:41568].reshape(6, 2).T
        sizes = np.array(a.SIZES[1:-1])
        if np.any(joint > possible) or np.any(possible > 256 * sizes * (sizes - 1)):
            raise AssertionError("invalid synchrony trace")
        if (
            np.any(np.abs(field[107104:107456].astype(np.int64)) > 1024)
            or np.any(field[107456:107488] < 0)
            or np.any(field[107456:107488] >= 2048)
            or np.any(field[107488 : a.EVIDENCE] < 0)
            or field[107488 : a.EVIDENCE].sum() > 8192
        ):
            raise AssertionError("invalid persistent or load trace")
        evidence = field[a.EVIDENCE : a.EVIDENCE + 100]
        mean = field[a.EVIDENCE + 200 : a.AFFERENT]
        if np.any(mean < 0) or np.any(mean > 512 * 128):
            raise AssertionError("invalid activity baseline")
        load = field[a.EVIDENCE + 100 : a.EVIDENCE + 200]
        if (
            np.any(evidence < 0)
            or np.any(evidence > 512)
            or np.any(load < 0)
            or load.sum() > 8192
        ):
            raise AssertionError("invalid afferent trace")
        if np.any(field[a.TUTOR : a.RECEPTIVE].view(np.uint32) & 0xFFFF8080):
            raise AssertionError("invalid teaching trace")
        inputs = field[a.RECEPTIVE : a.EXPECTED]
        if np.any(np.bitwise_count(inputs & 65535) != 8) or np.any(
            np.abs(inputs >> 16) >= 1024
        ):
            raise AssertionError("invalid receptive particles or error")
        if (
            np.any(np.abs(field[a.EXPECTED : a.TAGGED].astype(np.int64)) > 512)
            or np.any(field[a.TAGGED : a.CROSS] < 0)
            or np.any(field[a.TAGGED : a.CROSS] > 127)
        ):
            raise AssertionError("invalid prediction baseline or eligibility")
        cross = field[a.CROSS : a.MERIT]
        if (
            np.any(np.bitwise_count(cross & 65535) != 8)
            or np.any(np.abs(cross >> 16) >= 1024)
            or np.any(np.abs(field[a.MERIT : a.ARBOR].astype(np.int64)) > 1024)
        ):
            raise AssertionError("invalid assembly credit or particles")
        boutons = field[a.ARBOR : a.PLATEAUS].view(np.uint32)
        plateaus = field[a.PLATEAUS : a.COLONY].view(np.uint32)
        if (
            np.any((boutons >> 24) >= 100)
            or np.any(np.bitwise_count(boutons & 0xFFFFFF) != 8)
            or np.any(plateaus >= (256 << 11))
            or np.any((plateaus > 0) & (plateaus < 2048))
        ):
            raise AssertionError("invalid plateau or bouton")
        if a.MAIN_RISE:
            tail = field[a.ROUNDING : a.RISE_TRACE].view(np.int16)
            weights = field[a.SYN:a.SYN+200*a.WIDTH]
            release = field[a.RELEASE:a.RELEASE+a.WIDTH]
            if (np.any(weights < -1536) or np.any(weights > 1536)
                    or np.any(release < -768) or np.any(release > 768)
                    or not np.isfinite(field[a.METRIC : a.ROUNDING].view(np.float32)).all()
                    or np.any(tail < -2048) or np.any(tail > 2048)
                    or not 0 <= field[a.RISE_TRACE] <= 256):
                raise AssertionError("invalid compact metric, rounding or leak")
        pressure = field[a.PRESSURE : a.DAUGHTERS]
        if np.any(pressure < 0) or np.any(pressure > 15):
            raise AssertionError("invalid division pressure")
        for slab in np.array_split(field[a.DAUGHTERS : a.TUTOR].view(np.uint32), 16):
            if np.any(slab >> 24) or np.any(np.bitwise_count(slab) != 8):
                raise AssertionError("daughter or reciprocal pool imbalance")
        distal = field[a.AFFERENT : a.PRESSURE].view(np.uint32)
        if np.any(distal >> 24) or np.any(np.bitwise_count(distal) != 8):
            raise AssertionError("afferent pool imbalance")
        pools = field[41568:107104].view(np.uint32)
        if np.any(pools >> 16) or np.any(np.bitwise_count(pools) != 8):
            raise AssertionError("habituation pool imbalance")
        for sheet in self.state["plastic"]:
            if np.any(sheet >> 24) or np.any(np.bitwise_count(sheet) != 8):
                raise AssertionError("plastic pool imbalance")
        if np.any(np.bitwise_count(self.state["association"]) != 16):
            raise AssertionError("association pool imbalance")
        collateral = self.state["collateral"]
        if np.any(collateral >> 24) or np.any(np.bitwise_count(collateral) != 8):
            raise AssertionError("motor collateral pool imbalance")
        routes = self.state["routing"]
        if np.any(np.bitwise_count(routes) != 8):
            raise AssertionError("routing pool imbalance")
        bindings = self.state["bindings"]
        if np.any(bindings >> 16) or np.any(np.bitwise_count(bindings) != 8):
            raise AssertionError("relative binding pool imbalance")
        marks = self.state["marks"]
        trace = self.state["instruction"]
        if (
            np.any(marks[:208] >> 16)
            or marks[208] > 16
            or (not trace[0] and marks.any())
            or (trace[0] != 3 and marks[209])
        ):
            raise AssertionError("invalid transient word marks")
        if (
            trace[0] > 4
            or trace[2] > 8
            or trace[3] > 16
            or trace[4] > 2
            or trace[5] >= 64
            or trace[6] > trace[2]
            or trace[7] > int(trace[0] >= 3)
            or np.any(trace[8 + int(trace[2]) :])
            or (not trace[0] and trace.any())
        ):
            raise AssertionError("invalid instruction trace")
        context = self.state["context"]
        if (
            np.any(context[:16] >= 1024)
            or np.any(context[16:21] > 95)
            or context[21] > 17
            or context[22] > 2
            or context[23] >= 64
            or context[24] > 96
            or context[25] > 26
            or context[26] > 114
            or context[27] > 71
            or context[28] > 31
            or np.any(context[29:])
            or (context[22] != 2 and (context[24] or context[25]))
            or (context[22] == 2 and not context[24])
        ):
            raise AssertionError("invalid associative context")
        # Low 16 bits are per-cell firing positions, never character IDs.
        # All sensory cells observe the same episode clock, even silent ones.
        episode = self.state["episode"]
        packed = episode[:3000]
        clock = int(packed[0]) >> 16
        length, phase, writing = clock & 31, (clock >> 5) & 15, clock >> 9
        gates = episode[3000:]
        if (
            length > 16
            or phase > 6
            or writing > 1
            or (phase and (writing or not length))
            or (length and not (writing or phase))
            or np.any((packed >> 16) != clock)
            or np.any((packed & 65535) >> length)
            or np.any(gates != gates[0])
            or gates[0] > 114
        ):
            raise AssertionError("invalid sensory episode")

        for name, bits, count, pairs in [
            ("contact", 24, 8, 4),
            ("branch", 16, 8, 0),
            ("soma", 16, 8, 4),
        ]:
            x = self.state[name].reshape(-1)
            for j in range(0, len(x), 500000):
                y = x[j : j + 500000]
                if np.any(np.bitwise_count(y & ((1 << bits) - 1)) != count):
                    raise AssertionError(name + " pool imbalance")
                if name == "branch":
                    for shift in (16, 24):
                        if np.any(np.bitwise_count((y >> shift) & 255) != 4):
                            raise AssertionError("branch compartment imbalance")
                    continue
                if name == "soma":
                    self._audit_marks(y, self.state["meta"][j : j + len(y)], j)
                    y = y & 0xFFFFFF
                z = y >> bits
                mask = sum(1 << (2 * i) for i in range(pairs))
                if np.any(((z ^ (z >> 1)) & mask) != mask) or np.any(z >> (2 * pairs)):
                    raise AssertionError(name + " marker imbalance")

    @staticmethod
    def _audit_marks(soma, meta, offset):
        # Metadata is meaningful only while its associated particle is bound.
        marks = soma >> 24
        region = meta & 15
        trace = (soma & (1 << 20)) != 0
        spike = (soma & (1 << 16)) != 0
        visual = (region == 0) & trace & (np.bitwise_count(marks & 127) == 1)
        cue = np.arange(offset, offset + len(soma)) % 100 == a.SPEAK
        motor = (
            (region == 7)
            & ((marks & 126) == 0)
            & (((marks & 1) == 0) | spike)
            & (((marks & 128) == 0) | (trace & cue))
        )
        if np.any((marks != 0) & ~visual & ~motor):
            raise AssertionError("soma trace conformation")

    def stats(self):
        c = self.state["contact"]
        return {
            "ticks": self.time,
            "afferent_stable": int(
                np.bitwise_count(
                    self.state["field"][a.AFFERENT : a.PRESSURE] >> 16
                ).sum()
            ),
            **developmental_counts(self.state["field"]),
            **teaching_counts(self.state["field"]),
            "tuned_inputs": int(
                np.count_nonzero(
                    np.bitwise_count(
                        self.state["field"][a.RECEPTIVE : a.EXPECTED] & 0xFF00
                    )
                    != 4
                )
            ),
            "plastic_active": int(np.count_nonzero(self.state["plastic"] >> 8)),
            "plastic_stable": int(np.bitwise_count(self.state["plastic"] >> 16).sum()),
            "primed": int(np.count_nonzero(self.state["branch"] >> 28)),
            "depleted": int(np.count_nonzero((self.state["branch"] & 0xF0000) == 0)),
            "contacts": int(np.count_nonzero(c & 0xFFFF00)),
            "distal": int(np.count_nonzero(c[24, :, 9] & 0xFFFF00)),
            "stable": int(np.bitwise_count(c & 0xFF0000).sum()),
            "association_contacts": int(
                np.count_nonzero(self.state["association"] >> 16)
            ),
            "association_bound": int(
                np.bitwise_count(self.state["association"] >> 16).sum()
            ),
            "collateral_tagged": int(
                np.bitwise_count(self.state["collateral"] & 0xFF00).sum()
            ),
            "collateral_stable": int(
                np.bitwise_count(self.state["collateral"] & 0xFF0000).sum()
            ),
            "binding_contacts": int(np.count_nonzero(self.state["bindings"] >> 8)),
            "binding_bound": int(np.bitwise_count(self.state["bindings"] >> 8).sum()),
            "routing_contacts": int(np.count_nonzero(self.state["routing"] & 0xFFFF00)),
            "routing_bound": int(
                np.bitwise_count(self.state["routing"] & 0xFFFF00).sum()
            ),
            "arbors": int(np.count_nonzero(self.state["branch"] & 0xFF00)),
            "spikes": [
                int(np.count_nonzero(x & 65536))
                for x in np.split(self.state["soma"], a.OFF[1:-1] * 100)
            ],
        }


def developmental_counts(field):
    def mass(s):
        return int(np.bitwise_count(s >> 16).sum())

    return {
        "differentiated": int(np.count_nonzero(field[a.PRESSURE : a.DAUGHTERS] >= 8)),
        "daughter_stable": mass(field[a.DAUGHTERS : a.FORWARD]),
        "sensory_motor_stable": mass(field[a.FORWARD : a.REVERSE]),
        "motor_sensory_stable": mass(field[a.REVERSE : a.TUTOR]),
    }


def teaching_counts(field):
    # Two confidence values per cell. Do not count a transient pulse as experience.
    traces = field[a.TUTOR : a.RECEPTIVE]
    confidence = (traces[:, None] >> np.array([0, 8])) & 31
    return {
        "trusted_compartments": int((confidence >= 4).sum()),
        "teaching_pulses": int(np.bitwise_count(traces & 0x2020).sum()),
    }
