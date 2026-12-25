"""Hand-specified cortical graph. Column adjacency, not flat address distance."""

import numpy as np

REGIONS = ("V", "vOT", "pST", "aMT", "IPL", "IFG45", "IFG44", "PM")
SIZES = (30, 50, 60, 70, 60, 50, 50, 30)
# name, adjacent fields, threshold, leak denominator, background interval
BLUEPRINT = (
    ("V", ("vOT",), 5, 1, 4096),
    ("vOT", ("V", "pST", "aMT"), 4, 2, 2048),
    ("pST", ("vOT", "IPL", "aMT"), 4, 3, 2048),
    ("aMT", ("vOT", "pST", "IFG45"), 5, 5, 1024),
    ("IPL", ("pST", "IFG44"), 5, 7, 1024),
    ("IFG45", ("aMT", "IFG44"), 5, 5, 2048),
    ("IFG44", ("IPL", "IFG45", "PM"), 4, 3, 2048),
    ("PM", ("IFG44",), 4, 1, 4096),
)
# v18: afferent evidence, activity trace and distal sensory terminals.
PERSIST_DEND = 107104
PERSIST_ACTIVE = 107456
EVIDENCE = 107588
AFFERENT = EVIDENCE + 300
# Each distal population has two dormant daughters. Conflict pressure is
# separate from all conserved synaptic particle pools.
SITES = 128 * 256
PRESSURE = AFFERENT + SITES * 100
DAUGHTERS = PRESSURE + SITES
FORWARD = DAUGHTERS + SITES * 2 * 100
REVERSE = FORWARD + 100 * 100
TUTOR = REVERSE + 100 * 100
N = 40000
RECEPTIVE = TUTOR + N
EXPECTED = RECEPTIVE + 64 * 11 * 200
TAGGED = EXPECTED + 64 * 11
CROSS = TAGGED + 200
MERIT = CROSS + 352 * 11
ARBOR = MERIT + 352
PLATEAUS = ARBOR + 128 * 2048 * 4
COLONY = PLATEAUS + 128
# v26 inserts space inside the compact banks; all unrelated words survive.
V24_END = COLONY + 490000
V25_TILES = 416 * 417
V25_END = V24_END + 2 * V25_TILES + 41600 + 1
PAIRS = 2080
WIDTH = PAIRS * 2
EXTRA = WIDTH - 832
SYN = COLONY + 200000 + EXTRA
RELEASE = COLONY + 485000 + 201 * EXTRA
METRIC = V24_END + 202 * EXTRA
TILE_WORDS = PAIRS * (PAIRS + 1)
ROUNDING = METRIC + 2 * TILE_WORDS
RISE_TRACE = ROUNDING + 100 * PAIRS
FIELD_SIZE = RISE_TRACE + 1
MAIN_RISE = True
D = 10 * N
OFF = np.cumsum((0,) + SIZES)
# A dormant opportunity is NOT a conducting edge.
FAR = 1 << 31
# Twelve particles per contact: eight binding resources + four marker pools.
EMPTY = 0xAA0000FF
REST = 0xAA00FF
START, SPEAK, END, PAUSE = 95, 96, 97, 98
QUIET = 255


def bound(n):
    """Eight particles in free and labile positions."""
    return ((1 << (8 - n)) - 1) | (((1 << n) - 1) << 8)


def cluster(n):
    """Hand assembled, slow-dissociating axonal scaffold; not immutable."""
    return 0xAA000000 | ((1 << (8 - n)) - 1) | (((1 << n) - 1) << 16)


def build(seed):
    rng = np.random.default_rng(seed)
    # metadata, contact source, synapse, branch, soma, branch drive, motor raster
    meta = np.zeros(N, np.uint32)
    src = np.empty((25, N, 10), np.uint32)
    syn = np.full_like(src, EMPTY)
    branch = np.full((N, 10), bound(3), np.uint32)
    branch[:, 8:] = bound(0)
    # Independent conserved pools: four induction particles, four plateau
    # particles. Each has a local vacant destination, no cross-branch transfer.
    branch |= np.uint32(0x0F0F0000)
    soma = np.full(N, REST, np.uint32)
    slot = np.arange(25)[:, None]
    cell = np.arange(100)[None, :]
    for r, (name, neighbors, threshold, leak, noise) in enumerate(BLUEPRINT):
        for k in range(SIZES[r]):
            col = int(OFF[r]) + k
            ix = slice(col * 100, col * 100 + 100)
            inh = (np.arange(100) + col) % 5 == 0
            meta[ix] = (
                r
                | (inh.astype(np.uint32) << 4)
                | (threshold << 5)
                | (leak << 9)
                | (noise << 13)
            )
            # Four local arbors tile the column, including recurrent autapses.
            for b in range(4):
                src[:, ix, b] = col * 100 + 25 * b + slot
            # Tangential contacts, ring boundary within each field.
            for b, sign in [(4, -1), (5, 1)]:
                peer = int(OFF[r]) + (k + sign) % SIZES[r]
                src[:, ix, b] = peer * 100 + (cell + slot * 7) % 100
                syn[:3, ix, b] = 0xAA000000 | bound(1)
            # Homotopic neighbors in adjacent sheets; each is a direct graph hop.
            for b in range(6, 10):
                proximal = [x for x in neighbors if REGIONS.index(x) < r] or list(
                    neighbors
                )
                distal = [x for x in neighbors if REGIONS.index(x) > r] or list(
                    neighbors
                )
                select = proximal if b == 6 else distal if b == 7 else neighbors
                target = REGIONS.index(
                    select[k % len(select)]
                    if b < 8
                    else select[(b - 8 + k) % len(select)]
                )
                peer = int(OFF[target]) + k * SIZES[target] // SIZES[r]
                offset = ((b - 6) // len(neighbors)) * 25
                src[:, ix, b] = peer * 100 + (cell + slot + offset) % 100
                # Prefer excitatory projecting cells for ascending afferents.
                # Within the same homotopic patch, inhibitory axons stay local.
                if b == 6 and 0 < r < 7:
                    adjacent = (
                        int(OFF[target]) + (peer - int(OFF[target]) + 1) % SIZES[target]
                    )
                    src[0, ix, b] = (
                        np.where((cell + peer) % 5 == 0, adjacent, peer) * 100 + cell
                    )
                if b < 8:
                    syn[:4, ix, b] = 0xAA000000 | bound(2)
                    syn[0, ix, b] = cluster(8 if b == 6 and 0 < r < 7 else 1)
            # Opposite association territories; never neighboring regions.
            candidates = [
                i for i, x in enumerate(REGIONS) if x not in neighbors + (name,)
            ]
            distant = rng.choice(candidates, 100)
            dest = OFF[distant] * 100 + rng.integers(0, np.array(SIZES)[distant] * 100)
            src[24, ix, 9] = dest.astype(np.uint32) | FAR
    # v16 extends the v15 activity field in place. Six traces of joint
    # and possible co-firing, then a conserved pool per rapid assembly.
    # v17 adds 32 persistent populations and a motor activity trace.
    field = np.zeros(FIELD_SIZE, np.int32)
    field[AFFERENT:PRESSURE] = bound(0)
    field[DAUGHTERS:TUTOR] = bound(0)
    field[RECEPTIVE:EXPECTED] = bound(4)
    field[CROSS:MERIT] = bound(4)
    field[ARBOR:PLATEAUS] = bound(0)
    field[41568:107104] = bound(0)
    return [
        meta,
        src,
        syn,
        branch,
        soma,
        np.zeros(D, np.int32),
        np.zeros((256, 3000), np.uint8),
        # Inert v5-v10 checkpoint payload. Kept byte-for-byte for continuity;
        # no current shader reads or writes these arrays.
        np.zeros(3030, np.uint32),
        np.zeros(32, np.uint32),
        np.full((16, 1024, 27), 65535, np.uint32),
        np.zeros(16, np.uint32),
        np.full((16, 256), 255, np.uint32),
        np.full(3000, 255, np.uint32),
        np.full((8, 256, 6, 27), 255, np.uint32),
        np.zeros(8 * 26 + 2, np.uint32),
        # Signed leaky dendrites, sparse active assemblies, descending currents.
        # Followed by somatic after-currents, slow dendrites, residuals and tonic currents.
        field,
        np.full((128, 2048, 100), 255, np.uint32),
    ]


def widen_compact(dst, src, version):
    # Source and destination are disjoint. Keep the first 416 x/y pairs
    # together in phase, including their non-contiguous motor tile rows.
    expected = V25_END if version == 25 else V24_END
    if src.shape != (expected,) or src.dtype != dst.dtype or len(dst) != FIELD_SIZE:
        raise ValueError("Invalid compact predecessor")
    m = COLONY + 190000
    s = COLONY + 200000
    r = COLONY + 485000
    coords = np.r_[0:416, PAIRS:PAIRS+416]
    dst[:m] = src[:m]
    dst[m+coords] = src[m:m+832]
    dst[m+WIDTH:SYN] = src[m+832:s]
    dst[SYN:SYN+200*WIDTH].reshape(200, WIDTH)[:, coords] = src[s:s+166400].reshape(200,832)
    dst[SYN+200*WIDTH:RELEASE] = src[s+166400:r]
    dst[RELEASE+coords] = src[r:r+832]
    dst[RELEASE+WIDTH:METRIC] = src[r+832:V24_END]
    if version == 24:
        return
    tile = coords[::2] // 2
    i, j = np.tril_indices(416)
    packed = tile[i] * (tile[i]+1) // 2 + tile[j]
    # FP32 offsets from I: new rows are uncoupled with unit diagonal.
    old_tail = V24_END + 2 * V25_TILES
    dst[METRIC:ROUNDING].reshape(2,-1,2)[:,packed,:] = src[V24_END:old_tail].reshape(2,-1,2)
    dst[ROUNDING:RISE_TRACE].reshape(100,PAIRS)[:,tile] = src[old_tail:-1].reshape(100,416)
    dst[RISE_TRACE] = src[-1]
