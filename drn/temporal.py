"""Fixed-time copy vs prediction diagnostics, independent of readout latency."""
from collections import Counter

from .english import REST, read, speech


def sequence_probe(net, data, *, imitate=False):
    """12 visible characters, six quiet ticks, one withheld target per block."""
    if not data or len(data) % 13:
        raise ValueError("Expected complete 13-character blocks")
    events, samples = [], []
    for i in range(0, len(data), 13):
        prefix = data[i:i+12].decode('ascii')
        events.extend(speech(prefix, imitate))
        samples.append((len(events), ord(prefix[-1])-32, data[i+12]-32, data[i+12] not in data[i:i+12]))
        events.extend([REST]*6)
    votes = net.pulses(events)
    rows = []
    for idx, last, target, novel in samples:
        rows.append(dict(last=last, target=target, novel=novel,
                         output=[read(v) for v in votes[idx:idx+6]]))
    return rows


def score(rows):
    # No best-of-window. Exclude dominant symbols only at scoring time.
    nontrivial = [r for r in rows if r['novel'] and r['target'] not in (0,29)]
    copies = [r for r in rows if r['last'] not in (0,29)]
    out = Counter(r['output'][4] for r in copies)
    return dict(blocks=len(rows), copy_n=len(copies),
                copy_5=sum(r['output'][4]==r['last'] for r in copies),
                copy_mode=out.most_common(1), prediction_n=len(nontrivial),
                prediction_by_tick=[sum(r['output'][i]==r['target'] for r in nontrivial)
                                    for i in range(6)],
                valid_by_tick=[sum(r['output'][i] is not None and r['output'][i]<95
                                   for r in rows) for i in range(6)])
