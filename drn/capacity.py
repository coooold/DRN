"""Free-response measurement of a corpus; no output length is provided."""

from .materials import panel
from .transfer import probe, report

if __name__ == "__main__":
    report("capacity", probe(panel("capacity")))
