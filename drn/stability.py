"""Read-only retention benchmark using the same inference path as any other text."""

from .transfer import legacy as retention_panel, probe

if __name__ == "__main__":
    result = probe(retention_panel())
    scores = result["scores"].values()
    print(
        result["stage"], sum(s["hits"] for s in scores), sum(s["exact"] for s in scores)
    )
