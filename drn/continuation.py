"""Read-only delayed evaluation on a second independent corpus."""

import json
from .monitor import current
from .recall import current_score

if __name__ == "__main__":
    print(json.dumps(current_score(current()[0], suite="continuation")))
