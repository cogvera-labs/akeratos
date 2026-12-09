"""The harness fetch script's test-only entry point, with a fake Hub and a fake URL reader.

Its first two arguments are SCRIPT and a WORLD JSON file. It loads SCRIPT
(`scripts/data/prepare_harness.py`) in a fresh process, gives it `prep_evals_entry.FakeHub` over
WORLD, answers `fetch_url` from WORLD's `urls` (URL -> the local file served for it), replaces
the module constants WORLD's `constants` names, and calls its `main` with the remaining
arguments. Every Hub call and URL read is appended to WORLD's `log` file, a URL read with the
`HF_XET_CACHE` in force.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # under `python -I` the script's folder is not on it
FakeHub = importlib.import_module("prep_evals_entry").FakeHub


def main() -> int:
    """Load the script, give it the fakes and run its `main`."""
    world = json.loads(Path(sys.argv[2]).read_text())
    spec = importlib.util.spec_from_file_location("prep_harness", sys.argv[1])
    assert spec is not None
    assert spec.loader is not None
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)

    def fetch_url(url: str, limit: int) -> bytes:
        with Path(world["log"]).open("a") as f:
            f.write(json.dumps(["url", url, os.environ.get("HF_XET_CACHE")]) + "\n")
        return Path(world["urls"][url]).read_bytes()[:limit]

    prep.__dict__["make_hub"] = lambda: FakeHub(world, prep)
    prep.__dict__["fetch_url"] = fetch_url
    prep.__dict__.update(world.get("constants", {}))
    return int(prep.main(sys.argv[3:]))


if __name__ == "__main__":
    sys.exit(main())
