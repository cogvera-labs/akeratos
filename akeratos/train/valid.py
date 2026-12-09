"""Cut a validation split from the end of a run's first epoch.

    python -m akeratos.train.valid --from RUN --data STORE/train --out DIR [--docs N]

It opens the run's pinned pre-decay checkpoint, rebuilds the run's packer there as
`bake midtrain` does, and writes the last `--docs` documents of the epoch's remaining order as a
split with its record, `valid.json` (`akeratos/data/valid.py`). The held-out readout scores it
with `--data DIR`; `bake midtrain --hold-out DIR` keeps it out of the fork's pool. `--rows`,
`--seq-len` and `--buffer` must be the run's, as for the fork. The run's newest checkpoint must
not have read into the cut: the plain decay after the pin is a stage too. Exit codes are the
fork's: 78 for a refusal, 22 for data that breaks the store's format. Nothing imports MLX before
`tf32_off()`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from akeratos.configs import LAUNCH
from akeratos.data import valid
from akeratos.data.store import Split
from akeratos.env import tf32_off
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.train import fork
from akeratos.train.entry import EXIT_CONFIG, EXIT_DATA


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m akeratos.train.valid",
        description="Cut a validation split from the end of a run's first epoch.",
        allow_abbrev=False,
    )
    p.add_argument("--from", dest="base", type=Path, required=True, metavar="RUN")
    p.add_argument("--data", type=Path, required=True, help="the run's store train/ split")
    p.add_argument("--out", type=Path, required=True, metavar="DIR", help="the new split")
    p.add_argument("--docs", type=int, default=valid.DOCS, help="documents in the split")
    p.add_argument("--rows", type=int, default=LAUNCH["rows"], help="the run's --rows")
    p.add_argument("--seq-len", type=int, default=LAUNCH["seq_len"], help="the run's --seq-len")
    p.add_argument("--buffer", type=int, default=1000, help="the run's --buffer")
    return p


def _cut(a: argparse.Namespace) -> dict[str, Any]:
    pin_path = fork.pinned_checkpoint(a.base)
    ckpt: Any = importlib.import_module("akeratos.ckpt")  # MLX, after tf32_off()
    pin = ckpt.load(pin_path)
    split = Split(a.data, vocab=int(pin.state["config"]["model"]["vocab_size"]))
    packer = fork.run_packer(split, pin, a, str(a.data))
    ids = valid.cut(packer, a.docs)
    newest = ckpt.load(ckpt.latest(a.base))
    last = fork.run_packer(split, newest, a, str(a.data))
    if last.epoch != 0 or last.cursor > len(last.order) - a.docs:
        msg = f"{newest.path} has read into the last {a.docs:,} documents of the epoch"
        raise ConfigError(msg + "; pass fewer --docs")
    seen = {"step": newest.step, "cursor": last.cursor}
    return valid.write(a.out, split, packer, ids, pin_path, pin.step, seen)


def main(argv: Sequence[str] | None = None) -> int:
    """Cut the split the flags name and print its size; returns the exit code."""
    a = _parser().parse_args(argv)
    try:
        tf32_off()
        record = _cut(a)
    except ConfigError as e:
        sys.stderr.write(f"configuration error: {e}\n")
        return EXIT_CONFIG
    except DataMismatchError as e:
        sys.stderr.write(f"data error: {e}\n")
        return EXIT_DATA
    except OSError as e:
        sys.stderr.write(f"configuration error: {e}\n")
        return EXIT_CONFIG
    except KeyError as e:
        sys.stderr.write(f"configuration error: the run's checkpoint state has no {e}\n")
        return EXIT_CONFIG
    keys = ("split", "unread_tokens_before", "documents_sha256")
    sys.stdout.write(json.dumps({k: record[k] for k in keys}, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
