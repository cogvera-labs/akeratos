"""The answer loss of a checkpoint on one half of the held-out conversations.

    python -m akeratos.post.answers --ckpt CKPT --heldout STORE/heldout --half even --out FILE

CKPT is a checkpoint, a run directory or an export, as the other readers take: a mid-training
fork, a fine-tune's checkpoint or a blend (`akeratos/post/blend.py`). The loss is `bake
finetune`'s own (`sft._heldout_loss`, `run.assistant_loss`): the conversations packed in order by
`data.pack_rows`, the same mask, the mean over the answer targets, `--rows` rows a batch. The
even half is conversations 0, 2, 4, ... of the split, counted from zero in its order; the odd
half is the rest. Each conversation is its own segment of attention and of the table's hashes,
so a token's loss does not depend on what shares its row, and the token-weighted mean of the two
halves, each weighted by its scored-token count, is the loss over the whole split, to the rounding
of the compute dtype (larger at bfloat16). A model without document masks is refused, as `bake
finetune` refuses one.

The default compute dtype is float32, the project's scoring dtype. A fine-tune's own
`assistant_loss.json` is in the fine-tune's compute dtype (its `--compute-dtype`, else the base
run's), so `--compute-dtype bfloat16` reproduces the record of a bfloat16 fine-tune, and float32
reads it a little differently.

The model is read with the fine-tune's mask (`data.stage_config`): ids 1 and 2 are unmasked and
every other reserved id is masked, whatever the checkpoint. Every answer ends at id 2, which the
answer mask scores, so a model read with id 2 masked would drop that target from its mean and
its number would not be the fine-tune's. A base that has never been fine-tuned is read with its
saved weights unchanged: a plain run's rows for ids 1 and 2 are untrained, and its number is a
reference, never a rate's. The table is loaded read-only and never written.

The record is `assistant_loss.json`'s form (`rate_factor`, `step`, `assistant_loss`; the rate is
the one the checkpoint's `post` record holds: a fine-tune's own, and a blend's that of the
fine-tune whose configuration it keeps; null for a checkpoint never fine-tuned) with the checkpoint's absolute path, the half,
its conversation and scored-token counts, the store's fingerprint, the split's documents hash,
the weights, the compute dtype and the row length.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from akeratos.configs import from_keys
from akeratos.env import tf32_off
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.post.data import Doc, documents, pack_rows, stage_config

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from akeratos.ckpt import Checkpoint

EXIT_CONFIG, EXIT_DATA = 78, 22
HALVES = ("even", "odd")


def half_of(docs: Sequence[Doc], half: str) -> list[Doc]:
    """The even- or odd-numbered conversations, counted from zero; refuses an odd or empty split."""
    if half not in HALVES:
        raise ConfigError(f"--half {half!r}: even or odd")
    if not docs or len(docs) % 2:
        raise DataMismatchError(f"{len(docs)} held-out conversations: halves need an even count")
    return list(docs[HALVES.index(half) :: 2])


def score(
    c: Checkpoint, weights: str, docs: Sequence[Doc], seq_len: int, rows: int, dtype: str
) -> dict[str, Any]:
    """`run.assistant_loss` of checkpoint `c` on `docs`, and the number of targets it averages."""
    run = importlib.import_module("akeratos.post.run")
    loop = importlib.import_module("akeratos.train.loop")
    try:
        cfg = stage_config(from_keys(c.state["config"]["model"]), 1)
    except (KeyError, ValueError) as e:
        raise ConfigError(f"{c.path}: the run's model configuration: {e}") from e
    if not cfg.doc_mask:  # packed conversations would attend to each other
        raise ConfigError(f"{c.path}: mask.packing is causal; the reader packs on document masks")
    params = run.base_weights(c, weights)
    table = run.load_table(c, cfg)
    ids, mask = pack_rows(docs, seq_len)
    loss = run.assistant_loss(params, cfg, (ids, mask), rows, table=table, compute_dtype=dtype)
    w: NDArray[np.float32] = loop.prepare_targets(ids[:, 1:], mask, cfg)[1]
    return {"assistant_loss": loss, "tokens": int(np.sum(w))}


def _fingerprint(split: Path) -> tuple[str | None, str | None]:
    """The store's fingerprint (its top manifest) and the split's documents hash, where recorded."""
    top, own = split.parent / "manifest.json", split / "manifest.json"
    store = json.loads(top.read_text()).get("fingerprint") if top.is_file() else None
    return store, json.loads(own.read_text()).get("documents_sha256")


def read(a: argparse.Namespace) -> dict[str, Any]:
    """The record for `--out`."""
    tf32_off()
    export = importlib.import_module("akeratos.export")
    c = export.checkpoint(a.ckpt)
    try:
        vocab = int(c.state["config"]["model"]["vocab_size"])
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"{c.path}: the run's model configuration: {e}") from e
    held = Path(a.heldout).expanduser()
    docs = documents(held, vocab)
    part = half_of(docs, a.half)
    post: dict[str, Any] = c.state["config"].get("post") or {}
    store, split = _fingerprint(held)
    got = score(c, a.weights, part, a.seq_len, a.rows, a.compute_dtype)
    return {
        "rate_factor": post.get("rate_factor"),
        "step": c.step,
        "assistant_loss": got["assistant_loss"],
        "ckpt": str(Path(c.path).resolve()),
        "half": a.half,
        "conversations": len(part),
        "tokens": got["tokens"],
        "store": store,
        "documents_sha256": split,
        "heldout": str(held.resolve()),
        "weights": a.weights,
        "compute_dtype": a.compute_dtype,
        "seq_len": a.seq_len,
    }


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m akeratos.post.answers",
        description="The answer loss of a checkpoint on one half of the held-out conversations.",
    )
    p.add_argument("--ckpt", type=Path, required=True, help="a checkpoint, run directory or export")
    p.add_argument("--weights", choices=("raw", "ema"), default="raw", help="which weights")
    p.add_argument("--heldout", type=Path, required=True, help="the held-out chat directory")
    p.add_argument("--half", choices=HALVES, required=True, help="the conversations scored")
    p.add_argument("--rows", type=int, default=2, help="rows a batch, as `bake finetune`'s")
    p.add_argument("--seq-len", type=int, default=2048, help="tokens a row, as `bake finetune`'s")
    p.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--out", type=Path, required=True, help="the record, a JSON file")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Score, write the record and print it; returns the exit code."""
    a = _parser().parse_args(argv)
    try:
        rec = read(a)
    except ConfigError as e:
        sys.stderr.write(f"configuration error: {e}\n")
        return EXIT_CONFIG
    except DataMismatchError as e:
        sys.stderr.write(f"data error: {e}\n")
        return EXIT_DATA
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(rec, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
