"""A validation split from the end of a run's first epoch, and the fork's hold-out.

A run read its split's documents in one permutation per epoch (`Packer`). At its pinned
pre-decay checkpoint, the documents at the end of the current epoch's remaining order are text
the run never read, and a cool-down fork pools from the start of what is unread. `cut` takes the
last N of `packer.order[packer.cursor:]`: never a document read or buffered, since both came
from before the cursor. `bake midtrain --hold-out DIR` drops them from the order its pool is
taken from, whatever its length (`_Fork.pool` in `akeratos/train/fork.py`); `HoldOut.check`
first proves the record is the pinned run's.

`write` writes into DIR, a split the held-out readout scores as it scores a store's:
- `000000.bin`, `000000.idx`: the documents, in the store's format (`data/store.py`);
- `000000.bytes`: each document's token bytes summed (the training split keeps no UTF-8 counts;
  the readout checks this same sum on the held-out split);
- `token_bytes.u16`: the store's, with its SHA-256 under `outputs` in `manifest.json`;
- `valid.json`: the record (`FORMAT`).

This module imports NumPy and the standard library only, as `akeratos.data` must.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from akeratos.data.packer import SEP_ID, Packer
from akeratos.data.store import BYTE_LENGTHS, U16, U64, Split, token_bytes
from akeratos.errors import ConfigError

__all__ = ["DOCS", "FORMAT", "RECORD", "HoldOut", "cut", "store_identity", "write"]

FORMAT = "metalforge.valid/v1"
RECORD = "valid.json"
DOCS = 7314  # the store's held-out split's documents


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def store_identity(split: Path) -> dict[str, str]:
    """The store's fingerprint and the split's manifest SHA-256, for a record."""
    try:
        fp = json.loads((split.parent / "fingerprint.json").read_text())["fingerprint"]
        manifest = (split / "manifest.json").read_bytes()
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"{split} is not a store's split: {e}") from e
    return {"fingerprint": str(fp), "split_manifest_sha256": _sha256(manifest)}


def _ids_sha256(ids: NDArray[np.int64]) -> str:
    return _sha256(ids.astype(U64).tobytes())


def cut(packer: Packer, n: int) -> NDArray[np.int64]:
    """The last `n` documents of the packer's current epoch's remaining order."""
    if packer.epoch != 0:
        raise ConfigError(f"the run is in data epoch {packer.epoch}; it has read every document")
    rest = np.asarray(packer.order[packer.cursor :], dtype=np.int64)
    if not 0 < n < len(rest):
        msg = f"--docs {n} leaves no unread document before the cut; the epoch has {len(rest):,}"
        raise ConfigError(msg + " unread")
    return rest[-n:]


def _empty(out: Path) -> None:
    if out.exists() and (not out.is_dir() or sorted(out.iterdir())):
        raise ConfigError(f"{out} exists and is not an empty folder; pass another --out")


def _split_files(tmp: Path, split: Split, ids: NDArray[np.int64], store: Path) -> dict[str, int]:
    """Write the split's shard, offsets, sidecar, token bytes and manifest into `tmp`."""
    tb = token_bytes(store, split.vocab)
    docs = [split.read(int(d), int(split.lengths[d])) for d in ids]
    body = np.concatenate(docs)
    if (body >= split.vocab).any() or [int(d[0]) for d in docs] != [SEP_ID] * len(docs):
        raise ConfigError(f"{split.path}: a document breaks the store's format")
    body.astype(U16).tofile(tmp / "000000.bin")
    np.cumsum([0, *map(len, docs)]).astype(U64).tofile(tmp / "000000.idx")
    nbytes = np.array([int(tb[d[1:]].sum()) for d in docs], dtype=U64)
    nbytes.tofile(tmp / "000000.bytes")
    shutil.copyfile(store / BYTE_LENGTHS, tmp / BYTE_LENGTHS)
    sha = {f: _sha256((tmp / f).read_bytes()) for f in ("000000.bin", "000000.idx", BYTE_LENGTHS)}
    manifest = {
        "dtype": "uint16",
        "eos": SEP_ID,
        "sep_position": "start",
        "split": "valid",
        "vocab": split.vocab,
        "shards": ["000000.bin"],
        "idx": ["000000.idx"],
        "bytes": ["000000.bytes"],
        "documents": [len(docs)],
        "tokens": [len(body)],
        "sha256_bin": [sha["000000.bin"]],
        "sha256_idx": [sha["000000.idx"]],
        "outputs": {"token_bytes_sha256": sha[BYTE_LENGTHS]},
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return {"documents": len(docs), "tokens": len(body), "bytes": int(nbytes.sum())}


def write(
    out: Path,
    split: Split,
    packer: Packer,
    ids: NDArray[np.int64],
    pin: Path,
    pin_step: int,
    newest: dict[str, int],
) -> dict[str, Any]:
    """Write `ids` of `split` (the pinned `packer`'s) as a split at `out`; returns the record.

    `newest` is the run's newest checkpoint's step and cursor, the margin a reader checks.
    """
    _empty(out)
    rest = np.asarray(packer.order[packer.cursor : len(packer.order) - len(ids)], dtype=np.int64)
    before = int(split.lengths[packer.fit.docs()].sum()) + int(split.lengths[rest].sum())
    record: dict[str, Any] = {
        "format": FORMAT,
        "store": store_identity(split.path),
        "pin": str(pin.resolve()),
        "pin_step": pin_step,
        "order": {
            "data_seed": f"0x{packer.data_seed:016x}",
            "rows": packer.rows,
            "seq_len": packer.seq_len,
            "buffer": packer.fit.size,
            "packer_fingerprint": packer.fingerprint,
            "epoch": packer.epoch,
            "cursor": packer.cursor,
        },
        "newest": newest,
        "unread_tokens_before": before,
        "documents_sha256": _ids_sha256(ids),
        "documents": [int(d) for d in ids],
    }
    tmp = out.parent / f".{out.name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    record["split"] = _split_files(tmp, split, ids, split.path.parent)
    (tmp / RECORD).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tmp.replace(out)  # an empty folder at `out` is replaced
    return record


@dataclass(frozen=True)
class HoldOut:
    """A validation split's record, read for a fork that must leave its documents out."""

    path: Path
    record: dict[str, Any]
    ids: NDArray[np.int64]
    sha256: str

    @classmethod
    def read(cls, path: Path) -> HoldOut:
        """The record `valid.json` in `path`, its format and document list checked."""
        try:
            raw = (path / RECORD).read_bytes()
            record = json.loads(raw)
            ids = np.asarray(record["documents"], dtype=np.int64)
            fmt, want = record.get("format"), record["documents_sha256"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise ConfigError(f"--hold-out {path}: no readable {RECORD}: {e}") from e
        if fmt != FORMAT or _ids_sha256(ids) != want:
            raise ConfigError(
                f"--hold-out {path}: not a {FORMAT} record, or its ids are not its own"
            )
        return cls(path, record, ids, _sha256(raw))

    def check(self, split: Path, packer: Packer) -> None:
        """Refuse unless the record names `split`'s store and the pinned `packer`'s order."""
        where = f"--hold-out {self.path}"
        if self.record.get("store") != store_identity(split):
            raise ConfigError(f"{where} was cut from another store or split than {split}")
        if self.record.get("order", {}).get("packer_fingerprint") != packer.fingerprint:
            raise ConfigError(f"{where} was cut from another order than the pinned run's")
        unread = packer.order[packer.cursor :] if packer.epoch == 0 else np.zeros(0, np.int64)
        if not np.isin(self.ids, unread).all():
            raise ConfigError(f"{where} holds documents the pinned run has read or buffered")

    def describe(self) -> dict[str, Any]:
        """The hold-out as the fork's record names it."""
        return {
            "sha256": self.sha256,
            "documents": len(self.ids),
            "documents_sha256": self.record["documents_sha256"],
        }
