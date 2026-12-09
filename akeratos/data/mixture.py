"""Weighted document mixtures for the cool-down fork, `bake midtrain`.

The cool-down fork (`akeratos/train/fork.py`) branches a run at its pinned pre-decay
checkpoint and decays on a mix: the run's own text plus small shares of other sets, each about
1% of the decay's tokens (the post-training formats, and grounding, tool-lookup and reader
traces). This module builds that mix as one `Documents` for the `Packer`, so the packer, its
best-fit rows and its resumable state are the pretraining ones.

A mix file is JSON:

    {"format": "metalforge.mix/v1",
     "components": [
       {"name": "text", "path": "~/mf-data/<fingerprint16>/train", "base": true},
       {"name": "chat", "path": "~/mf-data/chat/train", "share": 0.01, "reserved": [1, 2]},
       {"name": "reader", "path": "~/mf-data/reader/train", "share": 0.01, "reserved": [1, 2]}]}

- Each `path` is a store split directory (`data/store.py`). Names are unique, in [a-z0-9_-].
- Exactly one component is `base`: the forked run's own split. Its share is what the others leave,
  and its documents are the run's unread ones in the run's own order (`unread_docs`), so the
  branch never re-reads text the run trained on before the pin.
- Every other component gives a `share` of the pool's tokens. Its documents come in a fresh
  permutation per pass, keyed by `derive(data_seed, "mix.<name>", pass)`, and repeat in whole
  passes when the set is smaller than its share; more than `max_epochs` passes (4 by default)
  is refused, so a set too small for its share is found at start-up, not in the run.
- `reserved` names the reserved ids (1-16) a component's documents may hold, such
  as the chat markers 1 and 2. Every other component, the base included, may hold none, and
  `MixDocs.read` checks it per document. The branch unmasks the union in its loss.

`build_pool` lays out the pool: `POOL_FACTOR` (2) times the tokens the branch trains on, which
covers best-fit's cropped tails, plus room for the final buffer, split by share. A document
counts for what a row can read of it, T + 1 tokens at most. The forked run's buffer holds back
its longest documents, so they are the first unread ones, and counted whole they filled a short
branch's pool without feeding it (measured on Billet's twin: a 500-step branch's pool fed 333
steps). The entry point's pre-flight then counts the steps the pool itself feeds
(`akeratos.train.source.preflight`) and refuses a pool that cannot feed the branch.
The packer shuffles the pool, so the shares hold across the decay rather than in blocks. Shares
are of the pool's readable tokens; the tokens each component actually gave are counted in
`MixDocs.used`, which the source's state carries, so `run.json` and the checkpoints report the
shares trained.

This module imports NumPy and the standard library only, as `akeratos.data` must.

Why a mix: post-training starts from a model that has already read its formats. In one
controlled study at 100M parameters, reinforcement learning carried over to a context only when
pretraining had shown it in at least 1% of tokens (arXiv 2512.07783).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from akeratos.data.packer import RESERVED, Documents, Packer
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.rng import derive

__all__ = [
    "FORMAT",
    "MAX_EPOCHS",
    "POOL_FACTOR",
    "Component",
    "MixDocs",
    "Pool",
    "build_pool",
    "read_mix",
    "unmasked",
    "unread_docs",
]

FORMAT = "metalforge.mix/v1"
POOL_FACTOR = 2.0  # pooled tokens per trained token
MAX_EPOCHS = 4  # passes over a small component before its share is refused
NAME = re.compile(r"[a-z0-9_-]{1,32}")
KEYS = {"name", "path", "base", "share", "reserved", "max_epochs"}


@dataclass(frozen=True)
class Component:
    """One set in the mix; `share` is None for the base component."""

    name: str
    path: Path
    share: float | None
    reserved: frozenset[int] = frozenset()
    max_epochs: int = MAX_EPOCHS

    @property
    def base(self) -> bool:
        """True for the forked run's own split."""
        return self.share is None

    def record(self) -> dict[str, Any]:
        """The component as JSON, for `fork.json` and `run.json`."""
        return {
            "name": self.name,
            "path": str(self.path),
            "share": self.share,
            "reserved": sorted(self.reserved),
            "max_epochs": self.max_epochs,
        }


def _component(raw: Mapping[str, Any]) -> Component:
    if unknown := sorted(set(raw) - KEYS):
        raise ConfigError(f"mix component keys {unknown}; one of {sorted(KEYS)}")
    name = raw.get("name")
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ConfigError(f"mix component name {name!r} is not [a-z0-9_-]{{1,32}}")
    base, share = raw.get("base", False) is True, raw.get("share")
    if base == (share is not None):
        raise ConfigError(f"mix component {name!r}: give exactly one of base or share")
    if share is not None and not (isinstance(share, (int, float)) and 0 < share < 1):
        raise ConfigError(f"mix component {name!r}: share {share!r} is not in (0, 1)")
    low, high = RESERVED
    reserved = raw.get("reserved", [])
    if base and reserved:
        raise ConfigError(f"mix component {name!r}: the base split holds no reserved ids")
    if not all(isinstance(i, int) and low <= i <= high for i in reserved):
        raise ConfigError(f"mix component {name!r}: reserved ids {reserved!r} not in {low}-{high}")
    epochs = raw.get("max_epochs", MAX_EPOCHS)
    if not isinstance(epochs, int) or epochs < 1:
        raise ConfigError(f"mix component {name!r}: max_epochs {epochs!r}")
    path = Path(str(raw.get("path", ""))).expanduser()
    value = None if share is None else float(share)
    return Component(name, path, value, frozenset(reserved), epochs)


def read_mix(path: str | Path) -> list[Component]:
    """The components of mix file `path`, base first, checked.

    Raises:
        ConfigError: the file is not a mix, or its components break the rules above.
    """
    try:
        loaded: object = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ConfigError(f"mix file {path}: {e}") from e
    doc = cast(dict[str, Any], loaded) if isinstance(loaded, dict) else {}
    if (held := doc.get("format")) != FORMAT:
        raise ConfigError(f"mix file {path}: format is {held!r}; a mix file is {FORMAT!r}")
    raw = doc.get("components", [])
    comps = [_component(c) for c in cast(list[Mapping[str, Any]], raw)]
    names = [c.name for c in comps]
    if len(set(names)) != len(names):
        raise ConfigError(f"mix file {path}: component names repeat in {names}")
    bases = [c for c in comps if c.base]
    if len(bases) != 1:
        raise ConfigError(f"mix file {path}: {len(bases)} base components; give exactly one")
    if sum(c.share or 0.0 for c in comps) >= 1:
        raise ConfigError(f"mix file {path}: the shares leave the base split nothing")
    return bases + [c for c in comps if not c.base]


def unmasked(components: Iterable[Component]) -> frozenset[int]:
    """The reserved ids any component may hold: the ids the branch's loss unmasks."""
    return frozenset[int]().union(*(c.reserved for c in components))


@dataclass(frozen=True)
class Pool:
    """The pooled documents: component and document index of each, and its length."""

    names: tuple[str, ...]
    comp: NDArray[np.int32]
    doc: NDArray[np.int64]
    lengths: NDArray[np.int64]
    epochs: tuple[
        float, ...
    ]  # passes over each component's tokens (the base's share of its unread)

    def tokens(self) -> dict[str, int]:
        """Pooled tokens per component."""
        sums = np.bincount(self.comp, weights=self.lengths, minlength=len(self.names))
        return {n: int(t) for n, t in zip(self.names, sums, strict=True)}

    def describe(self) -> dict[str, Any]:
        """The pool's per-component tokens and passes, for `run.json`."""
        tokens = self.tokens()
        return {
            n: {"tokens": tokens[n], "epochs": round(e, 4)}
            for n, e in zip(self.names, self.epochs, strict=True)
        }


def _take(lengths: NDArray[np.int64], order: Iterable[int], target: int) -> list[int]:
    """Documents from `order` until their tokens reach `target`; `lengths` are readable tokens."""
    taken: list[int] = []
    total = 0
    for d in order:
        if total >= target:
            break
        taken.append(d)
        total += int(lengths[d])
    return taken


def _passes(c: Component, lengths: NDArray[np.int64], seed: int, target: int) -> list[int]:
    """Whole permutations of a small component until its target, refusing past `max_epochs`."""
    have = int(lengths.sum())
    if target > c.max_epochs * have:
        msg = (
            f"mix component {c.name!r}: its share needs {target:,} tokens, "
            f"{target / have:.2f} passes over its {have:,}; max_epochs is {c.max_epochs}"
        )
        raise ConfigError(msg)
    taken: list[int] = []
    got = p = 0
    while got < target:
        philox = np.random.Philox(key=derive(seed, f"mix.{c.name}", p))
        order = np.random.Generator(philox).permutation(len(lengths))
        more = _take(lengths, (int(d) for d in order), target - got)
        taken += more
        got += int(lengths[more].sum())
        p += 1
    return taken


def _pick(
    c: Component,
    lengths: NDArray[np.int64],
    base_order: Iterable[int],
    seed: int,
    target: int,
) -> NDArray[np.int64]:
    """The documents component `c` puts in the pool for `target` tokens."""
    if not c.base:
        return np.asarray(_passes(c, lengths, seed, target), dtype=np.int64)
    taken = np.asarray(_take(lengths, base_order, target), dtype=np.int64)
    got = int(lengths[taken].sum())
    if got < target:
        msg = f"mix base {c.name!r}: {got:,} unread tokens for a share of {target:,}"
        raise ConfigError(msg)
    return taken


def unread_docs(packer: Packer) -> Iterator[int]:
    """The documents `packer` has not yet read, in the order it would pull them.

    The buffered documents come first, in arrival order, then the rest of this epoch's
    permutation and then each later epoch's, up to `epochs`. It leaves the packer unchanged.
    """
    yield from packer.fit.docs()
    yield from (int(d) for d in packer.order[packer.cursor :])
    for epoch in range(packer.epoch + 1, packer.epochs):
        yield from (int(d) for d in packer.permutation(epoch))


def build_pool(
    components: Sequence[Component],
    docs: Mapping[str, Documents],
    base_order: Iterable[int],
    tokens: int,
    *,
    row: int,
    data_seed: int,
    buffer: int = 1000,
) -> Pool:
    """The pool for a branch that trains on `tokens` tokens; `docs` maps names to splits.

    `base_order` is the base split's unread documents in the forked run's order, and `row` the
    tokens a row holds, T + 1: a document counts toward its component's share for `row` tokens
    at most. The pool holds `POOL_FACTOR` times `tokens`, plus `buffer` documents of twice the
    base's mean readable length for the final buffer, which the packer never empties.

    Raises:
        ConfigError: the base split's unread text, or a small component, cannot fill its share.
    """
    base = np.asarray(docs[components[0].name].lengths, dtype=np.int64)
    pool = math.ceil(POOL_FACTOR * tokens + buffer * 2 * float(np.minimum(base, row).mean()))
    rest = 1 - sum(c.share or 0.0 for c in components)
    comps: list[NDArray[np.int32]] = []
    picked: list[NDArray[np.int64]] = []
    lens: list[NDArray[np.int64]] = []
    epochs: list[float] = []
    for i, c in enumerate(components):
        lengths = np.asarray(docs[c.name].lengths, dtype=np.int64)
        target = math.ceil((rest if c.share is None else c.share) * pool)
        idx = _pick(c, np.minimum(lengths, row), base_order, data_seed, target)
        comps.append(np.full(len(idx), i, np.int32))
        picked.append(idx)
        lens.append(lengths[idx])
        epochs.append(float(lens[-1].sum()) / float(lengths.sum()))
    return Pool(
        tuple(c.name for c in components),
        np.concatenate(comps),
        np.concatenate(picked),
        np.concatenate(lens),
        tuple(epochs),
    )


class MixDocs:
    """The pool as the packer's `Documents`, counting the tokens each component gives.

    Raises (from `read`):
        DataMismatchError: a document holds a reserved id its component does not name.
    """

    def __init__(
        self,
        pool: Pool,
        components: Sequence[Component],
        docs: Mapping[str, Documents],
        used: Mapping[str, int] | None = None,
    ) -> None:
        if tuple(c.name for c in components) != pool.names:
            raise ValueError("the pool was built from other components")
        self.pool = pool
        self.docs = [docs[c.name] for c in components]
        low, high = RESERVED
        self.refused = [
            np.array(sorted(set(range(low, high + 1)) - c.reserved), np.int64) for c in components
        ]
        self._refused_luts: list[NDArray[np.bool_]] = []
        for r in self.refused:
            lut = np.zeros(65_536, dtype=np.bool_)
            if len(r):
                lut[r] = True
            self._refused_luts.append(lut)
        self.used = np.zeros(len(components), np.int64)
        for i, n in enumerate(pool.names):
            self.used[i] = int((used or {}).get(n, 0))

    @property
    def lengths(self) -> NDArray[np.int64]:
        """Each pooled document's length in tokens, its separator included."""
        return self.pool.lengths

    def read(self, index: int, count: int) -> NDArray[np.int64]:
        """The first `count` tokens of pooled document `index`, counted to its component."""
        c = int(self.pool.comp[index])
        part = np.asarray(self.docs[c].read(int(self.pool.doc[index]), count), dtype=np.int64)
        lut = self._refused_luts[c]
        has_bad = (
            bool(lut[part].any())
            if part.min(initial=0) >= 0 and part.max(initial=0) < len(lut)
            else bool(np.isin(part, self.refused[c]).any())
        )
        if has_bad:
            name = self.pool.names[c]
            msg = f"mix component {name!r}, document {int(self.pool.doc[index])}: a reserved id it does not name"
            raise DataMismatchError(msg)
        self.used[c] += len(part)
        return part

    def counts(self) -> dict[str, int]:
        """Tokens each component has given so far."""
        return {n: int(u) for n, u in zip(self.pool.names, self.used, strict=True)}
