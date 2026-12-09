"""Cool-down mixtures and the packer's unread order.

NumPy only: the mix file's rules, the pool's shares and passes, the base split's unread text,
the per-component reserved ids and token counts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from akeratos.data.mixture import (
    FORMAT,
    POOL_FACTOR,
    Component,
    MixDocs,
    build_pool,
    read_mix,
    unmasked,
    unread_docs,
)
from akeratos.data.packer import Packer
from akeratos.errors import ConfigError, DataMismatchError
from tests.support.packdocs import TokenDocs

V = 512


def docs(n, seed, low=5, high=50, head=()):
    """`n` documents `[0] + head + ids` as `TokenDocs`."""
    rng = np.random.default_rng(seed)
    parts = [
        np.concatenate([[0], list(head), rng.integers(17, V, int(rng.integers(low, high)))])
        for _ in range(n)
    ]
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in parts])])
    return TokenDocs(np.concatenate(parts).astype(np.int64), offsets)


def write_mix(path, components):
    path.write_text(json.dumps({"format": FORMAT, "components": components}))
    return path


GOOD = [
    {"name": "chat", "path": "c", "share": 0.01, "reserved": [1, 2]},
    {"name": "text", "path": "~/t", "base": True},
    {"name": "reader", "path": "r", "share": 0.02},
]


def test_a_mix_file_reads_base_first_with_its_shares_and_ids(tmp_path):
    comps = read_mix(write_mix(tmp_path / "mix.json", GOOD))
    assert [c.name for c in comps] == ["text", "chat", "reader"]
    assert comps[0].base
    assert comps[0].share is None
    assert not comps[0].path.as_posix().startswith("~")
    assert comps[1].share == 0.01
    assert comps[1].reserved == {1, 2}
    assert unmasked(comps) == {1, 2}
    assert comps[1].record()["reserved"] == [1, 2]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({1: {"name": "text", "path": "t", "share": 0.5}}, "0 base components"),
        ({0: {"name": "text", "path": "t", "base": True}}, "names repeat"),
        ({0: {"name": "Chat", "path": "c", "share": 0.01}}, "is not [a-z0-9_-]"),
        ({0: {"name": "chat", "path": "c", "share": 1.5}}, "is not in (0, 1)"),
        ({0: {"name": "chat", "path": "c", "share": 0.99}}, "leave the base split nothing"),
        ({0: {"name": "chat", "path": "c", "base": True, "share": 0.1}}, "exactly one of"),
        ({0: {"name": "chat", "path": "c", "share": 0.1, "reserved": [17]}}, "not in 1-16"),
        ({1: {"name": "text", "path": "t", "base": True, "reserved": [1]}}, "no reserved ids"),
        ({0: {"name": "chat", "path": "c", "share": 0.1, "weight": 2}}, "keys ['weight']"),
        ({0: {"name": "chat", "path": "c", "share": 0.1, "max_epochs": 0}}, "max_epochs 0"),
    ],
)
def test_a_mix_file_that_breaks_a_rule_is_refused(tmp_path, change, message):
    comps = [change.get(i, c) for i, c in enumerate(GOOD)]
    with pytest.raises(ConfigError, match=re.escape(message)):
        read_mix(write_mix(tmp_path / "mix.json", comps))


def test_a_file_without_the_format_is_refused(tmp_path):
    (tmp_path / "mix.json").write_text(json.dumps({"components": GOOD}))
    with pytest.raises(ConfigError, match="format"):
        read_mix(tmp_path / "mix.json")


def test_a_mix_file_in_the_old_spelling_is_refused_by_the_new_one(tmp_path):
    assert FORMAT == "metalforge.mix/v1"
    old = {"format": "akeratos.mix/1", "components": GOOD}
    (tmp_path / "mix.json").write_text(json.dumps(old))
    want = "format is 'akeratos.mix/1'; a mix file is 'metalforge.mix/v1'"
    with pytest.raises(ConfigError, match=re.escape(want)):
        read_mix(tmp_path / "mix.json")


COMPS = [
    Component("text", Path("t"), None),
    Component("chat", Path("c"), 0.05, frozenset({1, 2})),
    Component("reader", Path("r"), 0.05),
]


def splits():
    return {
        "text": docs(2000, 0),
        "chat": docs(8, 1, head=(1,)),
        "reader": docs(300, 2),
    }


def test_the_pool_holds_each_share_and_the_base_s_unread_order():
    s = splits()
    order = list(range(1999, -1, -1))  # any order: the base takes its prefix
    pool = build_pool(COMPS, s, iter(order), 4000, row=64, data_seed=7, buffer=10)
    tokens = pool.tokens()
    total = sum(tokens.values())
    assert total >= POOL_FACTOR * 4000
    for name, share in (("chat", 0.05), ("reader", 0.05)):
        assert share <= tokens[name] / total < share + 0.02
    base = pool.doc[pool.comp == 0]
    assert list(base) == order[: len(base)]
    # The chat set is smaller than its share, so it repeats in whole passes; reader does not.
    assert pool.describe()["chat"]["epochs"] > 1 > pool.describe()["reader"]["epochs"]
    again = build_pool(COMPS, s, iter(order), 4000, row=64, data_seed=7, buffer=10)
    assert np.array_equal(again.doc, pool.doc)
    assert np.array_equal(again.comp, pool.comp)
    other = build_pool(COMPS, s, iter(order), 4000, row=64, data_seed=8, buffer=10)
    assert not np.array_equal(other.doc[other.comp == 2], pool.doc[pool.comp == 2])


def test_a_document_counts_for_at_most_a_row_so_long_ones_do_not_starve_the_pool():
    # A forked run's buffer holds back its longest documents, so its first unread ones are long.
    rng = np.random.default_rng(3)
    sizes = [int(rng.integers(4000, 5000)) for _ in range(40)]
    sizes += [int(rng.integers(5, 50)) for _ in range(3000)]
    parts = [np.concatenate([[0], rng.integers(17, V, n)]) for n in sizes]
    offsets = np.concatenate([[0], np.cumsum([len(part) for part in parts])])
    both = TokenDocs(np.concatenate(parts).astype(np.int64), offsets)
    text = [Component("text", Path("t"), None)]
    order = iter(range(len(sizes)))
    pool = build_pool(text, {"text": both}, order, 4000, row=64, data_seed=0, buffer=10)
    readable = int(np.minimum(pool.lengths, 64).sum())
    assert readable >= POOL_FACTOR * 4000
    assert len(pool.doc) > 40  # counted whole, the 40 long documents alone would fill the pool
    assert int(pool.lengths[:40].sum()) > POOL_FACTOR * 4000


def test_a_set_too_small_for_its_share_or_unread_text_too_short_is_refused():
    s = splits()
    tight = [COMPS[0], Component("chat", COMPS[1].path, 0.05, frozenset({1, 2}), max_epochs=1)]
    with pytest.raises(ConfigError, match="max_epochs is 1"):
        build_pool(tight, s, iter(range(2000)), 4000, row=64, data_seed=0, buffer=10)
    with pytest.raises(ConfigError, match="unread tokens for a share"):
        build_pool(COMPS, s, iter(range(20)), 4000, row=64, data_seed=0, buffer=10)


def test_mix_docs_count_tokens_per_component_and_check_reserved_ids():
    s = splits()
    pool = build_pool(COMPS, s, iter(range(2000)), 2000, row=64, data_seed=0, buffer=4)
    mix = MixDocs(pool, COMPS, s)
    chat = int(np.flatnonzero(pool.comp == 1)[0])
    part = mix.read(chat, 3)
    assert list(part[:2]) == [0, 1]
    assert mix.counts() == {"text": 0, "chat": 3, "reader": 0}
    packer = Packer(mix, 2, 16, vocab=V, buffer=4, allow_reserved=frozenset({1, 2}))
    next(packer)
    assert sum(mix.counts().values()) == 3 + 2 * 17
    # A reserved id in a component that does not name it is refused, before any cast.
    bad = {**s, "reader": docs(300, 2, head=(3,))}
    mixed = MixDocs(pool, COMPS, bad, used={"chat": 5})
    assert mixed.counts()["chat"] == 5
    reader = int(np.flatnonzero(pool.comp == 2)[0])
    with pytest.raises(DataMismatchError, match="'reader'"):
        mixed.read(reader, 4)
    with pytest.raises(ValueError, match="other components"):
        MixDocs(pool, COMPS[:2], s)


class Recording:
    """`Documents` that records which documents were read."""

    def __init__(self, inner):
        self.inner, self.seen = inner, []

    @property
    def lengths(self):
        return self.inner.lengths

    def read(self, index, count):
        self.seen.append(index)
        return self.inner.read(index, count)


def test_unread_is_every_document_not_yet_read_buffer_first_and_leaves_the_packer_alone():
    rec = Recording(docs(300, 3))
    packer = Packer(rec, 2, 32, vocab=V, buffer=6, epochs=2)
    for _ in range(5):
        next(packer)
    before = packer.state()
    unread = list(unread_docs(packer))
    assert packer.state() == before
    assert unread[: len(before["buffer"])] == before["buffer"]
    first_epoch = unread[: 300 - len(set(rec.seen))]
    assert set(first_epoch).isdisjoint(rec.seen)
    assert set(first_epoch) | set(rec.seen) == set(range(300))
    assert len(unread) == 300 - len(set(rec.seen)) + 300  # and the whole second epoch
    # The packer pulls exactly that order: the next documents it reads come from it, in order.
    fresh = Packer(rec, 2, 32, vocab=V, buffer=6, epochs=2, state=before)
    rec.seen.clear()
    next(fresh)
    assert set(rec.seen) <= set(unread[: 6 + len(rec.seen)])
