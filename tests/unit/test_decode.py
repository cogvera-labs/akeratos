"""The cached decoder (`akeratos/post/decode.py`) against `infer.greedy` and the uncached forward.

On small random models: the tokens are greedy's, token for token, and the logits after every id
agree with the uncached forward to 1e-4 in float32, on each attention path and norm placement,
with the table on and off, value embeddings, sliding and global layers and a window of 8 over
a sequence that crosses it several times.
"""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from akeratos.configs import ModelConfig
from akeratos.infer import Sample, greedy
from akeratos.model import (
    FUSE_PROJ_TOKENS,
    Params,
    head_logits,
    hidden,
    init_params,
    masked_id_mask,
    qkv,
    table_term,
)
from akeratos.post.decode import Cache, Model, Stream, generator, pick
from akeratos.table.config import TableConfig
from akeratos.table.table import Table
from tests.unit.test_table import fill

mx.set_default_device(mx.cpu)

V, W = 300, 8
CFG = ModelConfig(
    d_model=64,
    n_layers=5,
    n_heads=4,
    head_dim=16,
    n_kv_heads=2,
    ffn=128,
    vocab_size=V,
    window=W,
    global_every=3,  # global layers 2 and 4; value embeddings on layers 1 and 3
    param_kind="sp",
    masked_ids=(1, 3, 4),
    table=False,
)
PROMPT = [0, 20, 21, 22, 23, 24]
NEW = 26  # 32 positions: four windows


def weights(cfg: ModelConfig) -> Params:
    """Random weights whose greedy tokens vary: the matrices x3 and the output norms' gains x4."""
    p = init_params(cfg, 2)
    return {k: v * 3 if v.ndim == 2 else v * 4 if "_out." in k else v for k, v in p.items()}


def sample(stream: Stream) -> Sample:
    """Every token `stream` makes, and whether it stopped: `greedy`'s result at temperature 0."""
    ids = tuple(stream)
    return Sample(ids, stream.stopped)


def table_for(cfg: ModelConfig) -> Table:
    t = Table(
        TableConfig(
            params=512 * 64, width=cfg.d_model, fmt="F32", heads=2, max_shard_elements=8192
        ),
        mx.get_active_memory,
    )
    fill(t, np.random.default_rng(0).normal(0, 0.1, (t.rows, 32)).astype(np.float32))
    return t


def oracle(p: Params, cfg: ModelConfig, ids: list[int], table: Table | None) -> np.ndarray:
    """The uncached forward's logits after `ids`: the whole sequence, padded to the window."""
    n = len(ids)
    m = -(-n // W) * W
    x = np.zeros((1, m), np.int32)
    x[0, :n] = ids
    seg = np.zeros((1, m), np.int32)
    seg[0, n:] = 1
    t = None
    if table is not None:
        reads, table.reads = table.reads, None
        ws = table.gather(table.keys(x.astype(np.int64)))
        table.reads = reads
        t = table_term(ws.W, ws.idx, cfg.d_model, mx.float32)
    h = hidden(p, cfg, mx.array(x), mx.array(seg), mx.float32, t)
    return np.array(head_logits(p, cfg, h[:, n - 1 : n, :], masked_id_mask(cfg)))[0, -1]


def close(a: mx.array | np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a)
    return bool(np.array_equal(np.isinf(a), np.isinf(b))) and bool(
        np.allclose(np.where(np.isinf(b), 0, a), np.where(np.isinf(b), 0, b), atol=1e-4, rtol=0)
    )


@pytest.mark.parametrize("table", [False, True], ids=["table-off", "table-on"])
@pytest.mark.parametrize("norm", ["peri", "pre", "post"])
@pytest.mark.parametrize("path", ["banded", "masked", "fused"])
def test_the_cache_gives_greedys_tokens_and_logits(path: str, norm: str, table: bool) -> None:
    cfg = replace(CFG, attn_path=path, norm_placement=norm, table=table)
    p = weights(cfg)
    tab = table_for(cfg) if table else None
    want = greedy(p, cfg, PROMPT, NEW, table=tab, stop=V - 1)
    assert len(set(want.ids)) > 2  # the tokens vary, so the match means something
    m = Model(p, cfg, table=tab)
    got = sample(Stream(m, m.start(PROMPT), NEW, stop=V - 1))
    assert got == want
    ids = PROMPT + list(want.ids)
    c = m.start(ids[:1])
    for k in range(1, len(ids)):
        if k > 1:
            c = m.advance(c, ids[k - 1 : k])
        assert close(c.logits, oracle(p, cfg, ids[:k], tab)), k


def test_a_prompt_in_one_chunk_equals_it_token_by_token() -> None:
    cfg = replace(CFG, table=True)
    p, tab = weights(cfg), table_for(cfg)
    m = Model(p, cfg, table=tab)
    ids = PROMPT + list(range(30, 50))
    whole = m.start(ids)
    one = m.start(ids[:1])
    for i in ids[1:]:
        one = m.advance(one, [i])
    parts = m.advance(m.advance(m.start(ids[:3]), ids[3:13]), ids[13:])
    for c in (one, parts):
        assert c.ids == whole.ids
        assert close(c.logits, np.asarray(whole.logits))
        for a, b in zip(c.keys + c.values, whole.keys + whole.values, strict=True):
            assert a.shape == b.shape
            assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-5)
    assert [k.shape[2] for k in whole.keys] == [W, W, len(ids), W, len(ids)]


def test_a_prompt_of_the_fused_projections_size_equals_it_token_by_token() -> None:
    """A read of `FUSE_PROJ_TOKENS` positions or more takes one Q/K/V product; one id takes three."""
    cfg = replace(CFG, table=True)
    p, tab = weights(cfg), table_for(cfg)
    m = Model(p, cfg, table=tab)
    ids = [0, *np.random.default_rng(4).integers(17, V, FUSE_PROJ_TOKENS + W - 1).tolist()]
    assert len(ids) >= FUSE_PROJ_TOKENS
    whole = m.start(ids)
    one = m.start(ids[:1])
    for i in ids[1:]:
        one = m.advance(one, [i])
    assert one.ids == whole.ids
    assert close(whole.logits, oracle(p, cfg, ids, tab))
    assert close(one.logits, np.asarray(whole.logits))
    for a, b in zip(one.keys + one.values, whole.keys + whole.values, strict=True):
        assert a.shape == b.shape
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-5)
    assert sample(Stream(m, whole, W, stop=V - 1)) == greedy(p, cfg, ids, W, table=tab, stop=V - 1)


def test_qkv_leaves_the_values_in_the_fused_kernels_layout_on_request() -> None:
    """`attention` asks for v as [B, T, kv, hd] on the fused path; the decoder takes the default."""
    p = weights(CFG)
    a_in = mx.random.normal((2, 2 * W, CFG.d_model), key=mx.random.key(0))
    q, k, v = qkv(p, "layers.1.attn.", CFG, 1, a_in, None)
    qn, kn, vn = qkv(p, "layers.1.attn.", CFG, 1, a_in, None, native_v=True)
    assert vn.shape == (2, 2 * W, CFG.n_kv_heads, CFG.head_dim)
    assert np.array_equal(np.asarray(mx.transpose(vn, (0, 2, 1, 3))), np.asarray(v))
    assert np.array_equal(np.asarray(qn), np.asarray(q))
    assert np.array_equal(np.asarray(kn), np.asarray(k))


def test_a_kept_cache_continues_twice() -> None:
    p = weights(CFG)
    m = Model(p, CFG)
    kept = m.start(PROMPT)
    before = np.array(kept.logits)
    a, b = m.advance(kept, [40, 41]), m.advance(kept, [50])
    assert np.array_equal(np.asarray(kept.logits), before)
    assert kept.ids == tuple(PROMPT)
    assert close(a.logits, np.asarray(m.start([*PROMPT, 40, 41]).logits))
    assert close(b.logits, np.asarray(m.start([*PROMPT, 50]).logits))


def test_sampling_is_seeded_and_stays_in_the_nucleus() -> None:
    p = weights(CFG)
    m = Model(p, CFG)
    c = m.start(PROMPT)

    def draw(seed: int, temperature: float = 1.0) -> tuple[int, ...]:
        s = Stream(m, c, 12, temperature=temperature, top_p=0.9, rng=generator(seed), stop=V - 1)
        return sample(s).ids

    assert draw(5) == draw(5)
    assert draw(5) != draw(6)
    assert draw(5, 0.0) == greedy(p, CFG, PROMPT, 12, stop=V - 1).ids
    logits = mx.array([*np.log([0.5, 0.3, 0.15, 0.05]).tolist(), -np.inf], mx.float32)
    rng = generator(0)
    got = {pick(logits, 1.0, 0.7, rng) for _ in range(300)}
    assert got == {0, 1}  # 0.5 + 0.3 reach 0.7; the rest are outside the nucleus
    got = {pick(logits, 1.0, 1.0, rng) for _ in range(300)}
    assert 4 not in got  # probability 0: a masked id
    assert {pick(logits, 1.0, 0.01, rng) for _ in range(20)} == {0}


def test_decoding_counts_no_table_reads() -> None:
    cfg = replace(CFG, table=True)
    tab = table_for(cfg)
    tab.track_reads()
    assert tab.reads is not None
    tab.reads[:] = 7
    m = Model(weights(cfg), cfg, table=tab)
    sample(Stream(m, m.start(PROMPT), 10, temperature=1.0, rng=generator(0)))
    assert tab.reads is not None
    assert (tab.reads == 7).all()


def test_the_context_limit_ends_a_sample_and_refuses_a_longer_prompt() -> None:
    m = Model(weights(CFG), CFG, limit=10)
    s = Stream(m, m.start(PROMPT), 20, stop=V - 1)
    ids = sample(s).ids
    assert len(PROMPT) + len(ids) == 10  # an eleventh id would pass the context
    assert not s.stopped
    assert len(s.cache.ids) == 10
    with pytest.raises(ValueError, match="context"):
        m.start(list(range(11)))


def test_stops_and_refusals_follow_greedy() -> None:
    p = weights(CFG)
    m = Model(p, CFG)
    first = greedy(p, CFG, PROMPT, 1, stop=V - 1).ids[0]
    s = Stream(m, m.start(PROMPT), 5, stop=first)
    assert sample(s).ids == ()
    assert s.stopped
    for bad in ([1, 2], [0, 0], [0, V], []):
        with pytest.raises(ValueError, match="prompt"):
            m.start(bad)
    with pytest.raises(ValueError, match="prompt"):
        m.advance(m.start(PROMPT), [7, 0])
    with pytest.raises(ValueError, match="together"):
        Model(p, replace(CFG, table=True))
    with pytest.raises(ValueError, match="top_p"):
        Stream(m, m.start(PROMPT), 5, top_p=0)
    assert isinstance(m.start(PROMPT), Cache)


@pytest.mark.parametrize("table", [False, True], ids=["table-off", "table-on"])
@pytest.mark.parametrize("path", ["banded", "masked", "fused"])
def test_a_prompt_longer_than_the_window_in_one_call(path: str, table: bool) -> None:
    cfg = replace(CFG, attn_path=path, table=table)
    p = weights(cfg)
    tab = table_for(cfg) if table else None
    ids = [0, *np.random.default_rng(3).integers(17, V, 4 * W + 3).tolist()]
    assert close(Model(p, cfg, table=tab).start(ids).logits, oracle(p, cfg, ids, tab))
