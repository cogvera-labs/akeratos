"""The cached decoder: each layer keeps its keys and values, so a new token costs one position.

`Model.start(ids)` reads a prompt and returns a `Cache`; `Model.advance(cache, ids)` reads one or
more ids after it and returns a new `Cache`. A cache is a value: advancing never changes the one
it starts from, so a caller can keep a prompt's cache and continue it more than once.
`Cache.logits` are the FP32 logits [V] after the last id read, the masked, capped head that
`infer.greedy` reads. `Stream` makes tokens from a cache one at a time, greedily or by sampling.

A prompt is one segment, id 0 first and nowhere else, as `greedy` requires. Every position is
computed as `model.hidden` computes it: the x0 and table terms, the value-embedding rows and
their gate, the norm placement, RoPE at absolute positions with each layer type's base. A
sliding layer keeps the keys and values of its last `window` positions, a global layer all of
them. Attention is MLX's fused kernel over the kept keys and the new ones, under the rule every
`attn.path` masks by: key at or before the query, within `window` keys on a sliding layer.

With the table on, a new position's table term is gathered from its own n-grams. The hasher
reads at most `max(orders) - 1` ids before a position, so the keys come from that many earlier
ids and the new ones, and the cost per token does not grow with the sequence. The decoder never
updates the table, and it suspends the read counts while it gathers.

A cache holds at most `limit` ids, Billet's trained context (`MAX_DOC_TOKENS`, 2,048, id 0
included). Reading past it raises ValueError, and a `Stream` ends, not stopped, when its next
token would pass it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from akeratos._compat.mlx_seam import evaluate
from akeratos.configs import SEP_ID, ModelConfig
from akeratos.data.chat import MAX_DOC_TOKENS
from akeratos.infer import STOP_ID
from akeratos.model import (
    Params,
    dense,
    head_logits,
    masked_id_mask,
    qkv,
    rms_norm,
    sublayers,
    table_term,
    ve_rows,
    x0,
)
from akeratos.rng import derive
from akeratos.table.table import Table


@dataclass(frozen=True)
class Cache:
    """What a model has read: the ids, each layer's kept keys and values, the next logits.

    `keys[i]` and `values[i]` [1, kv, n_i, hd] hold the last n_i positions read, after RoPE.
    """

    ids: tuple[int, ...]
    keys: tuple[mx.array, ...]
    values: tuple[mx.array, ...]
    logits: mx.array


class Model:
    """A model's weights, configuration and table, read through a cache in `dtype`."""

    def __init__(
        self,
        params: Params,
        cfg: ModelConfig,
        *,
        table: Table | None = None,
        dtype: mx.Dtype = mx.float32,
        limit: int = MAX_DOC_TOKENS,
    ) -> None:
        if cfg.table != (table is not None):
            raise ValueError("the model's table term and the decoder's table must be on together")
        self.params, self.cfg, self.table, self.dtype, self.limit = params, cfg, table, dtype, limit
        self.masked = masked_id_mask(cfg)
        self.sites = {layer: j for j, layer in enumerate(cfg.sites())} if cfg.table else {}

    def start(self, ids: Sequence[int]) -> Cache:
        """The cache after reading the prompt `ids`, id 0 first."""
        if not ids or int(ids[0]) != SEP_ID or SEP_ID in ids[1:]:
            raise ValueError("a prompt is one segment: id 0 first and nowhere else")
        c = self.cfg
        empty = mx.zeros((1, c.n_kv_heads, 0, c.head_dim), self.dtype)
        none = Cache((), (empty,) * c.n_layers, (empty,) * c.n_layers, mx.zeros((0,)))
        return self._read(none, [int(i) for i in ids])

    def advance(self, cache: Cache, ids: Sequence[int]) -> Cache:
        """A new cache: `cache` after reading `ids` too. `cache` stays as it was."""
        if not ids:
            raise ValueError("advance reads at least one id")
        new = [int(i) for i in ids]
        if SEP_ID in new:
            raise ValueError("a prompt is one segment: id 0 first and nowhere else")
        return self._read(cache, new)

    def _read(self, prev: Cache, new: list[int]) -> Cache:
        c, dtype = self.cfg, self.dtype
        if max(new) >= c.vocab_size or min(new) < 0:
            raise ValueError("a prompt id outside [0, vocab_size)")
        ids = prev.ids + tuple(new)
        if len(ids) > self.limit:
            raise ValueError(f"{len(ids)} ids pass the model's context of {self.limit}")
        x = mx.array([new], mx.int32)
        e = x0(self.params, c, x, dtype)
        t = self._term(ids, len(new))
        h = e
        keys: list[mx.array] = []
        values: list[mx.array] = []
        for i in range(c.n_layers):
            if c.x0_inject:
                h = h + self.params["xl"][i].astype(dtype) * e
            if i in self.sites and t is not None:
                h = h + self.params["tl"][self.sites[i]].astype(dtype) * t
            layer = _Layer(self, i, prev, x, len(prev.ids))
            h = sublayers(self.params, c, i, h, layer.attend)
            keys.append(layer.kept[0])
            values.append(layer.kept[1])
        h = rms_norm(h[:, -1:, :], self.params["final_norm.weight"], c.rms_norm_eps)
        logits = head_logits(self.params, c, h, self.masked)[0, -1]
        evaluate(logits, keys, values)
        return Cache(ids, tuple(keys), tuple(values), logits)

    def _term(self, ids: tuple[int, ...], n: int) -> mx.array | None:
        """The table term [1, n, d] of the last n of `ids`, or None with the table off."""
        table = self.table
        if table is None:
            return None
        back = max(table.cfg.orders) - 1
        tail = np.asarray([ids[max(0, len(ids) - n - back) :]], np.int64)
        rows = table.keys(tail)[:, -n:]
        reads, table.reads = table.reads, None  # a decoder counts no reads
        try:
            ws = table.gather(rows)
        finally:
            table.reads = reads
        return table_term(ws.W, ws.idx, self.cfg.d_model, self.dtype)


class _Layer:
    """Layer i's attention for the new positions over the keys `prev` kept; `kept` after it runs."""

    def __init__(self, m: Model, i: int, prev: Cache, x: mx.array, at: int) -> None:
        self.m, self.i, self.prev, self.x, self.at = m, i, prev, x, at
        self.kept: tuple[mx.array, mx.array] = (prev.keys[i], prev.values[i])

    def attend(self, a_in: mx.array) -> mx.array:
        m, i, c = self.m, self.i, self.m.cfg
        pre = f"layers.{i}.attn."
        ve = ve_rows(m.params, i, self.x, m.dtype)
        q, k, v = qkv(m.params, pre, c, i, a_in, ve, self.at)
        k = mx.concatenate([self.prev.keys[i], k], axis=2)
        v = mx.concatenate([self.prev.values[i], v], axis=2)
        n, total = q.shape[2], k.shape[2]
        end = self.at + n
        qpos = mx.arange(self.at, end)[:, None]
        kpos = mx.arange(end - total, end)[None]
        mask = kpos <= qpos
        window = None if c.is_global(i) else c.window
        if window is not None:
            mask = mask & (qpos - kpos < window)
            self.kept = (k[:, :, -window:], v[:, :, -window:])
        else:
            self.kept = (k, v)
        o = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=c.head_dim**-0.5, mask=mask[None, None]
        )
        o = mx.reshape(mx.transpose(o, (0, 2, 1, 3)), (1, n, c.n_heads * c.head_dim))
        return dense(o, m.params[pre + "o.weight"])


def generator(seed: int) -> np.random.Generator:
    """The sampler's generator for `seed`: one seed gives one sample on one machine."""
    return np.random.Generator(np.random.Philox(key=derive(seed, "decode.sample")))


def pick(
    logits: mx.array, temperature: float, top_p: float, rng: np.random.Generator | None
) -> int:
    """The next id: the arg-max at temperature 0, else a draw from the nucleus.

    The nucleus is the fewest most probable ids whose probabilities, at `temperature`, sum to at
    least `top_p`. A masked id has probability 0 and is never drawn.
    """
    z = np.asarray(logits, np.float32)
    if temperature == 0 or rng is None:
        return int(np.argmax(z))
    w = z.astype(np.float64) / temperature
    p = np.exp(w - w.max())
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    keep = order[: min(int(np.searchsorted(np.cumsum(p[order]), top_p)), len(order) - 1) + 1]
    return int(keep[rng.choice(len(keep), p=p[keep] / p[keep].sum())])


class Stream:
    """New tokens from `cache`, made as the caller iterates; the caller may stop at any time.

    Iteration ends at the stop id (`stopped` true), at an id 0, which would open a new document
    (not stopped), after `max_new` tokens, or when the next token would pass the model's limit.
    No masked id is ever made. `cache` holds the prompt and the tokens made, but never the
    `max_new`-th, which nothing reads.
    `temperature` 0 is greedy; otherwise `rng` (`generator`) draws from the nucleus `top_p`.
    """

    def __init__(
        self,
        model: Model,
        cache: Cache,
        max_new: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
        stop: int = STOP_ID,
    ) -> None:
        if temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("temperature must be at least 0 and top_p in (0, 1]")
        if temperature > 0 and rng is None:
            raise ValueError("sampling at a temperature above 0 needs a generator")
        self.model, self.cache, self.max_new, self.stop = model, cache, max_new, stop
        self.temperature, self.top_p, self.rng = temperature, top_p, rng
        self.stopped = False

    def __iter__(self) -> Iterator[int]:
        for k in range(self.max_new):
            if len(self.cache.ids) >= self.model.limit:
                return
            tok = pick(self.cache.logits, self.temperature, self.top_p, self.rng)
            if tok in (self.stop, SEP_ID):
                self.stopped = tok == self.stop
                return
            yield tok
            if k + 1 < self.max_new:  # the last token is never read
                self.cache = self.model.advance(self.cache, [tok])
