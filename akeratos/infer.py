"""KV-cached greedy decoder (single-stream and batched) for uncurated samples, chat, and IFEval.

`Decoder` pre-casts dense weights and pre-fuses per-layer QKV (and GLU up+gate) projections once,
allocates fixed-shape KV cache buffers, and compiles the single-token decode step with `mx.compile`.
`greedy` provides the drop-in single-prompt entry point; `Decoder.decode_batch` decodes multiple
prompts in parallel using left-padded prefill with per-row RoPE offsets.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

from akeratos._compat.mlx_seam import async_evaluate, evaluate
from akeratos.configs import SEP_ID, ModelConfig
from akeratos.model import (
    EMBED,
    Params,
    finish_logits,
    gather,
    gelu_tanh,
    masked_id_mask,
    relu2,
    rms_norm,
    rope_freqs,
    table_term,
    ve_name,
)
from akeratos.table.table import Table

STOP_ID = 2  # `<|im_end|>`: every turn ends there, and generation stops there
_CACHE_ALIGN = 64


@dataclass(frozen=True)
class Sample:
    """The generated ids, the stop id excluded, and whether the decoder emitted the stop id."""

    ids: tuple[int, ...]
    stopped: bool


def _padded(ids: list[int], window: int | None) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """The ids as [1, m], padded with id 0 to a multiple of `window`, and the segment ids."""
    n = len(ids)
    m = n if window is None else -(-n // window) * window
    x = np.zeros((1, m), np.int32)
    x[0, :n] = ids
    seg = np.zeros((1, m), np.int32)
    seg[0, n:] = 1
    return x, seg


def _check_prompt(ids: list[int], vocab_size: int) -> None:
    if not ids or ids[0] != SEP_ID or SEP_ID in ids[1:]:
        raise ValueError("a prompt is one segment: id 0 first and nowhere else")
    if max(ids) >= vocab_size or min(ids) < 0:
        raise ValueError("a prompt id outside [0, vocab_size)")


@dataclass(frozen=True)
class _LayerWeights:
    w_qkv: mx.array
    w_o: mx.array
    q_norm: mx.array
    k_norm: mx.array
    ve_table: mx.array | None
    ve_gate: mx.array | None
    w_ffn_in: mx.array  # w_up (relu2) or concatenated [w_up; w_gate] (glu)
    w_down: mx.array
    norm_ai: mx.array | None
    norm_ao: mx.array | None
    norm_fi: mx.array | None
    norm_fo: mx.array | None
    is_global: bool
    freqs: mx.array


def _pack_layers(params: Params, cfg: ModelConfig, dtype: mx.Dtype) -> tuple[_LayerWeights, ...]:
    ve_set = set(cfg.ve_layers())
    fg = rope_freqs(cfg, True)
    fl = rope_freqs(cfg, False)
    has_in = cfg.norm_placement in ("peri", "pre")
    has_out = cfg.norm_placement in ("peri", "post")
    layers: list[_LayerWeights] = []
    for i in range(cfg.n_layers):
        pre = f"layers.{i}."
        ap, fp = pre + "attn.", pre + "ffn."
        w_qkv = mx.concatenate(
            [
                params[ap + "q.weight"].astype(dtype),
                params[ap + "k.weight"].astype(dtype),
                params[ap + "v.weight"].astype(dtype),
            ],
            axis=0,
        )
        if cfg.ffn_kind == "glu":
            w_ffn_in = mx.concatenate(
                [params[fp + "up.weight"].astype(dtype), params[fp + "gate.weight"].astype(dtype)],
                axis=0,
            )
        else:
            w_ffn_in = params[fp + "up.weight"].astype(dtype)
        has_ve = i in ve_set
        glob = cfg.is_global(i)
        layers.append(
            _LayerWeights(
                w_qkv=w_qkv,
                w_o=params[ap + "o.weight"].astype(dtype),
                q_norm=params[ap + "q_norm.weight"].astype(dtype),
                k_norm=params[ap + "k_norm.weight"].astype(dtype),
                ve_table=params[ve_name(i)] if has_ve else None,
                ve_gate=params[ap + "ve_gate.weight"].astype(dtype) if has_ve else None,
                w_ffn_in=w_ffn_in,
                w_down=params[fp + "down.weight"].astype(dtype),
                norm_ai=params[pre + "norm_attn_in.weight"].astype(dtype) if has_in else None,
                norm_ao=params[pre + "norm_attn_out.weight"].astype(dtype) if has_out else None,
                norm_fi=params[pre + "norm_ffn_in.weight"].astype(dtype) if has_in else None,
                norm_fo=params[pre + "norm_ffn_out.weight"].astype(dtype) if has_out else None,
                is_global=glob,
                freqs=fg if glob else fl,
            )
        )
    return tuple(layers)


class Decoder:
    """Reusable compiled KV-cached greedy decoder for single and batched prompts."""

    def __init__(
        self,
        params: Params,
        cfg: ModelConfig,
        *,
        table: Table | None = None,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        if cfg.table != (table is not None):
            raise ValueError("the model's table term and the decoder's table must be on together")
        self.cfg = cfg
        self.table = table
        self.dtype = dtype
        self.masked = masked_id_mask(cfg)
        self.embed_master = params[EMBED]
        self.embed_head = params[EMBED].astype(dtype)
        self.final_norm = params["final_norm.weight"].astype(dtype)
        self.xl = params["xl"].astype(dtype) if cfg.x0_inject else None
        self.sites = {layer: j for j, layer in enumerate(cfg.sites())} if cfg.table else {}
        self.tl = params["tl"].astype(dtype) if cfg.table else None
        self.layers = _pack_layers(params, cfg, dtype)
        self._step_fns: dict[tuple[int, int, bool], Callable[..., Any]] = {}
        arrays: list[mx.array] = [self.embed_head, self.final_norm]
        if self.xl is not None:
            arrays.append(self.xl)
        if self.tl is not None:
            arrays.append(self.tl)
        for lw in self.layers:
            arrays.extend([lw.w_qkv, lw.w_o, lw.q_norm, lw.k_norm, lw.w_ffn_in, lw.w_down])
            opts = (lw.ve_gate, lw.norm_ai, lw.norm_ao, lw.norm_fi, lw.norm_fo)
            arrays.extend([opt for opt in opts if opt is not None])
        evaluate(arrays)

    def _x0(self, ids: mx.array) -> mx.array:
        e = gather(self.embed_master, ids, self.dtype)
        if self.cfg.input_scale == "norm":
            return mx.fast.rms_norm(e, None, self.cfg.rms_norm_eps)
        if self.cfg.input_scale == "sqrt_d":
            return e * (self.cfg.d_model**0.5)
        return e

    def _ffn(self, lw: _LayerWeights, x: mx.array) -> mx.array:
        if self.cfg.ffn_kind == "glu":
            u, g = mx.split(x @ lw.w_ffn_in.T, 2, axis=-1)
            return (gelu_tanh(g) * u) @ lw.w_down.T
        return relu2(x @ lw.w_ffn_in.T) @ lw.w_down.T

    def _qkv_proj(
        self, lw: _LayerWeights, a_in: mx.array, ids: mx.array, rope_offset: int | mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        c = self.cfg
        B, T, _ = a_in.shape
        H, kv, hd, eps = c.n_heads, c.n_kv_heads, c.head_dim, c.rms_norm_eps
        q_raw, k_raw, v_raw = mx.split(a_in @ lw.w_qkv.T, [H * hd, H * hd + kv * hd], axis=-1)
        q = mx.fast.rms_norm(mx.reshape(q_raw, (B, T, H, hd)), lw.q_norm, eps)
        k = mx.fast.rms_norm(mx.reshape(k_raw, (B, T, kv, hd)), lw.k_norm, eps)
        v = mx.fast.rms_norm(mx.reshape(v_raw, (B, T, kv, hd)), None, eps)
        if lw.ve_table is not None and lw.ve_gate is not None:
            ve = gather(lw.ve_table, ids, self.dtype)
            gate = 3.0 * mx.sigmoid(a_in[..., : c.ve_gate_width] @ lw.ve_gate.T)
            v = v + gate[..., None] * mx.reshape(ve, (B, T, kv, hd))
        q = mx.fast.rope(
            mx.transpose(q, (0, 2, 1, 3)),
            hd,
            traditional=False,
            base=None,
            scale=1.0,
            offset=rope_offset,
            freqs=lw.freqs,
        )
        k = mx.fast.rope(
            mx.transpose(k, (0, 2, 1, 3)),
            hd,
            traditional=False,
            base=None,
            scale=1.0,
            offset=rope_offset,
            freqs=lw.freqs,
        )
        return q, k, mx.transpose(v, (0, 2, 1, 3))

    def _apply_sublayers(
        self, lw: _LayerWeights, x: mx.array, attend_fn: Callable[[mx.array], mx.array]
    ) -> mx.array:
        eps = self.cfg.rms_norm_eps
        if self.cfg.norm_placement == "peri":
            a = attend_fn(mx.fast.rms_norm(x, lw.norm_ai, eps))
            x = x + mx.fast.rms_norm(a, lw.norm_ao, eps)
            f = self._ffn(lw, mx.fast.rms_norm(x, lw.norm_fi, eps))
            return x + mx.fast.rms_norm(f, lw.norm_fo, eps)
        if self.cfg.norm_placement == "pre":
            x = x + attend_fn(mx.fast.rms_norm(x, lw.norm_ai, eps))
            return x + self._ffn(lw, mx.fast.rms_norm(x, lw.norm_fi, eps))
        x = mx.fast.rms_norm(x + attend_fn(x), lw.norm_ao, eps)
        return mx.fast.rms_norm(x + self._ffn(lw, x), lw.norm_fo, eps)

    def _argmax_head(self, x_last: mx.array) -> mx.array:
        h = rms_norm(x_last, self.final_norm, self.cfg.rms_norm_eps)
        z = finish_logits(h @ self.embed_head.T, self.cfg, self.masked)
        return mx.argmax(z[:, 0, :], axis=-1).astype(mx.int32)

    def _gather_table_term(
        self, table: Table, ids_i64: NDArray[np.int64], take_last: int | None = None
    ) -> mx.array:
        rows = table.keys(ids_i64, trusted=True)
        if take_last is not None:
            rows = rows[:, -take_last:]
        reads, table.reads = table.reads, None
        try:
            ws = table.gather(rows, evaluated=False)
        finally:
            table.reads = reads
        return table_term(ws.W, ws.idx, self.cfg.d_model, self.dtype)

    def _prefill(
        self,
        ids_np: NDArray[np.int32],
        start_col: mx.array,
        rope_offset: int | mx.array,
        cap: int,
    ) -> tuple[mx.array, tuple[mx.array, ...], tuple[mx.array, ...]]:
        c = self.cfg
        B, L = ids_np.shape
        ids = mx.array(ids_np)
        e = self._x0(ids)
        t = (
            self._gather_table_term(self.table, ids_np.astype(np.int64))
            if self.table is not None
            else None
        )
        x = e
        scale = c.head_dim**-0.5
        W = c.window
        # Build prefill masks once
        if B == 1:
            g_mask: str | mx.array | None = "causal" if L > 1 else None
            if W is not None and L > W:
                qp, kp = mx.arange(L)[:, None], mx.arange(L)[None]
                s_mask: str | mx.array | None = ((kp <= qp) & (qp - kp < W))[None, None]
            else:
                s_mask = g_mask
        else:
            qp = mx.arange(L, dtype=mx.int32)[None, :, None]
            kp = mx.arange(L, dtype=mx.int32)[None, None, :]
            valid = kp >= start_col[:, :, None]
            gm = (kp <= qp) & valid
            g_mask = gm[:, None, :, :]
            s_mask = (gm & ((qp - kp) < W))[:, None, :, :] if W is not None else g_mask

        k_bufs: list[mx.array] = []
        v_bufs: list[mx.array] = []
        pad_len = cap - L
        for i, lw in enumerate(self.layers):
            if self.xl is not None:
                x = x + self.xl[i] * e
            if i in self.sites and t is not None and self.tl is not None:
                x = x + self.tl[self.sites[i]] * t
            captured: list[mx.array] = []

            def attend_pre(
                a_in: mx.array, _lw: _LayerWeights = lw, _cap: list[mx.array] = captured
            ) -> mx.array:
                q, k, v = self._qkv_proj(_lw, a_in, ids, rope_offset)
                _cap.extend([k, v])
                m = g_mask if _lw.is_global else s_mask
                o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=m)
                return (
                    mx.reshape(mx.transpose(o, (0, 2, 1, 3)), (B, L, c.n_heads * c.head_dim))
                    @ _lw.w_o.T
                )

            x = self._apply_sublayers(lw, x, attend_pre)
            kp_i, vp_i = captured
            if pad_len > 0:
                zeros = mx.zeros((B, c.n_kv_heads, pad_len, c.head_dim), self.dtype)
                kp_i = mx.concatenate([kp_i, zeros], axis=2)
                vp_i = mx.concatenate([vp_i, zeros], axis=2)
            k_bufs.append(kp_i)
            v_bufs.append(vp_i)
        return self._argmax_head(x[:, -1:, :]), tuple(k_bufs), tuple(v_bufs)

    def _step_fn(self, B: int, cap: int, has_table: bool) -> Callable[..., Any]:
        key = (B, cap, has_table)
        if key in self._step_fns:
            return self._step_fns[key]
        c = self.cfg
        H, kv, hd = c.n_heads, c.n_kv_heads, c.head_dim
        scale = hd**-0.5
        W = c.window
        k_idx = mx.arange(cap, dtype=mx.int32)[None, :]

        def step(
            tok: mx.array,
            col: mx.array,
            rope_pos: mx.array,
            start_col: mx.array,
            k_bufs: tuple[mx.array, ...],
            v_bufs: tuple[mx.array, ...],
            t_term: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, ...], tuple[mx.array, ...]]:
            e = self._x0(tok)
            x = e
            col_2d = mx.reshape(col, (1, 1))
            gm = ((k_idx >= start_col) & (k_idx <= col_2d))[:, None, None, :]
            if W is not None:
                lo = mx.maximum(start_col, col_2d - (W - 1))
                sm = ((k_idx >= lo) & (k_idx <= col_2d))[:, None, None, :]
            else:
                sm = gm
            put_idx = mx.broadcast_to(mx.reshape(col, (1, 1, 1, 1)), (B, kv, 1, hd))
            new_ks: list[mx.array] = []
            new_vs: list[mx.array] = []
            for i, lw in enumerate(self.layers):
                if self.xl is not None:
                    x = x + self.xl[i] * e
                if has_table and i in self.sites and self.tl is not None:
                    x = x + self.tl[self.sites[i]] * t_term
                kb_in, vb_in = k_bufs[i], v_bufs[i]
                updated: list[mx.array] = []

                def attend_one(
                    a_in: mx.array,
                    _lw: _LayerWeights = lw,
                    _kb: mx.array = kb_in,
                    _vb: mx.array = vb_in,
                    _upd: list[mx.array] = updated,
                ) -> mx.array:
                    q, k_new, v_new = self._qkv_proj(_lw, a_in, tok, rope_pos)
                    kb = mx.put_along_axis(_kb, put_idx, k_new, axis=2)
                    vb = mx.put_along_axis(_vb, put_idx, v_new, axis=2)
                    _upd.extend([kb, vb])
                    m = gm if _lw.is_global else sm
                    o = mx.fast.scaled_dot_product_attention(q, kb, vb, scale=scale, mask=m)
                    return mx.reshape(mx.transpose(o, (0, 2, 1, 3)), (B, 1, H * hd)) @ _lw.w_o.T

                x = self._apply_sublayers(lw, x, attend_one)
                new_ks.append(updated[0])
                new_vs.append(updated[1])
            return self._argmax_head(x), tuple(new_ks), tuple(new_vs)

        compiled = mx.compile(step) if mx.default_device() == mx.gpu else step
        self._step_fns[key] = compiled
        return compiled

    def decode_one(self, context: Sequence[int], max_new: int, *, stop: int = STOP_ID) -> Sample:
        """Decode greedily from a single prompt `context`."""
        ids = [int(i) for i in context]
        _check_prompt(ids, self.cfg.vocab_size)
        if max_new <= 0:
            return Sample((), False)
        return self._run_batch([ids], max_new, stop)[0]

    def decode_batch(
        self,
        contexts: Sequence[Sequence[int]],
        max_new: int,
        *,
        batch_size: int = 16,
        stop: int = STOP_ID,
    ) -> list[Sample]:
        """Decode multiple prompts in parallel chunks of `batch_size`, sorted by length."""
        ctxs = [[int(i) for i in ctx] for ctx in contexts]
        for p in ctxs:
            _check_prompt(p, self.cfg.vocab_size)
        if not ctxs:
            return []
        if max_new <= 0:
            return [Sample((), False) for _ in ctxs]
        order = sorted(range(len(ctxs)), key=lambda i: len(ctxs[i]))
        results: list[Sample | None] = [None] * len(ctxs)
        for a in range(0, len(order), batch_size):
            idxs = order[a : a + batch_size]
            chunk = [ctxs[i] for i in idxs]
            for idx, sample in zip(idxs, self._run_batch(chunk, max_new, stop), strict=True):
                results[idx] = sample
        return [r for r in results if r is not None]

    def _run_batch(self, ctxs: list[list[int]], max_new: int, stop: int) -> list[Sample]:
        B = len(ctxs)
        lens = [len(p) for p in ctxs]
        l_max = max(lens)
        cap = ((l_max + max_new + _CACHE_ALIGN - 1) // _CACHE_ALIGN) * _CACHE_ALIGN
        if B == 1:
            x_pre, _ = _padded(ctxs[0], None)
            starts_np = np.zeros((1, 1), dtype=np.int32)
            offsets_np = np.zeros((1,), dtype=np.int32)
        else:
            x_pre = np.zeros((B, l_max), dtype=np.int32)
            starts_np = np.zeros((B, 1), dtype=np.int32)
            offsets_np = np.zeros((B,), dtype=np.int32)
            for b, p in enumerate(ctxs):
                pad = l_max - len(p)
                x_pre[b, pad:] = p
                starts_np[b, 0] = pad
                offsets_np[b] = -pad
        start_col = mx.array(starts_np)
        rope_off: int | mx.array = 0 if B == 1 else mx.array(offsets_np)
        nxt_arr, k_bufs, v_bufs = self._prefill(x_pre, start_col, rope_off, cap)
        if max_new == 1:
            toks = np.asarray(nxt_arr, np.int64).tolist()
            return [
                Sample((), t == stop) if t in (stop, SEP_ID) else Sample((int(t),), False)
                for t in toks
            ]
        return self._loop_steps(
            ctxs, lens, l_max, max_new, stop, start_col, nxt_arr, k_bufs, v_bufs
        )

    def _loop_steps(
        self,
        ctxs: list[list[int]],
        lens: list[int],
        l_max: int,
        max_new: int,
        stop: int,
        start_col: mx.array,
        nxt_arr: mx.array,
        k_bufs: tuple[mx.array, ...],
        v_bufs: tuple[mx.array, ...],
    ) -> list[Sample]:
        B = len(ctxs)
        has_table = self.table is not None
        cap = k_bufs[0].shape[2]
        step_fn = self._step_fn(B, cap, has_table)
        if self.table is None:
            return self._loop_no_table(
                B, lens, l_max, max_new, stop, start_col, nxt_arr, k_bufs, v_bufs, step_fn
            )
        return self._loop_with_table(
            self.table,
            B,
            ctxs,
            lens,
            l_max,
            max_new,
            stop,
            start_col,
            nxt_arr,
            k_bufs,
            v_bufs,
            step_fn,
        )

    def _loop_no_table(
        self,
        B: int,
        lens: list[int],
        l_max: int,
        max_new: int,
        stop: int,
        start_col: mx.array,
        nxt_arr: mx.array,
        k_bufs: tuple[mx.array, ...],
        v_bufs: tuple[mx.array, ...],
        step_fn: Callable[..., Any],
    ) -> list[Sample]:
        dummy_t = mx.zeros((B, 1, 1), self.dtype)
        outs: list[list[int]] = [[] for _ in range(B)]
        stopped = [False] * B
        done = [False] * B
        async_evaluate(nxt_arr, k_bufs, v_bufs)
        for s in range(max_new):
            prev_tok = nxt_arr
            if s + 1 < max_new:
                col = mx.array(l_max + s, mx.int32)
                rpos = mx.array([ln + s for ln in lens], mx.int32)
                nxt_arr, k_bufs, v_bufs = step_fn(
                    prev_tok[:, None], col, rpos, start_col, k_bufs, v_bufs, dummy_t
                )
                async_evaluate(nxt_arr, k_bufs, v_bufs)
            for b, v in enumerate(np.asarray(prev_tok, np.int64).tolist()):
                if not done[b]:
                    if v in (stop, SEP_ID):
                        done[b], stopped[b] = True, v == stop
                    else:
                        outs[b].append(int(v))
            if all(done):
                break
        return [Sample(tuple(outs[b]), stopped[b]) for b in range(B)]

    def _loop_with_table(
        self,
        table: Table,
        B: int,
        ctxs: list[list[int]],
        lens: list[int],
        l_max: int,
        max_new: int,
        stop: int,
        start_col: mx.array,
        nxt_arr: mx.array,
        k_bufs: tuple[mx.array, ...],
        v_bufs: tuple[mx.array, ...],
        step_fn: Callable[..., Any],
    ) -> list[Sample]:
        back = max(table.cfg.orders) - 1
        outs: list[list[int]] = [[] for _ in range(B)]
        stopped = [False] * B
        done = [False] * B
        histories = [list(p) for p in ctxs]
        tail = np.zeros((B, back + 1), dtype=np.int64)
        for s in range(max_new):
            for b, v in enumerate(np.asarray(nxt_arr, np.int64).tolist()):
                if not done[b]:
                    if v in (stop, SEP_ID):
                        done[b], stopped[b] = True, v == stop
                    else:
                        iv = int(v)
                        outs[b].append(iv)
                        histories[b].append(iv)
            if all(done) or s + 1 >= max_new:
                break
            for b in range(B):
                seg = histories[b][max(0, len(histories[b]) - (back + 1)) :]
                tail[b, :] = 0
                tail[b, len(tail[b]) - len(seg) :] = seg
            t_term = self._gather_table_term(table, tail, take_last=1)
            tok_in = mx.array([[histories[b][-1]] for b in range(B)], mx.int32)
            col = mx.array(l_max + s, mx.int32)
            rpos = mx.array([ln + s for ln in lens], mx.int32)
            nxt_arr, k_bufs, v_bufs = step_fn(tok_in, col, rpos, start_col, k_bufs, v_bufs, t_term)
        return [Sample(tuple(outs[b]), stopped[b]) for b in range(B)]


def greedy(
    params: Params,
    cfg: ModelConfig,
    context: Sequence[int],
    max_new: int,
    *,
    table: Table | None = None,
    dtype: mx.Dtype = mx.float32,
    stop: int = STOP_ID,
) -> Sample:
    """Decode greedily from the prompt `context` until `stop` or `max_new` new tokens."""
    return Decoder(params, cfg, table=table, dtype=dtype).decode_one(context, max_new, stop=stop)
