"""Custom Metal kernels (`mx.fast.metal_kernel`) for attention, LM-head CE, and table updates.

`attn.path` fused runs every layer's attention core through three Metal kernels
(`mf_flash_fwd`, `mf_flash_dq`, `mf_flash_dkdv`), using hardware `simdgroup_matrix<bfloat16_t, 8, 8>`
multiply-accumulate into FP32 accumulators, wrapped in `mx.custom_function`.

This module is also the package's only file that builds custom Metal kernels, providing:
  - `softcap_ce`: streaming BF16 softcap + masked cross-entropy + z-loss without `[N, V]` FP32 logits;
  - `table_f2_stochastic_step`: fused sparse row-Adam + stochastic BF16 rounding;
  - `csr_row_sum`: deterministic CSR row gather-sum for multi-micro-batch table accumulation.
"""

from collections.abc import Callable
from typing import NamedTuple, Protocol, cast

import mlx.core as mx

from akeratos.flash_metal import (
    CE_BWD_SRC,
    CE_FWD_SRC,
    CE_HEADER,
    CSR_SUM_SRC,
    DKDV_SRC,
    DQ_SRC,
    FWD_SRC,
    HEADER,
    TABLE_ADAM_SR_SRC,
    TABLE_HEADER,
)


class Bounds(NamedTuple):
    """One layer type's mask as bounds, int32 [B, T]: keys lo[p]..p; queries c..qend[c]."""

    lo: mx.array
    qend: mx.array


class Tiles(NamedTuple):
    """Tile sizes: forward and dQ use (bq, bk); dK and dV use (bq2 query rows, bk2 keys)."""

    bq: int = 32
    bk: int = 32
    bq2: int = 16
    bk2: int = 32


TILES = Tiles()
MAX_HEAD_DIM = 128
CE_THREADS = 256


def bounds_pair(segment_ids: mx.array, window: int | None) -> tuple[Bounds, Bounds | None]:
    """Compute global bounds and optional sliding bounds from a single segment scan."""
    seg = segment_ids.astype(mx.int32)
    B, T = seg.shape
    t = mx.broadcast_to(mx.arange(T, dtype=mx.int32)[None], (B, T))
    diff = seg[:, 1:] != seg[:, :-1]
    first = mx.concatenate([mx.ones((B, 1), mx.bool_), diff], axis=1)
    last = mx.concatenate([diff, mx.ones((B, 1), mx.bool_)], axis=1)
    sstart = mx.cummax(mx.where(first, t, 0), axis=1).astype(mx.int32)
    send = mx.cummin(mx.where(last, t, T - 1), axis=1, reverse=True).astype(mx.int32)
    glob = Bounds(sstart, send)
    if window is None:
        return glob, None
    lo = mx.maximum(sstart, t - window + 1).astype(mx.int32)
    qend = mx.minimum(send, t + window - 1).astype(mx.int32)
    return glob, Bounds(lo, qend)


def bounds(segment_ids: mx.array, window: int | None) -> Bounds:
    """The bounds of one layer type: `window` None for global layers."""
    glob, sliding = bounds_pair(segment_ids, window)
    return glob if sliding is None else sliding


def keep_mask(lo: mx.array) -> mx.array:
    """Boolean [B, 1, T, T] (True keeps) equivalent to `lo`: lo[p] <= c <= p."""
    T = lo.shape[1]
    c = mx.arange(T, dtype=mx.int32)
    return ((c[None, None, :] >= lo[:, :, None]) & (c[None, None, :] <= c[None, :, None]))[:, None]


# ---------------------------------------------------------------- reference (pure MLX)


def reference_forward(
    q: mx.array, k: mx.array, v: mx.array, lo: mx.array, scale: float
) -> tuple[mx.array, mx.array]:
    """FP32 masked attention: o [B, T, H, D] in q's dtype and lse [B, H, T] FP32."""
    _, H, _, _ = q.shape
    R = H // k.shape[1]
    qf, kf, vf = (x.astype(mx.float32) for x in (q, k, v))
    kf, vf = mx.repeat(kf, R, axis=1), mx.repeat(vf, R, axis=1)
    s = (qf @ mx.swapaxes(kf, -1, -2)) * scale
    s = mx.where(keep_mask(lo), s, -mx.inf)
    lse = mx.logsumexp(s, axis=-1)
    o = mx.exp(s - lse[..., None]) @ vf
    return mx.transpose(o, (0, 2, 1, 3)).astype(q.dtype), lse


def reference_backward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    lo: mx.array,
    scale: float,
    lse: mx.array,
    o: mx.array,
    do: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """The kernels' backward formulas in FP32 MLX ops: (dq, dk, dv) in the inputs' dtypes."""
    B, H, T, D = q.shape
    kv = k.shape[1]
    R = H // kv
    qf, kf, vf = (x.astype(mx.float32) for x in (q, k, v))
    kr, vr = mx.repeat(kf, R, axis=1), mx.repeat(vf, R, axis=1)
    dof = mx.transpose(do.astype(mx.float32), (0, 2, 1, 3))
    of = mx.transpose(o.astype(mx.float32), (0, 2, 1, 3))
    s = (qf @ mx.swapaxes(kr, -1, -2)) * scale
    p = mx.where(keep_mask(lo), mx.exp(s - lse[..., None]), 0.0)
    dvec = mx.sum(dof * of, axis=-1, keepdims=True)
    dp = dof @ mx.swapaxes(vr, -1, -2)
    ds = p * (dp - dvec)
    dq = (ds @ kr) * scale
    dk = mx.sum(mx.reshape(mx.swapaxes(ds, -1, -2) @ qf, (B, kv, R, T, D)), axis=2) * scale
    dv = mx.sum(mx.reshape(mx.swapaxes(p, -1, -2) @ dof, (B, kv, R, T, D)), axis=2)
    return dq.astype(q.dtype), dk.astype(k.dtype), dv.astype(v.dtype)


# ---------------------------------------------------------------- kernel registry


_Kernel = Callable[..., list[mx.array]]
_SPECS: dict[str, tuple[str, str, list[str], list[str]]] = {
    "fwd": (HEADER, FWD_SRC, ["q", "k", "v", "lo"], ["o", "lse"]),
    "dq": (HEADER, DQ_SRC, ["q", "k", "v", "dout", "lse", "dvec", "lo"], ["dq"]),
    "dkdv": (HEADER, DKDV_SRC, ["q", "k", "v", "dout", "lse", "dvec", "lo", "qend"], ["dk", "dv"]),
    "ce_fwd": (
        CE_HEADER,
        CE_FWD_SRC,
        ["z", "targets", "weights", "masked", "fparams"],
        ["loss_row", "lse"],
    ),
    "ce_bwd": (
        CE_HEADER,
        CE_BWD_SRC,
        ["z", "targets", "weights", "masked", "lse", "cot", "fparams"],
        ["dz"],
    ),
    "table_adam_sr": (
        TABLE_HEADER,
        TABLE_ADAM_SR_SRC,
        ["r_in", "v_in", "stamp_in", "count_in", "g", "rand", "iparams", "fparams"],
        ["r_out", "v_out", "stamp_out", "count_out", "mean_sq_out"],
    ),
    "csr_sum": (TABLE_HEADER, CSR_SUM_SRC, ["all_g", "offsets", "order", "n_rows"], ["out"]),
}
_KERNELS: dict[str, _Kernel] = {}


def _kernel(name: str) -> _Kernel:
    if name not in _KERNELS:
        hdr, src, ins, outs = _SPECS[name]
        _KERNELS[name] = cast(
            _Kernel,
            mx.fast.metal_kernel(
                name=f"mf_{name}",
                input_names=ins,
                output_names=outs,
                source=src,
                header=hdr,
            ),
        )
    return _KERNELS[name]


# ---------------------------------------------------------------- FlashAttention


def _fwd(q: mx.array, k: mx.array, v: mx.array, b: Bounds, vn: int) -> list[mx.array]:
    B, H, T, D = q.shape
    kv = k.shape[1]
    nt = (TILES.bq // 8) * 32
    tpl = [
        ("BQ", TILES.bq),
        ("BK", TILES.bk),
        ("HD", D),
        ("H", H),
        ("KV", kv),
        ("T", T),
        ("VN", vn),
    ]
    return _kernel("fwd")(
        inputs=[q, k, v, b.lo],
        template=tpl,
        grid=((T // TILES.bq) * nt, H, B),
        threadgroup=(nt, 1, 1),
        output_shapes=[(B, T, H, D), (B, H, T)],
        output_dtypes=[q.dtype, mx.float32],
    )


def _bwd(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    b: Bounds,
    lse: mx.array,
    o: mx.array,
    do: mx.array,
    vn: int,
) -> tuple[mx.array, mx.array, mx.array]:
    B, H, T, D = q.shape
    kv = k.shape[1]
    do_c = mx.contiguous(do.astype(q.dtype))
    dvec = mx.sum(do_c.astype(mx.float32) * o.astype(mx.float32), axis=-1)
    nt = (TILES.bq // 8) * 32
    tpl1 = [
        ("BQ", TILES.bq),
        ("BK", TILES.bk),
        ("HD", D),
        ("H", H),
        ("KV", kv),
        ("T", T),
        ("VN", vn),
    ]
    (dq,) = _kernel("dq")(
        inputs=[q, k, v, do_c, lse, dvec, b.lo],
        template=tpl1,
        grid=((T // TILES.bq) * nt, H, B),
        threadgroup=(nt, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )
    nt2 = (TILES.bk2 // 8) * 32
    tpl2 = [
        ("BQ", TILES.bq2),
        ("BK", TILES.bk2),
        ("HD", D),
        ("H", H),
        ("KV", kv),
        ("T", T),
        ("VN", vn),
    ]
    dk, dv = _kernel("dkdv")(
        inputs=[q, k, v, do_c, lse, dvec, b.lo, b.qend],
        template=tpl2,
        grid=((T // TILES.bk2) * nt2, kv, B),
        threadgroup=(nt2, 1, 1),
        output_shapes=[k.shape, v.shape],
        output_dtypes=[k.dtype, v.dtype],
    )
    return dq, dk, dv


def kernels_apply(q: mx.array, k: mx.array) -> bool:
    """Whether `attend` runs the Metal kernels rather than the FP32 reference."""
    _, H, T, D = q.shape
    return (
        mx.default_device() == mx.gpu
        and q.dtype == mx.bfloat16
        and k.dtype == mx.bfloat16
        and H % k.shape[1] == 0
        and D % 8 == 0
        and D <= MAX_HEAD_DIM
        and all(T % t == 0 for t in TILES)
    )


def kernels_fit(heads: int, kv_heads: int, head_dim: int, seq_len: int, dtype: mx.Dtype) -> bool:
    """Whether a run of this shape and compute dtype would run the kernels (`kernels_apply`)."""
    return (
        mx.default_device() == mx.gpu
        and dtype == mx.bfloat16
        and heads % kv_heads == 0
        and head_dim % 8 == 0
        and head_dim <= MAX_HEAD_DIM
        and all(seq_len % t == 0 for t in TILES)
    )


_Fwd = Callable[..., tuple[mx.array, mx.array]]
_Vjp = Callable[
    [tuple[mx.array, ...], tuple[mx.array, ...], tuple[mx.array, ...]], tuple[mx.array, ...]
]


class _Custom(Protocol):
    def __call__(self, *args: mx.array) -> tuple[mx.array, mx.array]: ...

    def vjp(self, f: _Vjp) -> _Vjp: ...


def _make_attn_core(vn: int) -> _Custom:
    def fwd(
        q: mx.array, k: mx.array, v: mx.array, lo: mx.array, qend: mx.array
    ) -> tuple[mx.array, mx.array]:
        if kernels_apply(q, k):
            o, lse = _fwd(q, k, v, Bounds(lo, qend), vn)
            return o, lse
        v_ref = mx.swapaxes(v, 1, 2) if vn else v
        return reference_forward(q, k, v_ref, lo, q.shape[-1] ** -0.5)

    def vjp(
        primals: tuple[mx.array, ...],
        cotangents: tuple[mx.array, ...],
        outputs: tuple[mx.array, ...],
    ) -> tuple[mx.array, ...]:
        q, k, v, lo, qend = primals
        o, lse = outputs
        if kernels_apply(q, k):
            dq, dk, dv = _bwd(q, k, v, Bounds(lo, qend), lse, o, cotangents[0], vn)
        else:
            v_ref = mx.swapaxes(v, 1, 2) if vn else v
            dq, dk, dv = reference_backward(
                q, k, v_ref, lo, q.shape[-1] ** -0.5, lse, o, cotangents[0]
            )
            if vn:
                dv = mx.swapaxes(dv, 1, 2)
        return dq, dk, dv, mx.zeros_like(lo), mx.zeros_like(qend)

    fn = cast(_Custom, mx.custom_function(cast(_Fwd, fwd)))
    fn.vjp(vjp)
    return fn


_core = _make_attn_core(0)
_core_vn = _make_attn_core(1)


def attend(q: mx.array, k: mx.array, v: mx.array, b: Bounds, *, native_v: bool = False) -> mx.array:
    """Masked attention o [B, T, H, D] under `b`, differentiable in q, k and v.

    When `native_v` is True, `v` is `[B, T, KV, D]` directly (avoiding transpose + copy).
    """
    fn = _core_vn if native_v else _core
    return fn(mx.contiguous(q), mx.contiguous(k), mx.contiguous(v), b.lo, b.qend)[0]


# ---------------------------------------------------------------- Fused Softcap + Masked CE


def softcap_ce_applies(z: mx.array) -> bool:
    """Whether `softcap_ce` runs the streaming Metal kernel (GPU BF16 non-empty input)."""
    return mx.default_device() == mx.gpu and z.dtype == mx.bfloat16 and z.size > 0


def _ce_core_fwd(
    z: mx.array, targets: mx.array, weights: mx.array, masked: mx.array, fparams: mx.array
) -> tuple[mx.array, mx.array]:
    N, V = z.shape
    loss_row, lse = _kernel("ce_fwd")(
        inputs=[z, targets, weights, masked, fparams],
        template=[("V", V), ("NT", CE_THREADS)],
        grid=(N * CE_THREADS, 1, 1),
        threadgroup=(CE_THREADS, 1, 1),
        output_shapes=[(N,), (N,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return mx.sum(loss_row), lse


def _ce_core_vjp(
    primals: tuple[mx.array, ...], cotangents: tuple[mx.array, ...], outputs: tuple[mx.array, ...]
) -> tuple[mx.array, ...]:
    z, targets, weights, masked, fparams = primals
    _, lse = outputs
    N, V = z.shape
    cot = mx.reshape(cotangents[0].astype(mx.float32), (1,))
    (dz,) = _kernel("ce_bwd")(
        inputs=[z, targets, weights, masked, lse, cot, fparams],
        template=[("V", V), ("NT", CE_THREADS)],
        grid=(N * CE_THREADS, 1, 1),
        threadgroup=(CE_THREADS, 1, 1),
        output_shapes=[(N, V)],
        output_dtypes=[z.dtype],
    )
    return (
        dz,
        mx.zeros_like(targets),
        mx.zeros_like(weights),
        mx.zeros_like(masked),
        mx.zeros_like(fparams),
    )


_ce_core = cast(_Custom, mx.custom_function(cast(_Fwd, _ce_core_fwd)))
_ce_core.vjp(_ce_core_vjp)


def softcap_ce(
    z_bf16: mx.array,
    targets: mx.array,
    weights: mx.array,
    masked: mx.array,
    m_logit: float,
    logit_cap: float | None,
    z_loss: float,
) -> mx.array:
    """Streaming GPU token-sum loss `Σ w·(nll + z_loss·lse²)` on raw BF16 `h @ Eᵀ` `[..., V]`."""
    V = z_bf16.shape[-1]
    N = z_bf16.size // V
    z2 = mx.contiguous(mx.reshape(z_bf16, (N, V)))
    t1 = mx.contiguous(mx.reshape(targets.astype(mx.int32), (N,)))
    w1 = mx.contiguous(mx.reshape(weights.astype(mx.float32), (N,)))
    m1 = mx.contiguous(masked.astype(mx.bool_))
    fp = mx.array([m_logit, 0.0 if logit_cap is None else logit_cap, z_loss], dtype=mx.float32)
    return _ce_core(z2, t1, w1, m1, fp)[0]


# ---------------------------------------------------------------- Fused Table Row-Adam & CSR Sum


def table_f2_stochastic_step(
    r_in: mx.array,
    v_in: mx.array,
    stamp_in: mx.array,
    count_in: mx.array,
    g: mx.array,
    rand: mx.array,
    *,
    e: int,
    per_row: bool,
    beta2: float,
    eps: float,
    step_size: float,
    rate: float,
    decay: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused Metal F2 row-Adam + `sr_bf16` update on `[U, W]` rows."""
    U, W = r_in.shape
    if U == 0:
        return r_in, v_in, stamp_in, count_in, mx.array(0.0, mx.float32)
    iparams = mx.array([e, 1 if per_row else 0, U], dtype=mx.int32)
    fparams = mx.array([beta2, 1.0 - beta2, eps, step_size, rate, decay], dtype=mx.float32)
    c_in = mx.contiguous(count_in) if per_row else mx.zeros((1,), mx.int32)
    c_shape = (U,) if per_row else (1,)
    ntg = (U + 3) // 4
    r_out, v_out, stamp_out, count_out, mean_sq = _kernel("table_adam_sr")(
        inputs=[
            mx.contiguous(r_in),
            mx.contiguous(v_in),
            mx.contiguous(stamp_in),
            c_in,
            mx.contiguous(g),
            mx.contiguous(rand),
            iparams,
            fparams,
        ],
        template=[("W", W)],
        grid=(ntg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(U, W), (U,), (U,), c_shape, (U,)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.int32, mx.int32, mx.float32],
    )
    return r_out, v_out, stamp_out, count_out, mx.sum(mean_sq)


def csr_row_sum(all_g: mx.array, offsets: mx.array, order: mx.array) -> mx.array:
    """Deterministic CSR gather-sum of `all_g [N_tot, W]` into `[U, W]` FP32."""
    U = offsets.shape[0] - 1
    W = all_g.shape[1]
    if U <= 0:
        return mx.zeros((0, W), mx.float32)
    ntg = (U + 3) // 4
    n_rows = mx.array([U], dtype=mx.int32)
    (out,) = _kernel("csr_sum")(
        inputs=[mx.contiguous(all_g), mx.contiguous(offsets), mx.contiguous(order), n_rows],
        template=[("W", W)],
        grid=(ntg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(U, W)],
        output_dtypes=[mx.float32],
    )
    return out
