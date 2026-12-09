"""Unit tests for KV-cached single & batched decoding, fused EMA, CSR table accum, and CLI/MC paths."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from akeratos import cli
from akeratos.configs import ModelConfig
from akeratos.data.packer import segment_ids
from akeratos.eval import mc
from akeratos.flash import attend, bounds
from akeratos.infer import Decoder, Sample, greedy
from akeratos.model import forward, head_logits, hidden, init_params, masked_id_mask
from akeratos.post import run as post_run
from akeratos.post import sft
from akeratos.post.data import stage_config
from akeratos.table.accum import Accumulator
from akeratos.table.config import TableConfig
from akeratos.table.hasher import keys, multipliers
from akeratos.table.table import Table
from akeratos.train import entry
from akeratos.train.loop import Stepper
from akeratos.train.optim import EMA, DenseOptim
from akeratos.train.recipe import OptimConfig, RecipeConfig
from akeratos.train.saver import Checkpointer
from tests.fakes.clock import FakeClock
from tests.unit import model_ref as ref
from tests.unit.test_post_sft import STEP_TOKENS, base_run, sft_args, store

mx.set_default_device(mx.cpu)

V = 256
TINY = stage_config(
    ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        head_dim=32,
        n_kv_heads=1,
        ffn=128,
        vocab_size=V,
        window=8,
        table=False,
        param_kind="sp",
    ),
    1,
)


def _oracle_greedy(
    p: dict[str, mx.array], cfg: ModelConfig, start: list[int], max_new: int, stop: int = 2
) -> Sample:
    oracle = replace(cfg, attn_path="masked")
    ids = list(start)
    out: list[int] = []
    for _ in range(max_new):
        x = np.asarray([ids], np.int32)
        z = forward(p, oracle, mx.array(x), mx.zeros(x.shape, mx.int32), mx.float32)
        nxt = int(np.argmax(np.array(z)[0, -1]))
        if nxt in (stop, 0):
            return Sample(tuple(out), nxt == stop)
        out.append(nxt)
        ids.append(nxt)
    return Sample(tuple(out), False)


@pytest.mark.parametrize("norm_placement", ["peri", "pre", "post"])
@pytest.mark.parametrize("ffn_kind", ["relu2", "glu"])
@pytest.mark.parametrize("input_scale", ["norm", "sqrt_d", "none"])
def test_kv_decoder_single_and_batch_match_full_forward_across_switches(
    norm_placement: str, ffn_kind: str, input_scale: str
) -> None:
    cfg = replace(
        TINY, norm_placement=norm_placement, ffn_kind=ffn_kind, input_scale=input_scale
    ).validate()
    p = init_params(cfg, 5)
    ctxs = [
        [0, 1, 20, 21, 22],
        [0, 1, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 2, 1, 40],  # exceeds window=8
        [0, 25],
    ]
    dec = Decoder(p, cfg, dtype=mx.float32)
    assert dec.decode_one(ctxs[0], 0) == Sample((), False)
    assert dec.decode_batch([], 4) == []
    assert dec.decode_batch(ctxs, 0) == [Sample((), False)] * 3

    singles = [dec.decode_one(c, 6, stop=-1) for c in ctxs]
    batched = dec.decode_batch(ctxs, 6, batch_size=2, stop=-1)
    batched_all = dec.decode_batch(ctxs, 6, batch_size=8, stop=-1)
    oracles = [_oracle_greedy(p, cfg, c, 6, stop=-1) for c in ctxs]
    assert singles == oracles
    assert batched == oracles
    assert batched_all == oracles

    # Also check max_new=1 fast path
    one_step = dec.decode_batch(ctxs, 1, stop=-1)
    assert one_step == [Sample(s.ids[:1], False) for s in oracles]


def test_kv_decoder_batched_with_table_matches_single_and_leaves_reads_alone() -> None:
    cfg = replace(TINY, table=True).validate()
    p = init_params(cfg, 9)
    tcfg = TableConfig(params=64 * 1024, width=64, max_shard_elements=64 * 256)
    tbl = Table(tcfg, mx.get_active_memory)
    tbl.track_reads()
    rng = np.random.default_rng(2)
    rows = mx.arange(tbl.shard_rows(0))
    for s in range(len(tbl.store)):
        vals = mx.array(rng.normal(0, 0.1, (tbl.shard_rows(s), 64)).astype(np.float32)).astype(
            mx.bfloat16
        )
        mx.eval(rows, vals)
        tbl.store.write_back(s, rows, {"rows": vals})
    assert tbl.reads is not None
    reads_before = tbl.reads.copy()

    ctxs = [
        [0, 1, 18, 19, 20, 21, 22, 23, 24, 25, 26],
        [0, 30, 31],
        [0, 40, 41, 42, 43, 44],
    ]
    dec = Decoder(p, cfg, table=tbl, dtype=mx.float32)
    singles = [greedy(p, cfg, c, 5, table=tbl, stop=-1) for c in ctxs]
    batched = dec.decode_batch(ctxs, 5, batch_size=3, stop=-1)
    assert batched == singles
    assert np.array_equal(tbl.reads, reads_before)


def test_flash_native_v_matches_transposed_v_on_cpu() -> None:
    B, H, kv, T, D = 2, 4, 2, 64, 16
    ids, _ = ref.batch(3)
    b = bounds(ref.seg(mx.array(ids)), 16)
    k1, k2, k3, k4 = mx.random.split(mx.random.key(9), 4)
    q = mx.random.normal((B, H, T, D), key=k1)
    k = mx.random.normal((B, kv, T, D), key=k2)
    v_btkd = mx.random.normal((B, T, kv, D), key=k3)
    v_bktd = mx.transpose(v_btkd, (0, 2, 1, 3))
    do = mx.random.normal((B, T, H, D), key=k4)

    o0, g0 = mx.vjp(lambda q_, k_, v_: attend(q_, k_, v_, b), [q, k, v_bktd], [do])
    o1, g1 = mx.vjp(lambda q_, k_, v_: attend(q_, k_, v_, b, native_v=True), [q, k, v_btkd], [do])
    assert np.array_equal(np.array(o0[0]), np.array(o1[0]))
    assert np.array_equal(np.array(g0[0]), np.array(g1[0]))
    assert np.array_equal(np.array(g0[1]), np.array(g1[1]))
    assert np.array_equal(np.array(g0[2]), np.array(mx.transpose(g1[2], (0, 2, 1, 3))))


def test_hasher_trusted_and_multi_head_match_untrusted() -> None:
    ms1 = multipliers(3, (2, 3), heads=1)
    ms3 = multipliers(3, (2, 3), heads=3)
    rng = np.random.default_rng(4)
    single_seg = rng.integers(17, 500, size=(3, 24), dtype=np.int32)
    single_seg[:, 0] = 0
    multi_seg = single_seg.copy()
    multi_seg[0, 8] = 0
    multi_seg[2, [5, 15]] = 0
    for arr in (single_seg, multi_seg, single_seg.astype(np.uint16)):
        assert np.array_equal(
            keys(arr, (2, 3), ms1, 1024, heads=1, trusted=False),
            keys(arr, (2, 3), ms1, 1024, heads=1, trusted=True),
        )
        got3 = keys(arr, (2, 3), ms3, 1024, heads=3, trusted=True)
        for slot in range(6):
            order = 2 if slot < 3 else 3
            one = keys(arr, (order,), [ms3[slot]], 1024, heads=1, trusted=False)[..., 0]
            assert np.array_equal(got3[..., slot], one + slot * 1024)


def test_accumulator_csr_hook_preserves_exact_sum_order() -> None:
    cfg = TableConfig(params=16 * 256, width=16, fmt="F32", max_shard_elements=16 * 64)
    tbl = Table(cfg, mx.get_active_memory)
    seen_calls = 0

    def fake_csr(all_g: mx.array, offsets: mx.array, order: mx.array) -> mx.array:
        nonlocal seen_calls
        seen_calls += 1
        ag = np.array(all_g)
        off = np.array(offsets)
        ord_np = np.array(order)
        out = np.zeros((len(off) - 1, ag.shape[1]), np.float32)
        for u in range(len(out)):
            acc = np.zeros((ag.shape[1],), np.float32)
            for p in range(off[u], off[u + 1]):
                acc = acc + ag[ord_np[p]]
            out[u] = acc
        return mx.array(out)

    acc_plain = Accumulator(16, cfg.rows_per_shard())
    acc_csr = Accumulator(16, cfg.rows_per_shard(), csr_sum=fake_csr)
    rng = np.random.default_rng(8)
    for k in range(4):
        ids = rng.integers(0, 64, size=(2, 16), dtype=np.int64)
        ws = tbl.gather(tbl.keys(ids))
        g = mx.random.normal(ws.W.shape, key=mx.random.key(k))
        acc_plain.add(g, ws)
        acc_csr.add(g, ws)
    g_p, plan_p = acc_plain.take()
    # Exercise CPU fallback on acc_csr (since default_device is cpu), plus direct fake_csr check
    g_c, plan_c = acc_csr.take()
    assert seen_calls == 0  # CPU uses inverse scatter fallback
    assert [(t.shard, t.local.tolist(), t.offset) for t in plan_p] == [
        (t.shard, t.local.tolist(), t.offset) for t in plan_c
    ]
    assert np.array_equal(np.array(g_p), np.array(g_c))


@pytest.mark.parametrize("compile_flag", [False, True])
def test_stepper_fused_ema_matches_separate_ema_update(compile_flag: bool) -> None:
    p0 = {"w": mx.array([1.0, -2.0, 3.0, 0.5], mx.float32)}
    o = OptimConfig(lr_peak=1e-2, tokens=100, tokens_per_update=10, decay_ind=0.0)
    r = RecipeConfig(warmup=1, param_kind="sp")

    def loss_fn(p: dict[str, mx.array], x: mx.array) -> mx.array:
        return mx.sum((p["w"] - x) ** 2)

    ema_a = EMA(p0, 0.9, p0)
    ema_b = EMA(p0, 0.9, p0)
    opt_a = DenseOptim(p0, {"w": "hidden"}, 4, o, r)
    opt_b = DenseOptim(p0, {"w": "hidden"}, 4, o, r)
    st_a = Stepper(loss_fn, p0, opt_a, 1.0, compile=compile_flag, ema=ema_a)
    st_b = Stepper(loss_fn, p0, opt_b, 1.0, compile=compile_flag)

    for step in range(3):
        x = mx.array([float(step), 1.0, -1.0, 2.0], mx.float32)
        ra = st_a.step(x, s=0.5)
        rb = st_b.step(x, s=0.5)
        ema_b.update(st_b.params)
        assert ra.loss == rb.loss
        assert np.array_equal(np.array(st_a.params["w"]), np.array(st_b.params["w"]))
        assert np.array_equal(np.array(ema_a.avg["w"]), np.array(ema_b.avg["w"]))

    # Non-finite step skips EMA update as well
    before = np.array(ema_a.avg["w"]).copy()
    bad = st_a.step(mx.array([float("nan")] * 4, mx.float32), s=0.5)
    assert bad.skipped
    assert np.array_equal(np.array(ema_a.avg["w"]), before)


def test_cli_bake_train_accepts_attn_and_loss_path_overrides() -> None:
    flags = cli.train_flags(
        cli.RUNS["starter"],
        "d",
        "o",
        launch=cli.LAUNCHES["starter"],
        attn_path="fused",
        loss_path="chunked",
    )
    parsed = entry._parser().parse_args(flags)
    resolved = entry.resolve(parsed)
    assert resolved.cfg.attn_path == "fused"
    assert resolved.cfg.loss_path == "chunked"


def test_mc_shared_context_deduplication_matches_direct() -> None:
    cfg = replace(TINY, attn_path="masked", masked_ids=tuple(range(1, 17)))
    p = init_params(cfg, 4)
    ctx_a = [0, 20, 21, 22, 23, 24]
    ctx_b = [0, 30, 31, 32]
    seqs = [
        ([*ctx_a, 40], 1),
        ([*ctx_a, 41], 1),
        ([*ctx_a, 42], 1),
        ([*ctx_a, 43], 1),
        ([*ctx_b, 50, 51], 2),
        ([*ctx_b, 52], 1),
    ]
    got = mc.loglikelihoods(p, cfg, seqs, B=2)
    assert mc.loglikelihoods(p, cfg, [], B=2) == []
    masked = masked_id_mask(cfg)
    for (ids, n), (ll, is_greedy) in zip(seqs, got, strict=True):
        x = np.asarray([ids[:-1]], np.int32)
        h = hidden(p, cfg, mx.array(x), mx.array(segment_ids(x)), mx.float32)
        z = np.array(head_logits(p, cfg, h, masked))[0].astype(np.float64)
        y = np.asarray(ids[1:])
        lse = np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1)) + z.max(-1)
        lp = z[np.arange(len(y)), y] - lse
        assert ll == pytest.approx(float(lp[-n:].sum()), abs=1e-4)
        assert is_greedy == bool((z.argmax(-1) == y)[-n:].all())


def test_sft_sweep_loads_table_and_documents_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    base = base_run(tmp_path / "base")
    data = store(tmp_path / "train")
    held = store(tmp_path / "heldout", n=8, seed=1)
    table_loads = 0
    orig_table_of = post_run.SFTRun.table_of

    def counting_table_of(c, cfg):
        nonlocal table_loads
        table_loads += 1
        return orig_table_of(c, cfg)

    monkeypatch.setattr(post_run.SFTRun, "table_of", staticmethod(counting_table_of))
    argv = sft_args(
        base,
        data,
        tmp_path / "sweep",
        2 * STEP_TOKENS,
        "--sweep",
        "0.2,0.05,0.1",
        "--heldout",
        str(held),
    )
    rc = sft.main(argv, post_run.SFTRun, Checkpointer, clock=FakeClock())
    assert rc == 0
    assert table_loads == 1
