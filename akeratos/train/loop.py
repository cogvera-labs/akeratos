"""The training loop: the loss, one optimiser step, and the run that repeats them and logs.

    loss = (Σ w·nll + z·Σ w·lse²) / N_valid     # N_valid: the step's targets with weight 1
    step: gradients → skip check → clip → AdamW per group at its peak·s(t) → table update

Step t is the schedule's step and the data position (batches read). A skipped step (non-finite)
still advances t, so it reads its batch and moves the schedule, and the run ends at its token
budget; it moves no optimiser state and no EMA. With `accum` K above 1, one step reads K
batches and takes one optimiser step on their summed gradients, so t counts optimiser steps.
With the table on, the run is given a `Table`, which takes one update event after the dense
update of each step that is not skipped.

A run writes `run.json` (`Run.manifest`) and the log `metrics.jsonl`
(`akeratos/train/saver.py`) into `out`. Any entry point that drives this loop calls
`tf32_off()` (`akeratos/env.py`) before MLX is imported.

Shape legend: B batch, T positions, N = B·T, d width, V vocabulary, C chunk tokens.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, NamedTuple

import mlx.core as mx
import numpy as np
import numpy.typing as npt

from akeratos._compat.mlx_seam import memory
from akeratos.clock import Clock
from akeratos.configs import ModelConfig
from akeratos.configs import describe as describe_model
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.flash import (
    csr_row_sum,
    softcap_ce,
    softcap_ce_applies,
    table_f2_stochastic_step,
)
from akeratos.model import (
    EMBED,
    Params,
    finish_logits,
    head_logits,
    hidden,
    init_params,
    masked_id_mask,
    param_counts,
    residual,
    rms_norm,
    table_term,
)
from akeratos.numerics import record as numerics_record
from akeratos.objective import depth_targets, depth_weights, mtp_loss_sum
from akeratos.rng import run_seeds, seed_hex
from akeratos.table.accum import Accumulator
from akeratos.table.rate import residual_share, table_decay, table_rate
from akeratos.table.table import Table, WorkingSet
from akeratos.train._step import LossFn, Stepper, StepResult
from akeratos.train.optim import (
    DenseOptim,
    Schedule,
    bf16_cast_keys,
    ema_for,
    groups_for,
    schedule_for,
)
from akeratos.train.recipe import OptimConfig, RecipeConfig
from akeratos.train.recipe import describe as describe_recipe
from akeratos.train.saver import Log, StallClock
from akeratos.train.source import Source, StepRows

N_VALID_MAX = 2**24  # FP32 holds every integer up to 2**24 exactly


@functools.lru_cache(maxsize=16)
def _masked_lut(vocab_size: int, masked_ids: tuple[int, ...]) -> npt.NDArray[np.bool_]:
    lut = np.zeros(vocab_size, dtype=np.bool_)
    if masked_ids:
        lut[list(masked_ids)] = True
    return lut


def prepare_targets(
    targets: npt.ArrayLike, lmask: npt.ArrayLike | None, cfg: ModelConfig
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Host guard for one micro-batch's targets [B, T] and loss mask (None reads as all ones)."""
    t = np.asarray(targets, np.int64)
    live = np.ones(t.shape, np.bool_) if lmask is None else np.asarray(lmask) > 0
    if (t[live] < 0).any() or (t[live] >= cfg.vocab_size).any():
        raise DataMismatchError(
            "a target id outside [0, vocab_size): mx.fast.cross_entropy would wrap it"
        )
    safe = np.where(live, t, 0)
    keep = live & ~_masked_lut(cfg.vocab_size, cfg.masked_ids)[safe]
    return np.where(keep, safe, 0).astype(np.int32), keep.astype(np.float32)


def token_ce(z: mx.array, targets: mx.array) -> mx.array:
    """Per-token cross-entropy of FP32 logits z [..., V] at int32 targets [...]."""
    if z.dtype != mx.float32:
        raise TypeError(f"the cross-entropy takes FP32 logits, not {z.dtype}")
    return mx.fast.cross_entropy(mx.contiguous(z), targets)


def _chunk_sum(z: mx.array, targets: mx.array, weights: mx.array, z_loss: float) -> mx.array:
    nll = token_ce(z, targets)
    s = (nll * weights).sum()
    if z_loss:
        lse = nll + mx.take_along_axis(z, targets[..., None], axis=-1)[..., 0]
        s = s + mx.array(z_loss, mx.float32) * (mx.square(lse) * weights).sum()
    return s


def _chunks(
    p: Params,
    cfg: ModelConfig,
    h: mx.array,
    targets: mx.array,
    weights: mx.array,
    fn: Callable[[mx.array, mx.array, mx.array], mx.array],
) -> mx.array:
    """Sum fn(z, targets, weights) over `loss.path`: the whole [B, T, V] logits, or chunks."""
    masked = masked_id_mask(cfg)
    weights = weights.astype(mx.float32)
    if cfg.loss_path == "unchunked":
        return fn(head_logits(p, cfg, h, masked), targets, weights)
    B, T, d = h.shape
    N, C = B * T, cfg.loss_chunk
    hf, tf, wf = mx.reshape(h, (N, d)), mx.reshape(targets, (N,)), mx.reshape(weights, (N,))
    e_cast = p[EMBED].astype(h.dtype)
    total = mx.array(0.0, mx.float32)
    for c0 in range(0, N, C):

        def chunk(
            hc: mx.array,
            E: mx.array,
            tgt: mx.array = tf[c0 : c0 + C],
            w: mx.array = wf[c0 : c0 + C],
        ) -> mx.array:
            return fn(finish_logits(hc @ E.T, cfg, masked), tgt, w)

        total = total + mx.checkpoint(chunk)(hf[c0 : c0 + C], e_cast)
    return total


def loss_sum(
    p: Params, cfg: ModelConfig, h: mx.array, targets: mx.array, weights: mx.array
) -> mx.array:
    """Token-sum loss, FP32, for the final-normed state h [B, T, d], targets and weights [B, T]."""
    if cfg.loss_path == "unchunked" and softcap_ce_applies(h):
        z_raw = h @ p[EMBED].astype(h.dtype).T
        return softcap_ce(
            z_raw, targets, weights, masked_id_mask(cfg), cfg.m_logit(), cfg.logit_cap, cfg.z_loss
        )
    return _chunks(p, cfg, h, targets, weights, lambda z, t, w: _chunk_sum(z, t, w, cfg.z_loss))


class LossTerms(NamedTuple):
    """One micro-batch's FP32 sums: Σ w·nll and Σ w·lse²."""

    ce: mx.array
    lse_sq: mx.array


def _chunk_terms(z: mx.array, targets: mx.array, weights: mx.array) -> mx.array:
    nll = token_ce(z, targets)
    lse = nll + mx.take_along_axis(z, targets[..., None], axis=-1)[..., 0]
    return mx.stack([(nll * weights).sum(), (mx.square(lse) * weights).sum()])


def loss_terms(
    p: Params, cfg: ModelConfig, h: mx.array, targets: mx.array, weights: mx.array
) -> LossTerms:
    """The logged sums of one micro-batch, the unscaled z-term's included whatever `loss.z` is."""
    s = _chunks(p, cfg, h, targets, weights, _chunk_terms)
    return LossTerms(s[0], s[1])


def n_valid(weights: Iterable[npt.ArrayLike]) -> tuple[int, mx.array]:
    """The step's global valid-target count from every micro-batch's host weights."""
    count = sum(int(np.count_nonzero(np.asarray(w) > 0)) for w in weights)
    if not 1 <= count <= N_VALID_MAX:
        raise DataMismatchError(f"N_valid {count}: a step needs 1 to {N_VALID_MAX} valid targets")
    return count, mx.array(count, mx.float32)


def loss_metrics(terms: Sequence[LossTerms], count: int, z_loss: float) -> dict[str, float | int]:
    """The step's loss metrics from its micro-batches' sums and the global count."""
    n = mx.array(count, mx.float32)
    zero = mx.array(0.0, mx.float32)
    ce = sum((t.ce / n for t in terms), zero)
    zu = sum((t.lse_sq / n for t in terms), zero)
    return {
        "train/ce_loss": float(ce),
        "train/z_loss": float(mx.array(z_loss, mx.float32) * zu),
        "train/z_loss_unscaled": float(zu),
        "train/n_valid_tokens": count,
    }


TableLossFn = Callable[..., tuple[mx.array, mx.array]]  # (loss, rho)
MTP_RANK = 3


def make_loss_fn(cfg: ModelConfig, dtype: mx.Dtype) -> LossFn:
    """The mean loss of the dense weights over one batch, computed in `dtype`."""

    def loss_fn(
        params: Params,
        ids: mx.array,
        segment_ids: mx.array,
        targets: mx.array,
        weights: mx.array,
        n_valid: mx.array,
        depth_w: mx.array,
    ) -> mx.array:
        h = hidden(params, cfg, ids, segment_ids, dtype)
        if targets.ndim == MTP_RANK:
            total = mtp_loss_sum(params, cfg, h, targets, weights, depth_w)
        else:
            total = loss_sum(params, cfg, h, targets, weights)
        return total / n_valid

    return loss_fn


def _prepare_with_count(
    batch: StepRows, cfg: ModelConfig, depth_w: tuple[float, ...] | None = None
) -> tuple[tuple[mx.array, ...], float]:
    if batch.ids.min() < 0 or batch.ids.max() >= cfg.vocab_size:
        raise ValueError("an input id outside [0, vocab_size)")
    tg, w = prepare_targets(batch.targets, batch.lmask, cfg)
    valid = float(w.sum())
    nv = mx.array(valid, mx.float32)
    dw = mx.array(np.zeros(0, np.float32))
    if depth_w is not None:
        tg, w = depth_targets(batch.targets, w, k=len(depth_w))
        dw = mx.array(np.asarray(depth_w, np.float32))
    args = (
        mx.array(batch.ids),
        mx.array(batch.segment_ids),
        mx.array(tg),
        mx.array(w),
        nv,
        dw,
    )
    return args, valid


def prepare(
    batch: StepRows, cfg: ModelConfig, depth_w: tuple[float, ...] | None = None
) -> tuple[mx.array, ...]:
    """The step's arguments after the weights: ids, segment ids, targets, weights, N_valid, depth_w."""
    return _prepare_with_count(batch, cfg, depth_w)[0]


def make_table_loss_fn(cfg: ModelConfig, dtype: mx.Dtype) -> TableLossFn:
    """Table mode: `loss_fn(params, W, idx, *batch)` returns (the mean loss, the share rho)."""

    def loss_fn(
        params: Params,
        W: mx.array,
        idx: mx.array,
        ids: mx.array,
        segment_ids: mx.array,
        targets: mx.array,
        weights: mx.array,
        n_valid: mx.array,
        depth_w: mx.array,
    ) -> tuple[mx.array, mx.array]:
        t = table_term(W, idx, cfg.d_model, dtype)
        x = residual(params, cfg, ids, segment_ids, dtype, t)
        h = rms_norm(x, params["final_norm.weight"], cfg.rms_norm_eps)
        if targets.ndim == MTP_RANK:
            total = mtp_loss_sum(params, cfg, h, targets, weights, depth_w)
        else:
            total = loss_sum(params, cfg, h, targets, weights)
        rho = residual_share(
            mx.stop_gradient(params["tl"]), mx.stop_gradient(t), mx.stop_gradient(x)
        )
        return total / n_valid, rho

    return loss_fn


N_VALID = 4  # the place of N_valid in `prepare`'s arguments
DTYPES = {"bfloat16": mx.bfloat16, "float32": mx.float32}


def _check(cfg: ModelConfig, r: RecipeConfig, compute_dtype: str, table: Table | None) -> None:
    errs: list[str] = []
    if cfg.table != (table is not None):
        errs.append("the model's table term and the run's table must be on together")
    if table is not None and table.cfg.width != cfg.d_model:
        errs.append(f"table.width {table.cfg.width} is not the model's d {cfg.d_model}")
    if cfg.param_kind != r.param_kind:
        errs.append(
            f"param.kind is {cfg.param_kind!r} in the model, {r.param_kind!r} in the recipe"
        )
    if compute_dtype not in DTYPES:
        errs.append(f"compute dtype {compute_dtype!r}; one of {sorted(DTYPES)}")
    if errs:
        raise ConfigError("; ".join(errs))


class Run:
    """One training run of the dense model on `source`, writing to `out`."""

    _table_frozen: bool = False

    def __init__(
        self,
        cfg: ModelConfig,
        o: OptimConfig,
        r: RecipeConfig,
        source: Source,
        out: str | Path,
        *,
        seed: int = 0,
        init_seed: int | None = None,
        data_seed: int | None = None,
        compute_dtype: str = "bfloat16",
        compile: bool = True,
        mtp: bool = False,
        accum: int = 1,
        meta: Mapping[str, Any] | None = None,
        table: Table | None = None,
        schedule: Schedule | None = None,
        clock: Clock | None = None,
        init_weights: Params | None = None,
    ) -> None:
        if clock is None:
            raise TypeError("Run needs a clock: the entry point passes clock.SystemClock()")
        _check(cfg, r, compute_dtype, table)
        if accum < 1:
            raise ConfigError(f"accumulation {accum}: at least 1 micro-batch per step")
        self.accum = accum
        self.meta = dict(meta or {})
        self.clock = clock
        self.cfg, self.o, self.r = cfg.validate(), o.validate(), r.validate()
        self.source, self.out = source, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.seeds = run_seeds(seed, init_seed, data_seed)
        self.compute_dtype, self.mtp = compute_dtype, mtp
        self.stopping = False
        params = (
            dict(init_weights)
            if init_weights is not None
            else init_params(cfg, self.seeds["init_seed"])
        )
        opt = DenseOptim(params, groups_for(params), cfg.d_model, o, r)
        self.sched = schedule_for(r, o) if schedule is None else schedule.validate()
        self.table = table
        self.acc: Accumulator | None = None
        if table is None:
            loss_fn = make_loss_fn(cfg, DTYPES[compute_dtype])
        else:
            loss_fn = make_table_loss_fn(cfg, DTYPES[compute_dtype])
            if not self._table_frozen:
                if table.f2_updater is None:
                    table.f2_updater = table_f2_stochastic_step
                self.acc = Accumulator(table.cfg.row_width(), table.rps, csr_sum=csr_row_sum)
        cast_keys = bf16_cast_keys(params, compute_dtype, accum)
        self.ema = ema_for(params, params, o, r)
        self.stepper = Stepper(
            loss_fn,
            params,
            opt,
            o.clip,
            compile=compile,
            table=table is not None,
            table_grad=not self._table_frozen,
            cast_keys=cast_keys,
            ema=self.ema,
        )
        self.log = Log(self.out / "metrics.jsonl")
        self.stall_clock = StallClock(clock.boot_ns)

    @property
    def step_no(self) -> int:
        """The next step's index: steps run so far, skipped ones included."""
        return self.stepper.step_no

    def config(self) -> dict[str, Any]:
        """The configs and run settings, as JSON-ready dicts."""
        return {
            "model": asdict(self.cfg),
            "optim": asdict(self.o),
            "recipe": asdict(self.r),
            **{name: seed_hex(value) for name, value in self.seeds.items()},
            "compute_dtype": self.compute_dtype,
            "mtp": self.mtp,
            "accum": self.accum,
            "table": None if self.table is None else asdict(self.table.cfg),
        }

    def manifest(self) -> dict[str, Any]:
        """Write and return `run.json`."""
        man = {
            "config": self.config(),
            "switches": describe_model(self.cfg) + describe_recipe(self.o, self.r),
            "schedule": asdict(self.sched),
            "beta2": self.o.beta2(),
            "peaks": self.stepper.opt.peak,
            "params": param_counts(self.cfg),
            "numerics": numerics_record(),
            "source": self.source.state(),
            **self.meta,
        }
        (self.out / "run.json").write_text(json.dumps(man, indent=1))
        return man

    def depth_weights(self, t: int) -> tuple[float, ...] | None:
        """Step t's multi-token weights, or None for next-token alone, as in the whole cool-down."""
        if not self.mtp or t >= self.sched.decay_start():
            return None
        return depth_weights(t / self.sched.steps)

    def write_table(self, path: Path) -> object:
        """Write the run's table into a checkpoint's `table/` directory."""
        if self.table is None:
            raise ValueError("run has no table")
        return self.table.write(path, sync=False)

    def step(self) -> dict[str, Any]:
        """Run one step and return its log line."""
        t = self.step_no
        batches = [self.source.next() for _ in range(self.accum)]
        size = sum(b.ids.size for b in batches)
        if size != self.o.tokens_per_update:
            msg = f"a step of {size} tokens; batch.tokens_per_update is {self.o.tokens_per_update}"
            raise ConfigError(msg)
        dw = self.depth_weights(t)
        prep = [_prepare_with_count(b, self.cfg, dw) for b in batches]
        micro = [m for m, _ in prep]
        s = self.sched(t)
        t0 = self.clock.monotonic_ns()
        if self.accum > 1:
            total_valid = mx.array(sum(v for _, v in prep), mx.float32)
            micro = [(*m[:N_VALID], total_valid, *m[N_VALID + 1 :]) for m in micro]
        table_log: dict[str, Any] | None = None
        if self.table is not None:
            res, table_log = self._table_step(self.table, self.acc, t, s, batches, micro)
        elif self.accum == 1:
            res = self.stepper.step(*micro[0], s=s)
        else:
            res = self.stepper.step(s=s, micro=micro)
        dt = (self.clock.monotonic_ns() - t0) / 1e9
        ids: npt.NDArray[np.int32] | list[npt.NDArray[np.int32]] = (
            batches[0].ids if self.accum == 1 else [b.ids for b in batches]
        )
        return self.log.record(
            res,
            s,
            self.stepper.opt.peak,
            self.o.tokens_per_update,
            ids,
            dt,
            memory(),
            stall=self.stall_clock.stall(),
            table=table_log,
        )

    def _table_step(
        self,
        table: Table,
        acc: Accumulator | None,
        t: int,
        s: float,
        batches: list[StepRows],
        micro: list[tuple[mx.array, ...]],
    ) -> tuple[StepResult, dict[str, Any]]:
        """A table-on step: a gather per micro-batch, g_w summed, one event after the dense update."""
        if acc is None:
            raise ValueError("table accumulator is missing")
        live: dict[int, WorkingSet] = {}

        def build(i: int) -> Callable[[], tuple[mx.array, ...]]:
            def batch() -> tuple[mx.array, ...]:
                live[i] = ws = table.gather(
                    table.keys(batches[i].ids, trusted=True), evaluated=False
                )
                return (ws.W, ws.idx, *micro[i])

            return batch

        def on_grad(i: int, g_w: mx.array) -> None:
            acc.add(g_w, live.pop(i))

        emb_peak = self.stepper.opt.peak["embed"]
        rate = table_rate(table.cfg, emb_peak * s, emb_peak, after_warmup=t >= self.sched.warmup)
        decay = table_decay(table.cfg, rate, emb_peak)
        rows = 0
        res_norms: dict[str, float] = {}

        def update() -> None:
            nonlocal rows
            rows = acc.rows()
            g_w, plan = acc.take()
            table.update(g_w, plan, rate, decay, t)
            res_norms["table"] = table.last_grad_sq**0.5

        res = self.stepper.step(
            s=s,
            table_micro=[build(i) for i in range(len(micro))],
            on_table_grad=on_grad,
            table_update=update,
        )
        res.norms.update(res_norms)
        if res.skipped:
            acc.clear()
        return res, {
            "rate": rate,
            "decay": decay,
            "event": table.event,
            "rows": rows,
            "rho": res.aux,
        }

    def stop(self) -> None:
        """Ask `train` to stop after the step in flight; safe to call from a signal handler."""
        self.stopping = True

    def train(
        self,
        until: int | None = None,
        on_step: Callable[[Run, dict[str, Any]], None] | None = None,
    ) -> int:
        """Run to step `until` (default: the schedule's end), or until `stop`; returns the step reached."""
        until = self.sched.steps if until is None else min(until, self.sched.steps)
        self.manifest()
        self.stall_clock.mark()
        while self.step_no < until and not self.stopping:
            rec = self.step()
            if on_step is not None:
                on_step(self, rec)
        return self.step_no
