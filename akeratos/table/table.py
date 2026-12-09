"""The n-gram table: its rows, the per-step working set, the sparse row update and saving.

Shape legend: k orders, h heads, R rows, w the table width (the model's d); a row holds w/h
numbers. The rows are zero at the start, and (order, head) slot j owns rows [j·R/(k·h),
(j+1)·R/(k·h)). Shards are contiguous row ranges of at most `max_shard_elements` (2²⁹ by
default: 17 shards for 9.0B numbers at w 256). A step reads its rows as a working set W, an
argument of the step and never a parameter, so its gradient is W-shaped, never table-shaped.

The update is a replay row-Adam (β₁ 0, β₂ 0.95 per event, ε 1e-10), per touched row j at
event e:
    v_j ← v_j·β₂^(e - 1 - stamp_j);  v_j ← β₂·v_j + (1 - β₂)·mean(g_j²);  stamp_j ← e
    u_j ← g_j/(√v_j + ε)·η·√(1 - β₂^e)
    u_j ← u_j + [u_j·r_j > 0]·r_j·decay
    r_j ← round(r_j - u_j)
This equals dense Adam (β₁ 0, row-wise v) over every row at every event. Under `table.bias`
per_row the correction is √(1 - β₂^n_j) instead, with n_j the row's own event count.
"""

import functools
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import mlx.core as mx
import numpy as np
import numpy.typing as npt

from akeratos._compat.mlx_seam import compile_shapeless, evaluate
from akeratos.errors import AkeratosError, ConfigError
from akeratos.rng import derive
from akeratos.table.config import TableConfig
from akeratos.table.hasher import keys, multipliers
from akeratos.table.shards import (
    SCHEMA,
    MemoryCounter,
    ShardStore,
    decode,
    encode,
    fsync,
    round_key,
    row_fields,
    sr_bf16,
    zeros,
)

READS = "reads.npy"  # the per-row read counts beside a table's shards


class F2StochasticUpdater(Protocol):
    """Fused Metal F2 stochastic row-Adam updater injected from `akeratos.flash`."""

    def __call__(
        self,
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
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]: ...


_UpdateFn = Callable[
    [
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
    ],
    tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array],
]


def _update_rand(
    fmt: str,
    stochastic: bool,
    shape: tuple[int, int],
    seed: int,
    step: int,
    shard: int,
    zero_f: mx.array,
) -> mx.array:
    if fmt == "F1":
        return mx.random.uniform(shape=shape, key=round_key(seed, step, shard))
    if fmt == "F2" and stochastic:
        return mx.random.randint(
            0, 1 << 16, shape, dtype=mx.uint32, key=round_key(seed, step, shard)
        )
    return zero_f


@functools.lru_cache(maxsize=16)
def _update_kernel(
    fmt: str, stochastic: bool, per_row: bool, has_decay: bool, beta2: float, eps: float
) -> _UpdateFn:
    def step(
        r_raw: mx.array,
        scale_in: mx.array,
        v_in: mx.array,
        stamp_in: mx.array,
        count_in: mx.array,
        g: mx.array,
        rand: mx.array,
        e_arr: mx.array,
        step_size: mx.array,
        rate: mx.array,
        decay: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        b2 = mx.array(beta2, mx.float32)
        r = (
            r_raw.astype(mx.float32) * scale_in[:, None]
            if fmt == "F1"
            else r_raw.astype(mx.float32)
        )
        missed = (e_arr - 1 - stamp_in).astype(mx.float32)
        mean_sq = mx.mean(g * g, axis=1)
        v_new = v_in * mx.power(b2, missed) * b2 + (1.0 - beta2) * mean_sq
        n_new = count_in + 1 if per_row else count_in
        size = (
            rate * mx.sqrt(1.0 - mx.power(b2, n_new.astype(mx.float32)))[:, None]
            if per_row
            else step_size
        )
        u = g / (mx.sqrt(v_new)[:, None] + eps) * size
        if has_decay:
            u = u + mx.where(u * r > 0, r * decay, 0.0)
        r_next = r - u
        stamp_new = mx.zeros_like(stamp_in) + e_arr
        if fmt == "F2" and stochastic:
            return r_next, scale_in, v_new, stamp_new, n_new, mx.sum(mean_sq)
        enc = encode(r_next, fmt, stochastic, e_arr, rand)
        return enc["rows"], enc.get("scale", scale_in), v_new, stamp_new, n_new, mx.sum(mean_sq)

    return compile_shapeless(step)


def hex64(x: int) -> str:
    """A 64-bit value spelled `0x` and 16 lower-case hex digits."""
    return f"0x{x:016x}"


@dataclass(frozen=True)
class Touch:
    """The rows of one shard in a working set: local row ids and their first row in W."""

    shard: int
    local: npt.NDArray[np.int32]
    offset: int


@dataclass(frozen=True)
class WorkingSet:
    """One step's rows: W [U_max, w/h] FP32 (evaluated), idx [B, T, k·h] int32, the plan."""

    W: mx.array
    idx: mx.array
    plan: tuple[Touch, ...]

    def touched(self) -> int:
        """Unique rows touched."""
        return sum(len(t.local) for t in self.plan)


class Table:
    """The lookup table. It owns its `ShardStore`, which owns the shards.

    When loading, `store` holds the shards; without one the table allocates zero shards.
    """

    def __init__(
        self,
        cfg: TableConfig,
        active_memory: MemoryCounter,
        store: ShardStore | None = None,
        *,
        f2_updater: F2StochasticUpdater | None = None,
    ) -> None:
        self.cfg = cfg.validate()
        self.rows = cfg.rows()
        self.rps = cfg.rows_per_shard()
        self.mults = multipliers(cfg.seed, cfg.orders, cfg.heads)
        self.event = 0
        self.last_grad_sq = 0.0
        self.reads: npt.NDArray[np.int64] | None = None
        self.f2_updater: F2StochasticUpdater | None = f2_updater
        per_row = cfg.bias == "per_row"
        if store is None:
            shards = [
                zeros(self.shard_rows(s), cfg.row_width(), cfg.fmt, per_row)
                for s in range(cfg.n_shards())
            ]
            store = ShardStore(shards, active_memory)
        if len(store) != cfg.n_shards():
            raise AkeratosError(f"{len(store)} shards for a {cfg.n_shards()}-shard layout")
        self.store = store

    # ---- layout ---------------------------------------------------------------------------
    def shard_rows(self, s: int) -> int:
        """Rows in shard s; the last may be shorter."""
        return min(self.rps, self.rows - s * self.rps)

    def u_max(self, B: int, T: int) -> int:
        """Working-set rows for a B x T batch, the zero pad included."""
        return 1 + B * T * self.cfg.lookups()

    def keys(self, ids: npt.ArrayLike, *, trusted: bool = False) -> npt.NDArray[np.int64]:
        """Global row ids [B, T, k·h] for ids [B, T]."""
        c = self.cfg
        return keys(ids, c.orders, self.mults, c.rows_per_slot(), c.heads, trusted=trusted)

    def track_reads(self) -> None:
        """Count every later `gather`'s lookups per row, from zero (a fresh training run)."""
        self.reads = np.zeros(self.rows, np.int64)

    # ---- working set ----------------------------------------------------------------------
    def gather(self, rows: npt.NDArray[np.int64], *, evaluated: bool = True) -> WorkingSet:
        """The working set of global row ids [B, T, k·h]; adds to `reads` when tracking."""
        B, T, k = rows.shape
        if self.reads is not None:
            uniq, inv, n = np.unique(rows.reshape(-1), return_inverse=True, return_counts=True)
            self.reads[uniq] += n
        else:
            uniq, inv = np.unique(rows.reshape(-1), return_inverse=True)
        idx = (1 + inv).reshape(B, T, k).astype(np.int32)
        edges = np.arange(len(self.store) + 1, dtype=np.int64) * self.rps
        bounds = np.searchsorted(uniq, edges)
        rw = self.cfg.row_width()
        plan: list[Touch] = []
        parts = [mx.zeros((1, rw), mx.float32)]
        off = 1
        for s in range(len(self.store)):
            a, b = int(bounds[s]), int(bounds[s + 1])
            if a == b:
                continue
            local = (uniq[a:b] - s * self.rps).astype(np.int32)
            plan.append(Touch(s, local, off))
            got = self.store.take(s, row_fields(self.cfg.fmt), mx.array(local), evaluated=False)
            parts.append(decode(got, self.cfg.fmt))
            off += b - a
        parts.append(mx.zeros((self.u_max(B, T) - off, rw), mx.float32))
        W = mx.concatenate(parts, axis=0)
        if evaluated:
            evaluate(W)
        return WorkingSet(W, mx.array(idx), tuple(plan))

    # ---- the replay row-Adam --------------------------------------------------------------
    def _shard_step(
        self,
        t: Touch,
        g_w: mx.array,
        e: int,
        rate: float,
        decay: float,
        step: int,
        step_size_val: float,
        kernel: _UpdateFn,
        scalars: tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array],
    ) -> tuple[mx.array, dict[str, mx.array], mx.array]:
        c = self.cfg
        per_row = c.bias == "per_row"
        stochastic = c.rounding == "stochastic"
        state = ("v", "stamp", "count") if per_row else ("v", "stamp")
        e_arr, step_size, rate_arr, decay_arr, zero_f, zero_i = scalars
        rows = mx.array(t.local)
        got = self.store.take(t.shard, (*row_fields(c.fmt), *state), rows, evaluated=False)
        g = g_w[t.offset : t.offset + len(t.local)]
        if g.dtype != mx.float32:
            g = g.astype(mx.float32)
        rand = _update_rand(
            c.fmt, stochastic, (len(t.local), c.row_width()), c.seed, step, t.shard, zero_f
        )
        if (
            c.fmt == "F2"
            and stochastic
            and self.f2_updater is not None
            and mx.default_device() == mx.gpu
        ):
            out_rows, v_new, stamp_new, n_new, gsq = self.f2_updater(
                got["rows"],
                got["v"],
                got["stamp"],
                got.get("count", zero_i),
                g,
                rand,
                e=e,
                per_row=per_row,
                beta2=c.beta2,
                eps=c.eps,
                step_size=step_size_val,
                rate=rate,
                decay=decay,
            )
            vals: dict[str, mx.array] = {"rows": out_rows, "v": v_new, "stamp": stamp_new}
            if per_row:
                vals["count"] = n_new
            return rows, vals, gsq
        out_rows, out_scale, v_new, stamp_new, n_new, gsq = kernel(
            got["rows"],
            got.get("scale", zero_f),
            got["v"],
            got["stamp"],
            got.get("count", zero_i),
            g,
            rand,
            e_arr,
            step_size,
            rate_arr,
            decay_arr,
        )
        if c.fmt == "F2" and stochastic:
            out_rows = sr_bf16(out_rows, e_arr, rand)
        vals = {"rows": out_rows, "v": v_new, "stamp": stamp_new}
        if c.fmt == "F1":
            vals["scale"] = out_scale
        if per_row:
            vals["count"] = n_new
        return rows, vals, gsq

    def update(
        self,
        g_w: mx.array,
        plan: tuple[Touch, ...],
        rate: float,
        decay: float,
        step: int,
    ) -> int:
        """One update event on the rows of `plan` (a working set's, or `Accumulator.take`'s)."""
        c = self.cfg
        self.event += 1
        e = self.event
        per_row = c.bias == "per_row"
        stochastic = c.rounding == "stochastic"
        kernel = _update_kernel(c.fmt, stochastic, per_row, bool(decay), c.beta2, c.eps)
        step_size_val = rate * math.sqrt(1.0 - c.beta2**e)
        scalars = (
            mx.array(e, mx.int32),
            mx.array(step_size_val, mx.float32),
            mx.array(rate, mx.float32),
            mx.array(decay, mx.float32),
            mx.zeros((), mx.float32),
            mx.zeros((), mx.int32),
        )
        new: list[tuple[int, mx.array, dict[str, mx.array]]] = []
        gsqs: list[mx.array] = []
        for t in plan:
            rows, vals, gsq = self._shard_step(
                t, g_w, e, rate, decay, step, step_size_val, kernel, scalars
            )
            new.append((t.shard, rows, vals))
            gsqs.append(gsq)
        evaluate([a for _, rows, vals in new for a in (rows, *vals.values())], gsqs)
        self.last_grad_sq = float(sum((float(x) for x in gsqs), 0.0) * c.row_width())
        if e == 1:
            while new:
                s, rows, vals = new.pop(0)
                self.store.write_back(s, rows, vals)
        else:
            self.store.write_back_many(new)
        return e

    # ---- checkpoints ----------------------------------------------------------------------
    def row_starts(self) -> list[int]:
        return [s * self.rps for s in range(self.cfg.n_shards())]

    @staticmethod
    def record(cfg: TableConfig, event: int) -> dict[str, Any]:
        """`table.json` for `cfg` at `event`: geometry, row format, seeds, counter and β₂ history."""
        return {
            "schema": SCHEMA,
            "schema_minor": 0,
            "rows": cfg.rows(),
            "width": cfg.width,
            "row_format": cfg.fmt,
            "shard_elems": cfg.max_shard_elements,
            "shard_count": cfg.n_shards(),
            "mult_seed": hex64(derive(cfg.seed, "table.mult")),
            "mults": [
                [hex64(int(m)) for m in mm] for mm in multipliers(cfg.seed, cfg.orders, cfg.heads)
            ],
            "event": event,
            "beta2_history": [{"from_event": 0, "beta2": cfg.beta2}],
            "rows_state": "stored" if event else "zeros",
            "delta_of": None,
        }

    def meta(self) -> dict[str, Any]:
        """This table's `table.json`."""
        return self.record(self.cfg, self.event)

    def write(self, path: Path, *, sync: bool = True) -> list[str]:
        """Write the shards and then `table.json` into the existing directory `path`, flushed."""
        meta = self.meta()
        names = (
            self.store.save(path, self.row_starts(), sync=sync)
            if meta["rows_state"] == "stored"
            else []
        )
        if self.reads is not None:
            with (path / READS).open("wb") as f:
                np.save(f, self.reads, allow_pickle=False)
            if sync:
                fsync(path / READS)
            names.append(READS)
        record = path / "table.json"
        record.write_text(json.dumps(meta, indent=1, sort_keys=True))
        if sync:
            fsync(record)
            fsync(path)
        return [*names, record.name]

    def save(self, path: Path) -> None:
        """Save atomically to the directory `path`, replacing an earlier save there."""
        tmp = path.with_name(path.name + ".tmp")
        old = path.with_name(path.name + ".old")
        for leftover in (tmp, old):
            if leftover.exists():
                shutil.rmtree(leftover)
        tmp.mkdir(parents=True)
        self.write(tmp)
        if path.exists():
            path.rename(old)
        tmp.rename(path)
        fsync(path.parent)
        if old.exists():
            shutil.rmtree(old)

    @classmethod
    def load(
        cls, path: Path, cfg: TableConfig, active_memory: MemoryCounter, *, reads: bool = False
    ) -> "Table":
        """The table `write` wrote to `path`, checked against `cfg`; no zero table is built first."""
        record = path / "table.json"
        if not record.exists():
            raise ConfigError(f"{path} holds no table.json")
        meta = json.loads(record.read_text())
        event = meta.get("event")
        if not isinstance(event, int) or isinstance(event, bool) or event < 0:
            raise ConfigError(f"{record}: event {event!r}")
        want = cls.record(cfg.validate(), event)
        if meta != want:
            diff = sorted(k for k in set(meta) | set(want) if meta.get(k) != want.get(k))
            raise ConfigError(f"{record}: {diff} differ from this configuration's")
        rps = cfg.rows_per_shard()
        starts = [s * rps for s in range(cfg.n_shards())]
        store = ShardStore.load(path, starts, active_memory) if event else None
        table = cls(cfg, active_memory, store)
        table.event = event
        if reads and (path / READS).exists():
            table.reads = load_reads(path / READS, table.rows)
        return table


def load_reads(path: Path, rows: int) -> npt.NDArray[np.int64]:
    """The read counts saved at `path`, one int64 per row."""
    try:
        got = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as e:
        raise ConfigError(f"{path}: {e}") from e
    if got.dtype != np.int64 or got.shape != (rows,):
        raise ConfigError(f"{path}: {got.dtype} {got.shape}, expected int64 ({rows},)")
    return got
