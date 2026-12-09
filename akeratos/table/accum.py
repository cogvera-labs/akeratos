"""The table's gradients, summed over the micro-batches of one step before the rows update.

With gradient accumulation, one optimiser step runs K micro-batches. The table does not change
between them, so each micro-batch gathers its own working set from the same rows, and its
working-set gradient is added here, in FP32, keyed by global row, over the union of the rows
the micro-batches touched. `take` then gives one update event on that union, at the step's rate:
one event per optimiser step, so β₂ per event stays the configured one. The dense loss is
divided by the step's global N_valid, so the sum is the step's gradient.

Each micro-batch's rows are unique, so every scatter-add has distinct indices and the sum does
not depend on the backend's order of duplicate adds; the micro-batches are merged in order, so
a rerun gives the same sums. A skipped step calls `clear`, and adds nothing to the table.
"""

from collections.abc import Callable
from itertools import pairwise

import mlx.core as mx
import numpy as np
import numpy.typing as npt

from akeratos._compat.mlx_seam import scatter_add
from akeratos.table.table import Touch, WorkingSet

CSRSumFn = Callable[[mx.array, mx.array, mx.array], mx.array]


def _is_contiguous_plan(plan: tuple[Touch, ...]) -> bool:
    return (
        bool(plan)
        and plan[0].offset == 1
        and all(b.offset == a.offset + len(a.local) for a, b in pairwise(plan))
    )


def _csr_groups(
    all_rows: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Stable CSR grouping `(union, offsets, order)` preserving micro-batch order per row."""
    if len(all_rows) == 0:
        return np.zeros(0, np.int64), np.zeros(1, np.int32), np.zeros(0, np.int32)
    order = np.argsort(all_rows, kind="stable").astype(np.int32)
    sorted_rows = all_rows[order]
    keep = np.empty(len(sorted_rows), dtype=np.bool_)
    keep[0] = True
    keep[1:] = sorted_rows[1:] != sorted_rows[:-1]
    starts = np.flatnonzero(keep).astype(np.int32)
    union = sorted_rows[starts]
    offsets = np.empty(len(starts) + 1, dtype=np.int32)
    offsets[:-1] = starts
    offsets[-1] = len(sorted_rows)
    return union, offsets, order


class Accumulator:
    """The FP32 sum of working-set gradients over the global rows they touched.

    `width` is `TableConfig.row_width()`, and `rows_per_shard` its `rows_per_shard()`, which maps
    global rows to shards.
    """

    def __init__(self, width: int, rows_per_shard: int, *, csr_sum: CSRSumFn | None = None) -> None:
        self.width = width
        self.rps = rows_per_shard
        self.csr_sum = csr_sum
        self._pending: list[tuple[npt.NDArray[np.int64], mx.array]] = []
        self._csr: (
            tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.int32]] | None
        ) = None

    def _ensure_csr(
        self,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        if self._csr is None:
            if not self._pending:
                self._csr = (np.zeros(0, np.int64), np.zeros(1, np.int32), np.zeros(0, np.int32))
            elif len(self._pending) == 1:
                r0 = self._pending[0][0]
                n = len(r0)
                self._csr = (r0, np.arange(n + 1, dtype=np.int32), np.arange(n, dtype=np.int32))
            else:
                self._csr = _csr_groups(np.concatenate([r for r, _ in self._pending]))
        return self._csr

    def rows(self) -> int:
        """Unique rows in the sum so far."""
        return len(self._ensure_csr()[0])

    def add(self, g_w: mx.array, ws: WorkingSet) -> None:
        """Record one micro-batch's working-set gradient `g_w` [U_max, w], laid out as `ws` is."""
        if not ws.plan:
            rows = np.zeros(0, np.int64)
            g = mx.zeros((0, self.width), mx.float32)
        else:
            rows = np.concatenate([t.shard * self.rps + t.local.astype(np.int64) for t in ws.plan])
            if _is_contiguous_plan(ws.plan):
                g = g_w[1 : 1 + ws.touched()]
            else:
                g = mx.concatenate([g_w[t.offset : t.offset + len(t.local)] for t in ws.plan])
            if g.dtype != mx.float32:
                g = g.astype(mx.float32)
        self._pending.append((rows, g))
        self._csr = None

    def _sum_multi(self) -> tuple[npt.NDArray[np.int64], mx.array]:
        union, offsets, order = self._ensure_csr()
        if len(union) == 0:
            return union, mx.zeros((0, self.width), mx.float32)
        if self.csr_sum is not None and mx.default_device() == mx.gpu:
            all_g = mx.concatenate([g_part for _, g_part in self._pending], axis=0)
            return union, self.csr_sum(all_g, mx.array(offsets), mx.array(order))
        # CPU / fallback path: reuse inverse indices from stable CSR without 32x searchsorted.
        inv = np.empty(len(order), dtype=np.int32)
        inv[order] = np.repeat(np.arange(len(union), dtype=np.int32), np.diff(offsets))
        total = mx.zeros((len(union), self.width), mx.float32)
        pos = 0
        for rows, g_part in self._pending:
            end = pos + len(rows)
            if end > pos:
                total = scatter_add(total, mx.array(inv[pos:end]), g_part)
            pos = end
        return union, total

    def take(self) -> tuple[mx.array, tuple[Touch, ...]]:
        """The summed gradient and its plan for `Table.update`; the sum starts again empty."""
        if not self._pending:
            union, g = np.zeros(0, np.int64), mx.zeros((0, self.width), mx.float32)
        elif len(self._pending) == 1:
            union, g = self._pending[0]
        else:
            union, g = self._sum_multi()
        shard = union // self.rps
        edges = np.searchsorted(shard, np.arange(int(shard.max(initial=-1)) + 2))
        plan = tuple(
            Touch(s, (union[a:b] - s * self.rps).astype(np.int32), int(a))
            for s, (a, b) in enumerate(pairwise(edges))
            if b > a
        )
        self.clear()
        return g, plan

    def clear(self) -> None:
        """Drop the sum, as a skipped step does."""
        self._pending, self._csr = [], None
