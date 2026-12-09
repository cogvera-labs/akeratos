"""Dense gradient stepper with micro-batch pipelining and fused EMA updates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import mlx.core as mx

from akeratos._compat.mlx_seam import async_evaluate, evaluate
from akeratos.model import Params
from akeratos.numerics import assert_fp32
from akeratos.train.optim import EMA, DenseOptim, clip_scale, group_sq_norms, step_params

LossFn = Callable[..., Any]
GradOut = tuple[mx.array, Params, mx.array, mx.array]
TableBatch = Callable[[], Sequence[mx.array]]
TableGrad = Callable[[int, mx.array], None]


@dataclass
class StepResult:
    """What one step did: the loss, the norms, the clip and whether it was skipped."""

    step: int
    loss: float
    skipped: bool
    norms: dict[str, float] = field(default_factory=dict[str, float])
    clip_scale: float = 1.0
    aux: float | None = None


def _make_micro(
    loss_fn: LossFn, table: bool, table_grad: bool
) -> Callable[..., tuple[mx.array, Params, tuple[Any, ...]]]:
    vg = mx.value_and_grad(loss_fn, argnums=[0, 1] if table_grad else 0)

    def micro(params: Params, *batch: mx.array) -> tuple[mx.array, Params, tuple[Any, ...]]:
        if not table:
            loss, grads = vg(params, *batch)
            return loss, grads, ()
        if not table_grad:
            (loss, aux), grads = vg(params, *batch)
            return loss, grads, (aux,)
        (loss, aux), (grads, g_w) = vg(params, *batch)
        return loss, grads, (g_w, mx.all(mx.isfinite(g_w)), aux)

    return micro


class Stepper:
    """Runs steps of `loss_fn` on the dense FP32 weights, with optional fused EMA update."""

    def __init__(
        self,
        loss_fn: LossFn,
        params: Mapping[str, mx.array],
        opt: DenseOptim,
        clip: float,
        *,
        compile: bool = True,
        table: bool = False,
        table_grad: bool = True,
        cast_keys: frozenset[str] = frozenset(),
        ema: EMA | None = None,
    ) -> None:
        self.params: Params = dict(params)
        self.opt, self.clip = opt, clip
        self.step_no, self.skipped = 0, 0
        self._table = table
        self._table_grad = table and table_grad
        self._cast_keys = cast_keys
        self.ema = ema
        order = list(opt.names)
        micro = _make_micro(loss_fn, table, self._table_grad)

        def finish(loss: mx.array, grads: Params) -> GradOut:
            sq = group_sq_norms(grads, opt.names)
            stacked = mx.stack([sq[g] for g in order])
            finite = mx.isfinite(loss) & mx.all(mx.isfinite(stacked))
            return loss, grads, stacked, finite

        def micro_fp32(
            params: Params, *batch: mx.array
        ) -> tuple[mx.array, Params, tuple[Any, ...]]:
            loss, grads, extra = micro(params, *batch)
            if cast_keys:
                grads = {k: g.astype(mx.float32) for k, g in grads.items()}
            return loss, grads, extra

        def add(
            acc: Params, loss_acc: mx.array, params: Params, *batch: mx.array
        ) -> tuple[mx.array, Params, tuple[Any, ...]]:
            loss, grads, extra = micro(params, *batch)
            return loss_acc + loss, {k: acc[k] + grads[k].astype(mx.float32) for k in acc}, extra

        def one(params: Params, *batch: mx.array) -> tuple[Any, ...]:
            loss, grads, extra = micro(params, *batch)
            return (*finish(loss, grads), extra)

        def apply(grads: Params, params: Params, scale: mx.array) -> Params:
            return opt.apply(grads, params, scale)

        def apply_ema(
            grads: Params, params: Params, avg: Params, scale: mx.array, inc: mx.array
        ) -> tuple[Params, Params]:
            new_p = opt.apply(grads, params, scale)
            new_avg = {n: avg[n] + (new_p[n] - avg[n]) * inc for n in avg}
            return new_p, new_avg

        if compile:
            states = opt.states()
            self._one: Callable[..., tuple[Any, ...]] = mx.compile(one)
            self._micro: Callable[..., tuple[Any, ...]] = mx.compile(micro_fp32)
            self._add: Callable[..., tuple[Any, ...]] = mx.compile(add)
            self._finish: Callable[[mx.array, Params], GradOut] = mx.compile(finish)
            self._apply: Callable[[Params, Params, mx.array], Params] = partial(
                mx.compile, inputs=states, outputs=states
            )(apply)
            self._apply_ema: Callable[
                [Params, Params, Params, mx.array, mx.array], tuple[Params, Params]
            ] = partial(mx.compile, inputs=states, outputs=states)(apply_ema)
        else:
            self._one, self._micro, self._add = one, micro_fp32, add
            self._finish, self._apply, self._apply_ema = finish, apply, apply_ema

    def _keep(
        self,
        i: int,
        extra: tuple[Any, ...],
        on_grad: TableGrad | None,
        oks: list[mx.array],
        auxs: list[mx.array],
    ) -> None:
        if not extra:
            return
        if self._table_grad:
            g_w, ok, aux = extra
            if on_grad is not None:
                on_grad(i, g_w)
            oks.append(ok)
            auxs.append(aux)
        else:
            auxs.append(extra[0])

    def _run_accumulated(
        self,
        n: int,
        batch: Callable[[int], Sequence[mx.array]],
        on_grad: TableGrad | None,
        oks: list[mx.array],
        auxs: list[mx.array],
    ) -> tuple[GradOut, mx.array | None]:
        step_p = step_params(self.params, self._cast_keys)
        loss, grads, extra = self._micro(step_p, *batch(0))
        async_evaluate(loss, grads, extra)
        for i in range(1, n):
            nxt = batch(i)
            self._keep(i - 1, extra, on_grad, oks, auxs)
            loss, grads, extra = self._add(grads, loss, step_p, *nxt)
            async_evaluate(loss, grads, extra)
        self._keep(n - 1, extra, on_grad, oks, auxs)
        loss, grads, sq, finite = self._finish(loss, grads)
        aux = mx.mean(mx.stack(auxs)) if self._table else None
        if self._table_grad:
            finite = finite & mx.all(mx.stack(oks))
        evaluate(loss, grads, sq, finite, aux)
        return (loss, grads, sq, finite), aux

    def _micro_grads(
        self,
        n: int,
        batch: Callable[[int], Sequence[mx.array]],
        on_grad: TableGrad | None,
    ) -> tuple[GradOut, mx.array | None]:
        oks: list[mx.array] = []
        auxs: list[mx.array] = []
        if n == 1:
            loss, grads, sq, finite, extra = self._one(self.params, *batch(0))
            evaluate(loss, grads, sq, finite, extra)
            self._keep(0, extra, on_grad, oks, auxs)
            aux = auxs[0] if self._table else None
            if self._table_grad:
                finite = finite & oks[0]
                evaluate(finite)
            out = (loss, grads, sq, finite)
        else:
            out, aux = self._run_accumulated(n, batch, on_grad, oks, auxs)
        assert_fp32(out[1], "dense gradients")
        return out, aux

    def grads(self, *batch: mx.array) -> GradOut:
        """Loss, FP32 gradients, squared norms per group and the finite flag, evaluated."""
        return self._micro_grads(1, lambda i: batch, None)[0]

    def accumulated_grads(self, micro: Sequence[Sequence[mx.array]]) -> GradOut:
        """As `grads`, with the losses and FP32 gradients summed over the micro-batches."""
        return self._micro_grads(len(micro), lambda i: micro[i], None)[0]

    def table_grads(
        self, micro: Sequence[TableBatch], on_grad: TableGrad
    ) -> tuple[GradOut, mx.array]:
        """Table mode: as `accumulated_grads`, plus each micro-batch's g_w and the mean aux."""
        out, aux = self._micro_grads(len(micro), lambda i: micro[i](), on_grad)
        return out, cast("mx.array", aux)

    def _collect_grads(
        self,
        batch: tuple[mx.array, ...],
        micro: Sequence[Sequence[mx.array]] | None,
        table_micro: Sequence[TableBatch] | None,
        on_table_grad: TableGrad | None,
    ) -> tuple[GradOut, mx.array | None]:
        if table_micro is not None:
            if batch or micro is not None or on_table_grad is None:
                raise ValueError("table mode takes table_micro and on_table_grad alone")
            if not self._table:
                raise ValueError("table_micro needs a Stepper built with table=True")
            return self.table_grads(table_micro, on_table_grad)
        if self._table:
            raise ValueError("a Stepper built with table=True takes table_micro alone")
        if micro is not None:
            if batch:
                raise ValueError("pass a batch or micro-batches, not both")
            return self.accumulated_grads(micro), None
        return self.grads(*batch), None

    def _update_dense(self, grads: Params, scale: float, async_mode: bool) -> None:
        sc = mx.array(scale, mx.float32)
        if self.ema is not None:
            self.params, self.ema.avg = self._apply_ema(
                grads, self.params, self.ema.avg, sc, self.ema.inc
            )
            targets = (self.params, self.opt.states(), self.ema.avg)
        else:
            self.params = self._apply(grads, self.params, sc)
            targets = (self.params, self.opt.states())
        if async_mode:
            async_evaluate(*targets)
        else:
            evaluate(*targets)

    def step(
        self,
        *batch: mx.array,
        s: float | Mapping[str, float] = 1.0,
        table_update: Callable[[], Any] | None = None,
        micro: Sequence[Sequence[mx.array]] | None = None,
        table_micro: Sequence[TableBatch] | None = None,
        on_table_grad: TableGrad | None = None,
    ) -> StepResult:
        """One step: gradients, the skip check, the dense (+ EMA) update, then the table."""
        (loss, grads, sq, finite), aux = self._collect_grads(
            batch, micro, table_micro, on_table_grad
        )
        sqs = [float(x) for x in cast("list[float]", sq.tolist())]
        result = StepResult(
            step=self.step_no,
            loss=float(loss),
            skipped=not bool(finite),
            norms={g: v**0.5 for g, v in zip(self.opt.names, sqs, strict=True)},
            aux=None if aux is None else float(aux),
        )
        self.step_no += 1
        if result.skipped:
            self.skipped += 1
            return result
        result.clip_scale, result.norms["dense"] = clip_scale(sum(sqs), self.clip)
        self.opt.set_schedule(s)
        has_table_upd = table_update is not None
        self._update_dense(grads, result.clip_scale, async_mode=has_table_upd)
        del grads
        if table_update is not None:
            table_update()
            if self.ema is not None:
                evaluate(self.params, self.opt.states(), self.ema.avg)
            else:
                evaluate(self.params, self.opt.states())
        return result
