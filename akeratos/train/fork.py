"""The cool-down fork, `bake midtrain`: branch a run before its decay and cool it down on a mix.

    bake midtrain --from runs/billet --mix ~/mf-data/billet-fork-mix.json --out runs/billet-mid

The cool-down fork is this project's form of mid-training; the two names are one stage. It
branches a run made with `--pin-decay` at its pinned pre-decay checkpoint and runs a WSD
cool-down from there, `Schedule.branch`: D steps, 20% of the pinned step by default or
`--decay-steps`, on a mix of the run's own unread text and small shares of other sets
(`akeratos/data/mixture.py`).

What carries over from the pinned checkpoint: the weights, the optimiser state, the EMA, the
table (under `table/`) and every config, read from its `state.json`; the forked run's own flags
are not needed, but `--rows`, `--seq-len` and `--buffer` must be the run's, and the run's packer
state proves it (its fingerprint covers the split's documents, the data seed, the buffer and
the batch shape). `--rows`, `--seq-len` and `--ckpt-every` default to Billet's launch values.
`--attn-path` and `--loss-path` optionally override `attn.path` and `loss.path` (for example to
switch a `banded`/`unchunked` pin onto `fused`/`chunked`); they are recorded in `fork.json` and
must match on resume. One config changes: the reserved ids the mix's components name
(`reserved`) leave `head.masked_ids`, so the cool-down's loss trains them. Sampling from the
base release keeps them masked; that is the decoder's job.

The fork writes only to `--out`, which must not be the run's directory: the pinned checkpoint
is read, never written, and its table is loaded into memory (`Table.load`). `fork.json` there
records the branch (the pin, its step, D, the batch shape and the mix with each split's
manifest SHA-256), and `run.json` adds it under `fork`, with the pool under `pool`. Rerunning the
same command resumes from `--out`'s newest checkpoint; other flags, another pin or a changed
split are refused (exit 78). `--hold-out DIR` leaves out of the pool the documents of a
validation split cut from the run's order (`akeratos/data/valid.py`,
`python -m akeratos.train.valid`); no other component may read the base split then. `fork.json`
names the hold-out's record SHA-256, document count and documents' SHA-256, and a resume must
pass the same. `--steps N` stops after the fork's first N steps; `--minutes`, `--ckpt-every`,
`--keep` and the exit codes are `entry`'s. The fork adds no flag to `entry`.

The module imports no MLX, so `bake --help` lists its flags without loading `mlx.core`; the
checkpoint reader and the schedule are imported when the fork runs, after `tf32_off()`. It
also runs as `python -m akeratos.train.fork`.

Why a fork: the pinned checkpoint holds the run's full state, so a decay on another mix costs the
decay's steps alone, not a new run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from akeratos.clock import Clock, SystemClock
from akeratos.configs import LAUNCH, ModelConfig
from akeratos.data.mixture import (
    MixDocs,
    Pool,
    build_pool,
    read_mix,
    unmasked,
    unread_docs,
)
from akeratos.data.packer import Packer
from akeratos.data.store import Split
from akeratos.data.valid import HoldOut
from akeratos.env import tf32_off
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.rng import derive
from akeratos.table.config import TableConfig
from akeratos.train.entry import EXIT_CONFIG, EXIT_DATA, drive
from akeratos.train.recipe import OptimConfig, RecipeConfig
from akeratos.train.source import PackedSource, preflight

if TYPE_CHECKING:
    from akeratos.ckpt import Checkpoint
    from akeratos.train.loop import Run
    from akeratos.train.saver import Checkpointer

__all__ = ["FORMAT", "add_flags", "main", "pinned_checkpoint", "run_packer"]

FORMAT = "metalforge.fork/v1"
RECORD = "fork.json"
KEEP = 2  # complete checkpoints the fork keeps by default
DESCRIPTION = "Mid-training: a cool-down fork from a run's pinned pre-decay checkpoint."


class MixSource(PackedSource):
    """Batches from a `Packer` over a cool-down mixture (`data/mixture.py`).

    Its state is the packer's, plus the tokens each component has given under `mix_used`.
    """

    def __init__(self, packer: Packer, docs: MixDocs) -> None:
        super().__init__(packer)
        self.docs = docs

    def state(self) -> dict[str, Any]:
        """The packer's checkpointed state and the per-component token counts."""
        return {"kind": "mix", **self.packer.state(), "mix_used": self.docs.counts()}


def add_flags(p: argparse.ArgumentParser) -> None:
    """The fork's flags, for its own parser and `bake midtrain`'s."""
    p.add_argument(
        "--from",
        dest="base",
        type=Path,
        required=True,
        metavar="RUN",
        help="the forked run's --out",
    )
    p.add_argument("--mix", type=Path, required=True, help="the mix file (data/mixture.py)")
    p.add_argument("--out", type=Path, required=True, help="the fork's run directory")
    p.add_argument("--decay-steps", type=int, default=None, help="D (default: 20%% of the pin)")
    p.add_argument("--rows", type=int, default=LAUNCH["rows"], help="the forked run's --rows")
    p.add_argument(
        "--seq-len", type=int, default=LAUNCH["seq_len"], help="the forked run's --seq-len"
    )
    p.add_argument("--buffer", type=int, default=1000, help="the forked run's --buffer")
    p.add_argument("--steps", type=int, default=None, help="stop after the fork's first N steps")
    p.add_argument("--minutes", type=float, default=None, help="stop after N minutes of wall time")
    p.add_argument("--print-every", type=int, default=10, help="a progress line every N steps")
    p.add_argument(
        "--ckpt-every",
        type=int,
        default=LAUNCH["ckpt_every"],
        help="save every N steps (0: no checkpoints)",
    )
    p.add_argument("--keep", type=int, default=KEEP, help="complete checkpoints to keep")
    p.add_argument(
        "--attn-path",
        choices=("banded", "masked", "fused"),
        default=None,
        help="override the pinned run's attn.path",
    )
    p.add_argument(
        "--loss-path",
        choices=("unchunked", "chunked"),
        default=None,
        help="override the pinned run's loss.path",
    )
    p.add_argument(
        "--hold-out",
        type=Path,
        default=None,
        metavar="DIR",
        help="a validation split whose documents the pool leaves out",
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m akeratos.train.fork",
        description=DESCRIPTION,
        allow_abbrev=False,
    )
    add_flags(p)
    return p


def _say(line: str) -> None:
    sys.stderr.write(line + "\n")


def _rebuild[C](cls: type[C], fields: Mapping[str, Any]) -> C:
    """A config dataclass from its `asdict` JSON, lists back to tuples."""
    values: dict[str, Any] = {
        k: tuple(cast(list[Any], v)) if isinstance(v, list) else v for k, v in fields.items()
    }
    return cls(**values)


def pinned_checkpoint(base: Path) -> Path:
    """The one pinned checkpoint of run `base`; imports MLX, so call it after `tf32_off()`."""
    ckpt: Any = importlib.import_module("akeratos.ckpt")  # MLX, after tf32_off()
    held: list[Path] = [p for p in ckpt.checkpoints(base) if ckpt.pinned(p)]
    if len(held) != 1:
        msg = f"{base} holds {len(held)} pinned checkpoints; a fork needs exactly one"
        raise ConfigError(msg + " (run it with --pin-decay)" if not held else msg)
    return held[0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(a: argparse.Namespace, pin: Path, at: int, f: _Fork) -> dict[str, Any]:
    mix = [c.record() | {"manifest_sha256": _sha256(c.path / "manifest.json")} for c in f.comps]
    record: dict[str, Any] = {
        "format": FORMAT,
        "pin": str(pin.resolve()),
        "pin_step": at,
        "decay_steps": f.sched.decay_steps,
        "batch": {"rows": a.rows, "seq_len": a.seq_len, "buffer": a.buffer},
        "mix": mix,
        "unmasked": sorted(unmasked(f.comps)),
    }
    if a.attn_path is not None:
        record["attn_path"] = a.attn_path
    if a.loss_path is not None:
        record["loss_path"] = a.loss_path
    return record if f.held is None else record | {"hold_out": f.held.describe()}


def _check_record(out: Path, record: dict[str, Any]) -> None:
    """Refuse when `out` records another branch in its `fork.json`."""
    path = out / RECORD
    if path.exists():
        held = json.loads(path.read_text())
        if held != record:
            diff = sorted(k for k in set(held) | set(record) if held.get(k) != record.get(k))
            raise ConfigError(f"{path} records another branch: {diff} differ; use another --out")


def _write_record(out: Path, record: dict[str, Any]) -> None:
    """Write `fork.json` atomically, once the branch has been built."""
    tmp = out / f"{RECORD}.tmp"
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(out / RECORD)


def _source_parts(state: Mapping[str, Any], kind: str, where: str) -> dict[str, Any]:
    """A packer state from a source state of `kind`, without the source's own keys."""
    if state.get("kind") != kind:
        raise ConfigError(f"{where}'s source is {state.get('kind')!r}, not {kind!r}")
    return {k: v for k, v in state.items() if k not in ("kind", "mix_used")}


def run_packer(split: Split, pin: Checkpoint, a: argparse.Namespace, name: str) -> Packer:
    """The pinned run's packer over `split`, at its state at the pin; `name` names the split."""
    try:
        return Packer(
            split,
            a.rows,
            a.seq_len,
            vocab=split.vocab,
            data_seed=int(pin.state["config"]["data_seed"], 16),
            buffer=a.buffer,
            state=cast(Any, _source_parts(pin.state["source"], "packed", str(pin.path))),
        )
    except ValueError as e:
        msg = f"{name} is not the pinned run's split at its --rows, --seq-len and --buffer: {e}"
        raise ConfigError(msg) from e


class _Fork:
    """The pinned run's configs and the branch's pool, built from the flags and the pin."""

    def __init__(self, a: argparse.Namespace, pin: Checkpoint) -> None:
        conf = pin.state["config"]
        self.conf = conf
        self.cfg = _rebuild(ModelConfig, conf["model"])
        self.o = _rebuild(OptimConfig, conf["optim"])
        self.r = _rebuild(RecipeConfig, conf["recipe"])
        self.tcfg = None if conf["table"] is None else _rebuild(TableConfig, conf["table"])
        self.seeds = {k: int(conf[k], 16) for k in ("seed", "init_seed", "data_seed")}
        self.comps = read_mix(a.mix)
        self.unmask = unmasked(self.comps)
        masked = tuple(i for i in self.cfg.masked_ids if i not in self.unmask)
        self.attn_path: str | None = a.attn_path
        self.loss_path: str | None = a.loss_path
        changes: dict[str, Any] = {"masked_ids": masked}
        if self.attn_path is not None:
            changes["attn_path"] = self.attn_path
        if self.loss_path is not None:
            changes["loss_path"] = self.loss_path
        self.fork_cfg = replace(self.cfg, **changes).validate()
        optim: Any = importlib.import_module("akeratos.train.optim")  # MLX, after tf32_off()
        try:
            self.sched = optim.schedule_for(self.r, self.o).branch(pin.step, a.decay_steps)
        except ValueError as e:
            raise ConfigError(f"{pin.path}: {e}") from e
        self.mix_seed = derive(self.seeds["data_seed"], "fork", pin.step)
        self.held = None if a.hold_out is None else HoldOut.read(a.hold_out)
        base = self.comps[0].path.resolve()
        if self.held is not None and any(c.path.resolve() == base for c in self.comps[1:]):
            msg = "with --hold-out, only the mix's base component may read the base split"
            raise ConfigError(msg)

    def start_config(self) -> dict[str, Any]:
        """The pin's configs with the branch's changes (unmasked ids and path overrides)."""
        model = dict(self.conf["model"]) | {"masked_ids": list(self.fork_cfg.masked_ids)}
        if self.attn_path is not None:
            model["attn_path"] = self.attn_path
        if self.loss_path is not None:
            model["loss_path"] = self.loss_path
        return dict(self.conf) | {"model": model}

    def pool(self, a: argparse.Namespace, pin: Checkpoint, splits: dict[str, Split]) -> Pool:
        """The pool: the run's unread text from its pinned packer state, and the other sets."""
        base = self.comps[0]
        packer = run_packer(splits[base.name], pin, a, f"mix base {base.name!r}")
        tokens = self.sched.decay_steps * self.o.tokens_per_update
        order = unread_docs(packer)
        if self.held is not None:
            self.held.check(base.path, packer)
            skip = set(self.held.ids.tolist())
            order = (d for d in order if d not in skip)
        return build_pool(
            self.comps,
            splits,
            order,
            tokens,
            row=a.seq_len + 1,
            data_seed=self.mix_seed,
            buffer=a.buffer,
        )


def _source(
    a: argparse.Namespace, f: _Fork, pin: Checkpoint, saver: Checkpointer
) -> tuple[MixSource, Pool]:
    vocab = f.cfg.vocab_size
    splits = {c.name: Split(c.path, vocab=vocab) for c in f.comps}
    pool = f.pool(a, pin, splits)
    kw = {"vocab": vocab, "data_seed": f.mix_seed, "buffer": a.buffer}
    tokens = f.sched.decay_steps * f.o.tokens_per_update
    probe = MixDocs(pool, f.comps, splits)
    rows = a.rows * f.conf["accum"]
    fit = preflight(probe, rows, a.seq_len, tokens, allow_reserved=f.unmask, **kw)
    _say(
        f"mix: the pool feeds {fit['steps_fed']:,} steps of {rows} x {a.seq_len}; the branch "
        f"needs {fit['steps']:,}; " + json.dumps(pool.describe())
    )
    saved = None if saver.forked else saver.source_state()
    state = None if saved is None else _source_parts(saved, "mix", str(a.out))
    docs = MixDocs(pool, f.comps, splits, None if saved is None else saved.get("mix_used"))
    try:
        packer = Packer(
            docs, a.rows, a.seq_len, allow_reserved=f.unmask, state=cast(Any, state), **kw
        )
    except ValueError as e:
        raise ConfigError(f"the fork's data cursor does not fit its pool: {e}") from e
    return MixSource(packer, docs), pool


def _run(
    a: argparse.Namespace, run_cls: type[Run], saver_cls: type[Checkpointer], clock: Clock
) -> int:
    if a.out.resolve() == a.base.resolve():
        raise ConfigError("--out is the forked run's directory; the fork writes elsewhere")
    pin_path = pinned_checkpoint(a.base)
    ckpt: Any = importlib.import_module("akeratos.ckpt")
    pin: Checkpoint = ckpt.load(pin_path)
    f = _Fork(a, pin)
    record = _record(a, pin_path, pin.step, f)
    _check_record(a.out, record)
    saver = saver_cls(a.out, a.ckpt_every, a.keep, _say, start=pin_path)
    source, pool = _source(a, f, pin, saver)
    table = None if f.tcfg is None else saver.table(f.tcfg)
    run = run_cls(
        f.fork_cfg,
        f.o,
        f.r,
        source,
        a.out,
        seed=f.seeds["seed"],
        init_seed=f.seeds["init_seed"],
        data_seed=f.seeds["data_seed"],
        compute_dtype=f.conf["compute_dtype"],
        mtp=f.conf["mtp"],
        accum=f.conf["accum"],
        meta={
            "fork": record,
            "pool": pool.describe(),
            "minutes": a.minutes,
        },
        table=table,
        clock=clock,
        schedule=f.sched,
    )
    saver.attach(run, f.start_config())
    _write_record(a.out, record)
    _say(
        f"fork {a.out}: steps {pin.step:,} to {f.sched.steps:,} from {pin_path}, "
        f"unmasking ids {sorted(f.unmask)}"
    )
    until = None if a.steps is None else pin.step + a.steps
    return drive(run, saver, clock, until=until, minutes=a.minutes, print_every=a.print_every)


def main(
    argv: Sequence[str] | None,
    run_cls: type[Run],
    saver_cls: type[Checkpointer],
    clock: Clock | None = None,
    *,
    setup: Callable[[], None] | None = None,
) -> int:
    """Parse the flags and run the fork with `run_cls` and `saver_cls`; returns the exit code.

    As in `entry.main`, the caller imports the loop only after `tf32_off()`, and `setup` runs
    once before the first MLX allocation: the CLI caps MLX's cache there (`cli.run_trainer`).
    """
    a = _parser().parse_args(argv)
    try:
        tf32_off()
        if setup is not None:
            setup()
        return _run(a, run_cls, saver_cls, SystemClock() if clock is None else clock)
    except ConfigError as e:
        sys.stderr.write(f"configuration error: {e}\n")
        return EXIT_CONFIG
    except DataMismatchError as e:
        sys.stderr.write(f"data error: {e}\n")
        return EXIT_DATA


if __name__ == "__main__":
    # The loop imports MLX, which reads MLX_ENABLE_TF32 once, so TF32 goes off first.
    tf32_off()
    from akeratos.train import loop, saver

    raise SystemExit(main(sys.argv[1:], loop.Run, saver.Checkpointer))
