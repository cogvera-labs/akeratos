"""Zero-shot multiple-choice scores over a saved checkpoint, on Akeratos's own forward pass.

The tasks, their strings, the token split and the metrics come from
`akeratos/eval/tasks.py`, which the peer baselines share, so both score the same items. The
eval set is prepared by `scripts/data/prepare_evals.py`; nothing here downloads. The text is
encoded with the tokenizer the data store was encoded with.

The raw weights and, when the run kept one, the EMA are scored. A model with the table on is
scored with its table term and without it (`table_off`), as the held-out readout does. `main`
prints one JSON record, and can also write it to a file and write per-item results as JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from akeratos import export
from akeratos.configs import ModelConfig, from_keys
from akeratos.data.packer import RESERVED, SEP_ID, segment_ids
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.eval import tasks
from akeratos.eval.heldout import (
    DTYPES,
    EXIT_CONFIG,
    EXIT_DATA,
    Term,
    base_mask,
    load_table,
    make_parent_dirs,
    precast_eval_params,
    scoring_config,
    table_term_of,
)
from akeratos.eval.tasks import Item
from akeratos.model import Params, head_logits, hidden, masked_id_mask

PAD_TO = 64
Scored = tuple[float, bool]  # (Σ log p over the continuation, every target greedy)
MAX_TOKENIZER_BYTES = 32 << 20


def encoder(store: str | Path) -> tuple[Callable[[str], list[int]], str]:
    """(encode, SHA-256): the store's own tokenizer, checked against its root manifest.

    The tokenizer is the one under `<store>/tokenizer/`, the merge-prefix cut when the store has
    one. It encodes with `encode_special_tokens` on and adds no special tokens.
    """
    root = Path(store)
    try:
        t = json.loads((root / "manifest.json").read_text())["tokenizer"]
        cut = t.get("merge_prefix")
        name = "tokenizer.json" if cut is None else f"tokenizer.prefix-{cut}.json"
        want = {e["path"]: e["sha256"] for e in t["files"]}[name]
        raw = (root / "tokenizer" / name).read_bytes()
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise DataMismatchError(f"{root}: no store tokenizer to encode with ({e!r})") from None
    sha = hashlib.sha256(raw).hexdigest()
    if len(raw) > MAX_TOKENIZER_BYTES or sha != want:
        raise DataMismatchError(
            f"{root}/tokenizer/{name}: SHA-256 {sha} differs from the manifest's"
        )
    tok = Tokenizer.from_buffer(raw)
    tok.encode_special_tokens = True  # `from_buffer` leaves it False (tokenizers 0.23.3)
    if not tok.encode_special_tokens:
        raise DataMismatchError(f"{root}: the tokenizer would match special-token text")

    def encode(s: str) -> list[int]:
        return list(tok.encode(s, add_special_tokens=False).ids)

    return encode, sha


def requests_of(
    items: Sequence[Item], encode: Callable[[str], Sequence[int]], max_len: int, vocab: int
) -> list[tuple[list[int], int]]:
    """Every item's requests in order, as (ids, n) with the prefix [0] (`tasks.encode_pair`).

    Each request is one sequence [0] + ctx + cont, with the id 0 that opens every training
    document first, cut from the left to `max_len` + 1 tokens. A continuation that does not fit in
    `max_len` raises `DataMismatchError`.
    """
    out: list[tuple[list[int], int]] = []
    for it in items:
        for q in it["requests"]:
            try:
                ids, n = tasks.encode_pair(
                    encode, q["context"], q["continuation"], [SEP_ID], max_len
                )
            except ValueError as e:
                raise DataMismatchError(f"{it['task']} item {it['doc_id']}: {e}") from None
            body = np.asarray(ids[1:] if ids[0] == SEP_ID else ids, np.int64)
            if (body <= RESERVED[1]).any() or (body >= vocab).any():
                msg = f"{it['task']} item {it['doc_id']}: an id 0-16 or >= {vocab} in a request"
                raise DataMismatchError(msg)
            out.append((ids, n))
    return out


def _score_single_contexts(
    p_fast: Params,
    cfg: ModelConfig,
    oracle: ModelConfig,
    masked: mx.array,
    groups: list[tuple[tuple[int, ...], list[tuple[int, int]]]],
    B: int,
    dtype: mx.Dtype,
    term: Term | None,
    out: list[Scored | None],
) -> None:
    """Score deduplicated `n == 1` contexts once each, reading only the final token's logits."""
    on_gpu = mx.default_device() == mx.gpu
    compiled: dict[
        tuple[int, int, str, bool], Callable[..., tuple[mx.array, mx.array, mx.array]]
    ] = {}

    def step_fn(
        b_sz: int, p_len: int, run_cfg: ModelConfig, with_term: bool
    ) -> Callable[..., tuple[mx.array, mx.array, mx.array]]:
        key = (b_sz, p_len, run_cfg.attn_path, with_term)
        if key not in compiled:

            def plain(
                p: Params, x: mx.array, seg: mx.array, last_idx: mx.array
            ) -> tuple[mx.array, mx.array, mx.array]:
                h = hidden(p, run_cfg, x, seg, dtype)
                h_last = mx.take_along_axis(h, last_idx[:, None, None], axis=1)
                z = head_logits(p, run_cfg, h_last, masked)[:, 0, :]
                return z, mx.logsumexp(z, axis=-1), mx.argmax(z, axis=-1)

            def with_tm(
                p: Params, x: mx.array, seg: mx.array, last_idx: mx.array, tm: mx.array
            ) -> tuple[mx.array, mx.array, mx.array]:
                h = hidden(p, run_cfg, x, seg, dtype, tm)
                h_last = mx.take_along_axis(h, last_idx[:, None, None], axis=1)
                z = head_logits(p, run_cfg, h_last, masked)[:, 0, :]
                return z, mx.logsumexp(z, axis=-1), mx.argmax(z, axis=-1)

            if with_term:
                compiled[key] = mx.compile(with_tm) if on_gpu else with_tm
            else:
                compiled[key] = mx.compile(plain) if on_gpu else plain
        return compiled[key]

    order = sorted(range(len(groups)), key=lambda i: -len(groups[i][0]))
    for a in range(0, len(order), B):
        rows = order[a : a + B]
        b_sz = len(rows)
        L = max(len(groups[i][0]) for i in rows)
        P = -(-L // PAD_TO) * PAD_TO
        x_np = np.zeros((b_sz, P), np.int64)
        last_np = np.zeros((b_sz,), np.int32)
        for r, i in enumerate(rows):
            ctx = groups[i][0]
            x_np[r, : len(ctx)] = ctx
            last_np[r] = len(ctx) - 1
        run = oracle if cfg.window is not None and P % cfg.window else cfg
        x32 = x_np.astype(np.int32)
        x, seg, last_idx = mx.array(x32), mx.array(segment_ids(x32)), mx.array(last_np)
        fn = step_fn(b_sz, P, run, term is not None)
        z, lse, top = (
            fn(p_fast, x, seg, last_idx)
            if term is None
            else fn(p_fast, x, seg, last_idx, term(x_np))
        )
        z_np = np.array(z).astype(np.float64)
        lse_np = np.array(lse).astype(np.float64)
        top_np = np.array(top).astype(np.int64)
        for r, i in enumerate(rows):
            for orig_idx, target_y in groups[i][1]:
                out[orig_idx] = (
                    float(z_np[r, target_y] - lse_np[r]),
                    bool(top_np[r] == target_y),
                )


def _score_multi_sequences(
    p_fast: Params,
    cfg: ModelConfig,
    oracle: ModelConfig,
    masked: mx.array,
    seqs: Sequence[tuple[Sequence[int], int]],
    indices: list[int],
    B: int,
    dtype: mx.Dtype,
    term: Term | None,
    out: list[Scored | None],
) -> None:
    """Score multi-token (`n > 1`) continuations with fused cross-entropy."""
    on_gpu = mx.default_device() == mx.gpu
    compiled: dict[tuple[int, int, str, bool], Callable[..., tuple[mx.array, mx.array]]] = {}

    def step_fn(
        b_sz: int, p_len: int, run_cfg: ModelConfig, with_term: bool
    ) -> Callable[..., tuple[mx.array, mx.array]]:
        key = (b_sz, p_len, run_cfg.attn_path, with_term)
        if key not in compiled:

            def plain(
                p: Params, x: mx.array, seg: mx.array, y: mx.array
            ) -> tuple[mx.array, mx.array]:
                z = head_logits(p, run_cfg, hidden(p, run_cfg, x, seg, dtype), masked)
                return -mx.fast.cross_entropy(mx.contiguous(z), y), mx.argmax(z, axis=-1) == y

            def with_tm(
                p: Params, x: mx.array, seg: mx.array, y: mx.array, tm: mx.array
            ) -> tuple[mx.array, mx.array]:
                z = head_logits(p, run_cfg, hidden(p, run_cfg, x, seg, dtype, tm), masked)
                return -mx.fast.cross_entropy(mx.contiguous(z), y), mx.argmax(z, axis=-1) == y

            if with_term:
                compiled[key] = mx.compile(with_tm) if on_gpu else with_tm
            else:
                compiled[key] = mx.compile(plain) if on_gpu else plain
        return compiled[key]

    order = sorted(indices, key=lambda i: -len(seqs[i][0]))
    for a in range(0, len(order), B):
        rows = order[a : a + B]
        b_sz = len(rows)
        L = max(len(seqs[i][0]) - 1 for i in rows)
        P = -(-L // PAD_TO) * PAD_TO
        ids = np.zeros((b_sz, P + 1), np.int64)
        for r, i in enumerate(rows):
            ids[r, : len(seqs[i][0])] = seqs[i][0]
        x_np, tg_np = ids[:, :-1], ids[:, 1:]
        run = oracle if cfg.window is not None and P % cfg.window else cfg
        x32 = x_np.astype(np.int32)
        x, seg, y = mx.array(x32), mx.array(segment_ids(x32)), mx.array(tg_np.astype(np.int32))
        fn = step_fn(b_sz, P, run, term is not None)
        logp, hit = fn(p_fast, x, seg, y) if term is None else fn(p_fast, x, seg, y, term(x_np))
        lp, ok = np.array(logp).astype(np.float64), np.array(hit).astype(np.bool_)
        for r, i in enumerate(rows):
            end = len(seqs[i][0]) - 1
            s = slice(end - seqs[i][1], end)
            out[i] = (float(lp[r, s].sum()), bool(ok[r, s].all()))


def loglikelihoods(
    params: Params,
    cfg: ModelConfig,
    seqs: Sequence[tuple[Sequence[int], int]],
    B: int,
    dtype: mx.Dtype = mx.float32,
    term: Term | None = None,
) -> list[Scored]:
    """(Σ log p, greedy) of each sequence's last n targets, in the order given."""
    if not seqs:
        return []
    masked = masked_id_mask(cfg)
    oracle = replace(cfg, attn_path="masked")
    p_fast = precast_eval_params(params, dtype)
    out: list[Scored | None] = [None] * len(seqs)
    by_ctx: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    multi: list[int] = []
    for i, (ids, n) in enumerate(seqs):
        if n == 1:
            ctx = tuple(int(tok) for tok in ids[:-1])
            by_ctx.setdefault(ctx, []).append((i, int(ids[-1])))
        else:
            multi.append(i)
    if by_ctx:
        _score_single_contexts(
            p_fast, cfg, oracle, masked, list(by_ctx.items()), B, dtype, term, out
        )
    if multi:
        _score_multi_sequences(p_fast, cfg, oracle, masked, seqs, multi, B, dtype, term, out)
    return [o for o in out if o is not None]


def score_set(
    params: Params,
    cfg: ModelConfig,
    items: dict[str, list[Item]],
    reqs: dict[str, list[tuple[list[int], int]]],
    B: int,
    dtype: mx.Dtype,
    term: Term | None = None,
) -> tuple[dict[str, Any], dict[str, list[list[Scored]]]]:
    """Each task's metrics and its per-item, per-request results."""
    metrics: dict[str, Any] = {}
    per: dict[str, list[list[Scored]]] = {}
    for t, its in items.items():
        flat = loglikelihoods(params, cfg, reqs[t], B, dtype, term)
        res: list[list[Scored]] = []
        k = 0
        for it in its:
            res.append(flat[k : k + len(it["requests"])])
            k += len(it["requests"])
        metrics[t], per[t] = tasks.aggregate(t, its, res), res
    return metrics, per


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m akeratos.eval.mc",
        description="Zero-shot multiple-choice scores over a checkpoint.",
    )
    p.add_argument("--ckpt", type=Path, required=True, help="a checkpoint, run directory or export")
    p.add_argument("--set", type=Path, required=True, help="a prepared set: <root>/<set_id>")
    p.add_argument(
        "--store", type=Path, required=True, help="the data store whose tokenizer the run used"
    )
    p.add_argument(
        "--tasks", nargs="+", choices=sorted(tasks.TASKS), default=None, help="default: all"
    )
    p.add_argument("--seq-len", type=int, default=2048, help="the most tokens of context (T)")
    p.add_argument("--rows", type=int, default=8, help="sequences per forward pass (B)")
    p.add_argument(
        "--decontam",
        type=Path,
        nargs="+",
        default=None,
        help="leave out what <task>.decontam.json drop, in the store's folder and any others",
    )
    p.add_argument("--limit", type=int, default=None, help="score the first N items of each task")
    p.add_argument(
        "--compute-dtype", choices=tuple(DTYPES), default=None, help="default: the run's"
    )
    p.add_argument("--table", choices=("on", "off"), default="on", help="off: no table term")
    p.add_argument(
        "--mask", choices=("own", "base"), default="own", help="base: also mask ids 1-16"
    )
    p.add_argument("--out", type=Path, default=None, help="also write the record here")
    p.add_argument("--samples", type=Path, default=None, help="write per-item results (JSONL)")
    return p


def _set_items(
    a: argparse.Namespace, tok_sha: str
) -> tuple[dict[str, object], dict[str, list[Item]], dict[str, object] | None]:
    """The manifest, the items to score after `--decontam` and `--limit`, and the decontam record.

    `--decontam` leaves items out before `--limit` cuts each task to its first N. The record holds
    both, so a record made with `--limit`, or without `--decontam`, cannot back a published score.
    With several `--decontam` folders, the first is the store's scan and the union is left out.
    """
    manifest, items = tasks.read_set(a.set, a.tasks)
    decontam = None
    if a.decontam is not None:
        fp = a.store / "fingerprint.json"
        try:
            fingerprint = json.loads(fp.read_text())["fingerprint"] if fp.is_file() else None
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise DataMismatchError(f"{fp}: no readable fingerprint ({e})") from None
        items, decontam = tasks.read_decontam(a.decontam, manifest, items, tok_sha, fingerprint)
    if a.limit is not None:
        items = {t: its[: a.limit] for t, its in items.items()}
    return manifest, items, decontam


def _readout(a: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    make_parent_dirs(a.out, a.samples)
    c = export.checkpoint(a.ckpt)
    config = c.state["config"]
    cfg = scoring_config(from_keys(config["model"]))
    cfg = base_mask(cfg) if a.mask == "base" else cfg
    encode, tok_sha = encoder(a.store)
    manifest, items, decontam = _set_items(a, tok_sha)
    reqs = {t: requests_of(its, encode, a.seq_len, cfg.vocab_size) for t, its in items.items()}
    table = load_table(c, cfg) if cfg.table and a.table == "on" else None
    dtype = DTYPES[a.compute_dtype or config["compute_dtype"]]
    term = None if table is None else table_term_of(table, cfg.d_model, dtype)
    weights = {"raw": c.arrays("dense")}
    if (c.path / "ema.safetensors").is_file():
        weights["ema"] = c.arrays("ema")
    rec: dict[str, Any] = {"ckpt": str(c.path), "step": c.step, "set": str(a.set)}
    rec |= {"set_id": manifest.get("set_id"), "store": str(a.store), "tokenizer_sha256": tok_sha}
    rec |= {"seq_len": a.seq_len, "limit": a.limit, "decontam": decontam, "dtype": str(dtype)}
    rec |= {"table": "off" if table is None else "on", "shots": 0, "prefix": [SEP_ID]}
    if table is not None:
        rec["table_event"] = table.event
    if a.mask == "base":
        rec["mask"] = "base"
    samples: list[dict[str, Any]] = []
    runs = [("table" if table is not None else "off", term)] + (
        [("table_off", None)] if table else []
    )
    for name, p in weights.items():
        rec[name] = {}
        for kind, tm in runs:
            m, per = score_set(p, cfg, items, reqs, a.rows, dtype, tm)
            if kind == "table_off":
                rec[name]["table_off"] = m
            else:
                rec[name] |= m
            for t, its in items.items():
                for it, res in zip(its, per[t], strict=True):
                    row = {"task": t, "doc_id": it["doc_id"], "weights": name, "term": kind}
                    samples.append(row | {"ll": [r[0] for r in res], "greedy": [r[1] for r in res]})
    return rec, samples


def main(argv: Sequence[str] | None = None) -> int:
    """Score the checkpoint and print one JSON record; returns the exit code."""
    a = _parser().parse_args(argv)
    try:
        rec, samples = _readout(a)
    except ConfigError as e:
        sys.stderr.write(f"configuration error: {e}\n")
        return EXIT_CONFIG
    except DataMismatchError as e:
        sys.stderr.write(f"data error: {e}\n")
        return EXIT_DATA
    line = json.dumps(rec, sort_keys=True)
    if a.out is not None:
        a.out.write_text(line + "\n")
    if a.samples is not None:
        a.samples.write_text("".join(json.dumps(s, sort_keys=True) + "\n" for s in samples))
    sys.stdout.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
