"""The blend of a mid-trained model M and its fine-tune C: (1 - A)·θ_M + A·θ_C, weight by weight.

θ_M is the weights the fine-tune started from, as C's `post` record names them: the base
checkpoint's raw weights or its EMA, with stage 1's marker rows (`run.marker_rows`) where the
base still masked ids 1 and 2. θ_C is C's raw weights. A = 0 writes θ_M and A = 1 writes θ_C byte for
byte; between them each weight is computed in float64 and rounded once.

C's record must name M's checkpoint by its absolute path and step. A recorded base that is a
relative path is refused, and so is a C fine-tuned from an export of M: an export's record keeps
only the folder name of the checkpoint it was made from, which cannot tell two runs apart, and a
fine-tune from an export names the export's folder, not M's checkpoint.

The table is frozen in fine-tuning, so M's and C's are the same bytes. The blend checks what the
records allow without reading the shards (the table configuration, the update event, `table.json`
and each table file's size), copies nothing, and links to C's table by its absolute path. The
blend reads that checkpoint's table, so it stops opening if the checkpoint is moved, deleted or
rotated away by C's run; `blend.json` says so in `table_note`.

`--out DIR` holds `blend.json` (`metalforge.blend/v1`: both sources as checkpoint path and step,
A, the table it reads and the SHA-256 of the weights) and one checkpoint, `ckpt-<C's step>/`,
with the blended `dense.safetensors`, a `state.json` that holds C's configuration, and `table`,
a link to C's checkpoint's table. So `DIR` opens wherever C opens, and `bake export
DIR/ckpt-<step>` ships `blend.json` as the run's log. The folder is written beside `DIR` and
renamed into place. Run as `python -m akeratos.post.blend`; MLX loads only after `tf32_off()`,
so the readers of checkpoints, the fine-tune's run and MLX are imported when the blend runs.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from akeratos.env import tf32_off
from akeratos.errors import ConfigError
from akeratos.post.sft import EXIT_CONFIG

if TYPE_CHECKING:
    from akeratos.ckpt import Checkpoint

FORMAT = "metalforge.blend/v1"
DENSE = "dense.safetensors"
Arrays = dict[str, Any]  # name -> mx.array or np.ndarray


_MLX_USERS = (
    "akeratos.ckpt",
    "akeratos.export",
    "akeratos.post.run",
    "mlx.core",
    "akeratos._compat.mlx_seam",
)


def _imported() -> list[Any]:
    """The modules of `_MLX_USERS`: each imports MLX, which reads MLX_ENABLE_TF32 once."""
    tf32_off()
    return [importlib.import_module(n) for n in _MLX_USERS]


def identity(c: Checkpoint) -> dict[str, Any]:
    """A checkpoint as the fork's and the fine-tune's records name one: its path and step."""
    return {"path": str(c.path.resolve()), "step": c.step}


def check_sources(
    m: Checkpoint, c: Checkpoint, files: tuple[dict[str, int], dict[str, int]], table_dir: str
) -> dict[str, Any]:
    """C's `post` record, once it shows C was fine-tuned from M; refuse otherwise.

    `files` are M's and C's `state.json` file lists.
    """
    post: dict[str, Any] | None = c.state["config"].get("post")
    if post is None:
        raise ConfigError(f"{c.path}: not a fine-tune; its run records no `post`")
    named = Path(post["base"])
    if not named.is_absolute():
        raise ConfigError(
            f"{c.path} records its base as {post['base']!r}, not an absolute path, so it cannot "
            "say which run's checkpoint it started from (an export of a fine-tune, or one "
            "fine-tuned from an export, records only a folder name)"
        )
    if named.resolve() != m.path.resolve() or post["base_step"] != m.step:
        raise ConfigError(
            f"{c.path} was fine-tuned from {post['base']} at step {post['base_step']}, "
            f"not from {m.path} at step {m.step}"
        )
    tables = [x.state["config"].get("table") for x in (m, c)]
    events = [x.state.get("table_event") for x in (m, c)]
    shards = [{n: s for n, s in f.items() if n.startswith(f"{table_dir}/")} for f in files]
    record = f"{table_dir}/table.json"
    same_record = all((x.path / record).is_file() for x in (m, c)) and (
        (m.path / record).read_bytes() == (c.path / record).read_bytes()
    )
    if tables[0] != tables[1] or events[0] != events[1] or shards[0] != shards[1]:
        raise ConfigError(f"{c.path}: its table is not {m.path}'s, which fine-tuning froze")
    if tables[0] and not same_record:
        raise ConfigError(f"{c.path}: its table.json is not {m.path}'s, which fine-tuning froze")
    return post


def mix(start: Arrays, final: Arrays, alpha: float) -> dict[str, np.ndarray]:
    """(1 - alpha)·start + alpha·final per FP32 weight, in float64 and rounded once.

    Alpha 0 and 1 return the FP32 values of `start` and `final` as they are.
    """
    a = {k: np.asarray(v) for k, v in start.items()}
    b = {k: np.asarray(v) for k, v in final.items()}
    if set(a) != set(b) or any(a[k].shape != b[k].shape for k in a):
        raise ConfigError("the fine-tune holds other weights than its base")
    if any(w.dtype != np.float32 for w in (*a.values(), *b.values())):
        raise ConfigError("a blend reads FP32 weights")
    if alpha in (0, 1):
        return a if alpha == 0 else b
    return {
        k: ((1 - alpha) * a[k].astype(np.float64) + alpha * b[k].astype(np.float64)).astype(
            np.float32
        )
        for k in sorted(a)
    }


def blend(base: Path, chat: Path, alpha: float, out: Path) -> dict[str, Any]:
    """Write the blend of `base` (M) and `chat` (C) at `alpha` to the new folder `out`.

    Returns the `blend.json` record.
    """
    if not 0 <= alpha <= 1:
        raise ConfigError(f"--alpha {alpha}: a blend's alpha lies in [0, 1]")
    if out.exists() or out.is_symlink():
        raise ConfigError(f"{out} exists; a blend goes to a new folder")
    ck, ex, run, mx, seam = _imported()
    m, c = ck.find(base), ck.find(chat)
    for path, found in ((base, m), (chat, c)):
        if found is None:
            raise ConfigError(f"{path}: no complete checkpoint")
    files = tuple(json.loads((x.path / ck.STATE).read_text())["files"] for x in (m, c))
    post = check_sources(m, c, files, run.TABLE_DIR)
    start = run.base_weights(m, post["weights"])
    if post["stage"] == 1:  # as `SFTRun` starts stage 1
        start = run.marker_rows(start, run.untrained_markers(m))
    weights = mix(start, c.arrays("dense"), alpha)
    tmp = out.parent / f".tmp-{out.name}"
    shutil.rmtree(tmp, ignore_errors=True)  # an interrupted blend's
    at = tmp / f"{ck.PREFIX}{c.step:08d}"
    at.mkdir(parents=True)
    seam.save_safetensors(at / DENSE, {k: mx.array(v) for k, v in weights.items()})
    listed = {DENSE: (at / DENSE).stat().st_size}
    record: dict[str, Any] = {"format": FORMAT, "base": identity(m) | {"weights": post["weights"]}}
    record |= {"chat": identity(c), "alpha": alpha, "table": None}
    if c.state["config"].get("table"):
        table = str((c.path / run.TABLE_DIR).resolve())
        (at / run.TABLE_DIR).symlink_to(table, target_is_directory=True)
        listed |= {n: s for n, s in files[1].items() if n.startswith(f"{run.TABLE_DIR}/")}
        record["table"] = table
        # No path in the note: `bake export` ships this record and cuts only whole-path values.
        record["table_note"] = (
            "The blend reads the table of the fine-tune's checkpoint, named in `table`, through "
            "a link and copies none of it, so it stops opening if that checkpoint is moved, "
            "deleted or rotated away."
        )
    state = {k: c.state[k] for k in ("config", "table_event") if k in c.state}
    doc = {"format": ck.FORMAT, "step": c.step, "files": listed, "state": state}
    (at / ck.STATE).write_text(json.dumps(doc))
    record["sha256"] = {f"{at.name}/{DENSE}": ex.file_sha256(at / DENSE)}
    (tmp / ex.BLEND).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tmp.rename(out)
    return record


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m akeratos.post.blend",
        description="Blend a fine-tune C with the weights it started from: (1 - A)·M + A·C.",
        allow_abbrev=False,
    )
    p.add_argument("--base", type=Path, required=True, metavar="M", help="the fine-tune's base")
    p.add_argument("--chat", type=Path, required=True, metavar="C", help="the fine-tune")
    p.add_argument("--alpha", type=float, required=True, metavar="A", help="C's share, in [0, 1]")
    p.add_argument("--out", type=Path, required=True, metavar="DIR", help="the new blend folder")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Write the blend and print its record; returns the exit code."""
    a = _parser().parse_args(argv)
    try:
        tf32_off()
        rec = blend(a.base, a.chat, a.alpha, a.out)
    except ConfigError as e:
        sys.stderr.write(f"configuration error: {e}\n")
        return EXIT_CONFIG
    sys.stdout.write(json.dumps(rec, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
