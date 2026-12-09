"""The validation split cut from a run's unread text, and the fork's `--hold-out`.

A tiny run on a fixture store pins its pre-decay checkpoint; the split is cut from the end of its
first epoch, scored by the held-out readout, and kept out of a fork's pool. Everything runs at
tiny sizes on MLX's CPU device; no real data and no Metal.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np
import pytest

from akeratos import ckpt
from akeratos.data import valid
from akeratos.data.mixture import build_pool, unread_docs
from akeratos.data.packer import Packer
from akeratos.data.store import Split
from akeratos.errors import ConfigError
from akeratos.eval import heldout
from akeratos.train import entry, fork
from akeratos.train import valid as cut_cli
from tests.unit.test_fork import TABLE, B, T, V, base_run, run_fork, write_mix, write_split

mx.set_default_device(mx.cpu)
FINGERPRINT = "ab" * 32


@pytest.fixture(autouse=True)
def tf32_set(monkeypatch):
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")


def write_store(root: Path, fingerprint: str = FINGERPRINT) -> Path:
    """A store: a training split, `token_bytes.u16`, the root manifest and the fingerprint."""
    train = write_split(root / "train", 300, 0)
    tb = np.random.default_rng(5).integers(1, 5, size=V).astype("<u2")
    tb[:17] = 0
    (root / "token_bytes.u16").write_bytes(tb.tobytes())
    sha = hashlib.sha256(tb.tobytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps({"outputs": {"token_bytes_sha256": sha}}))
    (root / "fingerprint.json").write_text(json.dumps({"fingerprint": fingerprint}))
    return train


@pytest.fixture
def world(tmp_path):
    train = write_store(tmp_path / "store")
    chat = write_split(tmp_path / "chat", 60, 1, head=(1,))
    base = tmp_path / "base"
    assert base_run(base, train, "--pin-decay") == entry.EXIT_OK
    return tmp_path, train, chat, base


def cut(base: Path, train: Path, out: Path, *extra: str) -> int:
    args = ["--from", str(base), "--data", str(train), "--out", str(out)]
    args += ["--rows", str(B), "--seq-len", str(T), "--buffer", "4", *extra]
    return cut_cli.main(args)


def packer_at(path: Path, train: Path) -> Packer:
    flags = ["--from", "x", "--data", "x", "--out", "x", "--rows", str(B), "--seq-len", str(T)]
    a = cut_cli._parser().parse_args([*flags, "--buffer", "4"])
    return fork.run_packer(Split(train), ckpt.load(path), a, "train")


def pinned_packer(base: Path, train: Path) -> Packer:
    return packer_at(fork.pinned_checkpoint(base), train)


def set_epoch(state: Path, epoch: int) -> None:
    """Move a checkpoint's data epoch, as a run that wrapped would have it."""
    doc = json.loads(state.read_text())
    doc["state"]["source"]["epoch"] = epoch
    state.write_text(json.dumps(doc))


def record(out: Path) -> dict[str, Any]:
    return json.loads((out / valid.RECORD).read_text())


def files(path: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in sorted(path.iterdir())}


def test_the_cut_is_the_tail_of_the_epoch_and_nothing_the_run_read(world, capsys):
    tmp, train, _, base = world
    out = tmp / "valid"
    assert cut(base, train, out, "--docs", "20") == 0
    packer = pinned_packer(base, train)
    rest = packer.order[packer.cursor :]
    rec = record(out)
    assert rec["documents"] == [int(d) for d in rest[-20:]]
    seen = {int(d) for d in packer.order[: packer.cursor]} | set(packer.fit.docs())
    assert packer.cursor > 0
    assert not seen & set(rec["documents"])  # nothing read and nothing buffered
    split, store = Split(out), Split(train)
    assert len(split.lengths) == 20
    for i, d in enumerate(rec["documents"]):
        assert np.array_equal(split.read(i, 10_000), store.read(d, 10_000))
    lengths = store.lengths
    want = int(lengths[packer.fit.docs()].sum()) + int(lengths[rest[:-20]].sum())
    assert rec["unread_tokens_before"] == want
    assert rec["split"]["documents"] == 20
    assert rec["split"]["tokens"] == int(lengths[rec["documents"]].sum())
    assert rec["store"]["fingerprint"] == FINGERPRINT
    assert rec["pin_step"] == 4
    newest = ckpt.latest(base)
    assert newest is not None
    assert rec["newest"] == {"step": 6, "cursor": packer_at(newest, train).cursor}
    assert rec["order"]["packer_fingerprint"] == packer.fingerprint
    ids = np.asarray(rec["documents"], "<u8").tobytes()
    assert rec["documents_sha256"] == hashlib.sha256(ids).hexdigest()
    assert json.loads(capsys.readouterr().out)["split"]["documents"] == 20


def test_the_two_arms_cut_the_same_documents_into_the_same_bytes(world):
    tmp, train, _, base = world
    table = tmp / "table"
    assert base_run(table, train, "--pin-decay", *TABLE) == entry.EXIT_OK
    assert cut(base, train, tmp / "a", "--docs", "30") == 0
    assert cut(table, train, tmp / "b", "--docs", "30") == 0
    a, b = files(tmp / "a"), files(tmp / "b")
    assert {k: v for k, v in a.items() if k != valid.RECORD} == {
        k: v for k, v in b.items() if k != valid.RECORD
    }
    ra, rb = record(tmp / "a"), record(tmp / "b")
    assert ra["documents"] == rb["documents"]
    assert ra["pin"] != rb["pin"]
    # The same command again writes the same bytes.
    assert cut(base, train, tmp / "again", "--docs", "30") == 0
    assert files(tmp / "again") == a


def test_the_cut_refuses_what_it_cannot_cut(world, capsys):
    tmp, train, _, base = world
    unread = len(pinned_packer(base, train).order) - pinned_packer(base, train).cursor
    assert cut(base, train, tmp / "a", "--docs", str(unread)) == entry.EXIT_CONFIG
    assert cut(base, train, tmp / "b", "--docs", "0") == entry.EXIT_CONFIG
    assert "leaves no unread document before the cut" in capsys.readouterr().err
    full = tmp / "full"
    full.mkdir()
    (full / "x").write_text("x")
    assert cut(base, train, full, "--docs", "5") == entry.EXIT_CONFIG
    assert "is not an empty folder" in capsys.readouterr().err
    assert (full / "x").read_text() == "x"
    empty = tmp / "empty"
    empty.mkdir()
    assert cut(base, train, empty, "--docs", "5") == 0
    assert cut(base, train, tmp / "c", "--docs", "5", "--rows", "4") == entry.EXIT_CONFIG
    assert "is not the pinned run's split" in capsys.readouterr().err


def test_a_run_past_its_first_epoch_is_refused(world):
    _, train, _, _ = world
    packer = Packer(Split(train), 1, T, vocab=V, buffer=4, epochs=2)

    def first_epoch() -> None:
        while packer.epoch == 0:
            next(packer)

    with pytest.warns(UserWarning, match="data epoch 1"):
        first_epoch()
    with pytest.raises(ConfigError, match="data epoch 1"):
        valid.cut(packer, 5)


def test_the_command_refuses_a_pin_past_its_first_epoch(world, capsys):
    tmp, train, _, base = world
    set_epoch(fork.pinned_checkpoint(base) / "state.json", 1)
    assert cut(base, train, tmp / "v", "--docs", "5") == entry.EXIT_CONFIG
    assert "data epoch 1; it has read every document" in capsys.readouterr().err


def test_the_command_refuses_a_cut_the_decay_has_read_into(world, capsys):
    tmp, train, _, base = world
    newest = ckpt.latest(base)
    assert newest is not None
    pin, last = pinned_packer(base, train), packer_at(newest, train)
    assert last.cursor > pin.cursor + 1
    n = len(last.order) - last.cursor  # the newest checkpoint has read none of these
    assert cut(base, train, tmp / "ok", "--docs", str(n)) == 0
    assert cut(base, train, tmp / "v", "--docs", str(n + 1)) == entry.EXIT_CONFIG
    assert "pass fewer --docs" in capsys.readouterr().err
    assert not (tmp / "v").exists()
    set_epoch(newest / "state.json", 1)  # a decay that wrapped into the next epoch
    assert cut(base, train, tmp / "w", "--docs", "5") == entry.EXIT_CONFIG
    assert "pass fewer --docs" in capsys.readouterr().err


def test_the_command_names_a_split_with_no_manifest(world, capsys):
    tmp, _, _, base = world
    empty = tmp / "nothing"
    empty.mkdir()
    assert cut(base, empty, tmp / "v", "--docs", "5") == entry.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "configuration error" in err
    assert str(empty / "manifest.json") in err


def test_a_hold_out_check_refuses_a_packer_past_its_first_epoch(world):
    tmp, train, _, base = world
    assert cut(base, train, tmp / "v", "--docs", "5") == 0
    pin = pinned_packer(base, train)
    state = pin.state() | {"epoch": 1, "cursor": 0, "buffer": []}
    later = Packer(
        Split(train), B, T, vocab=V, data_seed=pin.data_seed, buffer=4, state=cast(Any, state)
    )
    held = valid.HoldOut.read(tmp / "v")
    held.check(train, pin)
    with pytest.raises(ConfigError, match="has read or buffered"):
        held.check(train, later)


def test_the_held_out_readout_scores_the_split_as_it_scores_a_store_heldout(world, capsys):
    tmp, train, _, base = world
    out = tmp / "valid"
    assert cut(base, train, out, "--docs", "25") == 0
    capsys.readouterr()
    # The same documents as a store's held-out split, with the root's token bytes.
    held = tmp / "store" / "heldout"
    held.mkdir()
    for name in ("000000.bin", "000000.idx", "000000.bytes", "manifest.json"):
        shutil.copyfile(out / name, held / name)
    reads = []
    for data in (out, held):
        args = ["--ckpt", str(base), "--data", str(data), "--seq-len", str(T), "--rows", "2"]
        assert heldout.main(args) == 0
        reads.append(json.loads(capsys.readouterr().out))
    a, b = reads
    assert a.pop("data") == str(out)
    assert b.pop("data") == str(held)
    assert a == b
    assert a["docs"] == 25
    assert a["bytes"] == record(out)["split"]["bytes"]


def hold_out_args(base: Path, mix: Path, out: Path, *extra: str):
    args = ["--from", str(base), "--mix", str(mix), "--out", str(out), "--rows", str(B)]
    return fork._parser().parse_args([*args, "--seq-len", str(T), "--buffer", "4", *extra])


def base_pool(a) -> np.ndarray:
    pin = ckpt.load(fork.pinned_checkpoint(a.base))
    f = fork._Fork(a, pin)
    pool = f.pool(a, pin, {c.name: Split(c.path) for c in f.comps})
    return pool.doc[pool.comp == 0]


def forge(out: Path, ids: list[int]) -> Path:
    """A record whose documents are `ids`, with their SHA-256."""
    rec = record(out)
    rec["documents"] = ids
    rec["documents_sha256"] = hashlib.sha256(np.asarray(ids, "<u8").tobytes()).hexdigest()
    (out / valid.RECORD).write_text(json.dumps(rec))
    return out


def test_a_hold_out_keeps_its_documents_out_of_the_pool(world, capsys):
    tmp, train, chat, base = world
    mix = write_mix(tmp / "mix.json", train, chat, share=0.3)
    plain = base_pool(hold_out_args(base, mix, tmp / "f"))
    # A hold-out of the first unread documents, which a short pool takes without it.
    assert cut(base, train, tmp / "v", "--docs", "5") == 0
    packer = pinned_packer(base, train)
    rest = {int(d) for d in packer.order[packer.cursor :]}
    first = [int(d) for d in plain if int(d) in rest][:3]  # the buffered ones come first
    held = forge(tmp / "v", first)
    pool = base_pool(hold_out_args(base, mix, tmp / "f", "--hold-out", str(held)))
    assert len(first) == 3
    assert not set(first) & {int(d) for d in pool}
    kept = [int(d) for d in plain if int(d) not in first]
    assert [int(d) for d in pool[: len(kept)]] == kept
    # A cut that leaves the pool too little unread text is refused, never pooled.
    newest = ckpt.latest(base)
    assert newest is not None
    last = packer_at(newest, train)
    most = len(last.order) - last.cursor  # all the decay leaves unread
    assert cut(base, train, tmp / "w", "--docs", str(most)) == 0
    long = ("--decay-steps", "3", "--hold-out", str(tmp / "w"))
    assert run_fork(base, mix, tmp / "g", *long) == entry.EXIT_CONFIG
    assert "unread tokens for a share" in capsys.readouterr().err
    # A hold-out of a read document, from another store, or not a record, is refused.
    read = int(pinned_packer(base, train).order[0])
    forge(tmp / "v", [read])
    assert run_fork(base, mix, tmp / "h", "--hold-out", str(tmp / "v")) == entry.EXIT_CONFIG
    assert "has read or buffered" in capsys.readouterr().err
    other = write_store(tmp / "other", fingerprint="cd" * 32)
    assert cut(base, other, tmp / "o", "--docs", "5") == 0
    assert run_fork(base, mix, tmp / "i", "--hold-out", str(tmp / "o")) == entry.EXIT_CONFIG
    assert "another store or split" in capsys.readouterr().err
    assert run_fork(base, mix, tmp / "j", "--hold-out", str(tmp)) == entry.EXIT_CONFIG
    assert "no readable valid.json" in capsys.readouterr().err
    # Another component on the base split would pool from its own order, held documents too.
    same = write_mix(tmp / "same.json", train, tmp / "store" / ".." / "store" / "train")
    assert run_fork(base, same, tmp / "k", "--hold-out", str(tmp / "w")) == entry.EXIT_CONFIG
    assert "only the mix's base component may read the base split" in capsys.readouterr().err
    assert run_fork(base, same, tmp / "l") == entry.EXIT_OK


def test_without_a_hold_out_the_record_and_pool_are_what_they_were(world):
    tmp, train, chat, base = world
    mix = write_mix(tmp / "mix.json", train, chat, share=0.3)
    out = tmp / "f"
    assert run_fork(base, mix, out) == entry.EXIT_OK
    pin = fork.pinned_checkpoint(base)
    sha = {p: hashlib.sha256((p / "manifest.json").read_bytes()).hexdigest() for p in (train, chat)}
    mixes = [
        {"name": "text", "path": str(train), "share": None, "reserved": [], "max_epochs": 4},
        {"name": "chat", "path": str(chat), "share": 0.3, "reserved": [1, 2], "max_epochs": 4},
    ]
    want = {
        "format": "metalforge.fork/v1",
        "pin": str(pin.resolve()),
        "pin_step": 4,
        "decay_steps": 1,
        "batch": {"rows": B, "seq_len": T, "buffer": 4},
        "mix": [m | {"manifest_sha256": sha[Path(m["path"])]} for m in mixes],
        "unmasked": [1, 2],
    }
    assert (out / "fork.json").read_text() == json.dumps(want, indent=1)
    assert json.loads((out / "run.json").read_text())["fork"] == want
    # The pool is the one built from the pinned packer's unread order, as before.
    a = hold_out_args(base, mix, tmp / "x")
    p = ckpt.load(pin)
    f = fork._Fork(a, p)
    splits = {c.name: Split(c.path) for c in f.comps}
    state = {k: v for k, v in p.state["source"].items() if k != "kind"}
    seed = int(p.state["config"]["data_seed"], 16)
    packer = Packer(splits["text"], B, T, vocab=V, data_seed=seed, buffer=4, state=cast(Any, state))
    tokens = f.sched.decay_steps * f.o.tokens_per_update
    want_pool = build_pool(
        f.comps, splits, unread_docs(packer), tokens, row=T + 1, data_seed=f.mix_seed, buffer=4
    )
    got = f.pool(a, p, splits)
    for field in ("comp", "doc", "lengths"):
        assert np.array_equal(getattr(got, field), getattr(want_pool, field))
    assert got.epochs == want_pool.epochs


def test_a_resume_with_another_hold_out_is_refused(world, capsys):
    tmp, train, chat, base = world
    mix = write_mix(tmp / "mix.json", train, chat, share=0.3)
    assert cut(base, train, tmp / "v", "--docs", "5") == 0
    assert cut(base, train, tmp / "w", "--docs", "6") == 0
    out = tmp / "f"
    held = ("--hold-out", str(tmp / "v"))
    assert run_fork(base, mix, out, "--decay-steps", "3", "--steps", "1", *held) == (
        entry.EXIT_STOPPED
    )
    rec = json.loads((out / "fork.json").read_text())["hold_out"]
    raw = (tmp / "v" / valid.RECORD).read_bytes()
    assert rec == {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "documents": 5,
        "documents_sha256": record(tmp / "v")["documents_sha256"],
    }
    other = ("--hold-out", str(tmp / "w"))
    assert run_fork(base, mix, out, "--decay-steps", "3", *other) == entry.EXIT_CONFIG
    assert run_fork(base, mix, out, "--decay-steps", "3") == entry.EXIT_CONFIG
    assert capsys.readouterr().err.count("['hold_out'] differ") == 2
    assert run_fork(base, mix, out, "--decay-steps", "3", *held) == entry.EXIT_OK


def test_a_path_override_is_recorded_beside_the_hold_out_and_resumes(world, capsys):
    tmp, train, chat, base = world
    mix = write_mix(tmp / "mix.json", train, chat, share=0.3)
    assert cut(base, train, tmp / "v", "--docs", "5") == 0
    out = tmp / "f"
    flags = ("--decay-steps", "3", "--hold-out", str(tmp / "v"), "--attn-path", "masked")
    assert run_fork(base, mix, out, *flags, "--steps", "1") == entry.EXIT_STOPPED
    rec = json.loads((out / "fork.json").read_text())
    assert rec["attn_path"] == "masked"
    assert rec["hold_out"]["documents"] == 5
    assert "loss_path" not in rec
    assert run_fork(base, mix, out, *flags[:-2]) == entry.EXIT_CONFIG  # the override left out
    assert "['attn_path'] differ" in capsys.readouterr().err
    assert run_fork(base, mix, out, *flags) == entry.EXIT_OK


def test_the_module_entry_starts_with_tf32_unset_and_loads_no_mlx_first():
    """`python -m akeratos.train.valid` turns TF32 off before anything imports MLX."""
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    code = "import sys; from akeratos.train import valid; print('mlx.core' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
    cmd = [sys.executable, "-m", "akeratos.train.valid", "--help"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("usage: python -m akeratos.train.valid")
