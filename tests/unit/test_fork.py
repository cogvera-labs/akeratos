"""The cool-down fork from a pinned pre-decay checkpoint.

A tiny run on a store split pins its pre-decay checkpoint, then the fork branches it on a mix
of its unread text and a small chat set on ids 1 and 2.
Everything runs at tiny sizes on MLX's CPU device; no real data and no Metal.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from akeratos import ckpt
from akeratos.data.mixture import FORMAT
from akeratos.train import entry, fork
from akeratos.train.loop import Run
from akeratos.train.saver import Checkpointer
from tests.fakes.clock import FakeClock

mx.set_default_device(mx.cpu)
V, B, T = 512, 2, 16
STEPS, PIN = 6, 4  # 20% decay of 6 steps: D = 2, so the decay and the pin start at step 4
TINY_KEYS = [
    "table=false",
    "d_model=64",
    "n_layers=2",
    "n_heads=2",
    "head_dim=32",
    "n_kv_heads=1",
    "ffn=128",
    f"vocab_size={V}",
    "window=16",
    "param.kind=sp",
]
TABLE = [
    "--model=table=true",
    f"--table=params={4096 * 64}",
    f"--table=max_shard_elements={1024 * 64}",
]
VARY = ("step_s", "tokens_per_s", "stall", "active_bytes", "peak_bytes", "cache_bytes")


@pytest.fixture(autouse=True)
def tf32_set(monkeypatch):
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")


def write_split(path, n, seed, head=()):
    """A one-shard store split of `n` documents `[0] + head + ids`."""
    rng = np.random.default_rng(seed)
    docs = [[0, *head, *rng.integers(17, V, int(rng.integers(5, 50)))] for _ in range(n)]
    path.mkdir(parents=True)
    body = np.concatenate(docs).astype("<u2")
    body.tofile(path / "000000.bin")
    np.concatenate([[0], np.cumsum([len(d) for d in docs])]).astype("<u8").tofile(
        path / "000000.idx"
    )
    m = {"dtype": "uint16", "eos": 0, "vocab": V, "shards": ["000000.bin"], "tokens": [len(body)]}
    m |= {"documents": [n], "sep_position": "start"}
    (path / "manifest.json").write_text(json.dumps(m))
    return path


def base_run(out, data, *extra):
    args = ["--data", str(data), "--tokens", str(STEPS * B * T), "--rows", str(B)]
    args += ["--seq-len", str(T), "--out", str(out), "--compute-dtype", "float32", "--buffer", "4"]
    args += [f"--model={k}" for k in TINY_KEYS]
    args += ["--recipe=lr.warmup=1", "--recipe=param.kind=sp", "--recipe=opt.decay_ind=0.0"]
    args += ["--print-every", "0", "--ckpt-every", "1", "--keep", "1", *extra]
    return entry.main(args, Run, Checkpointer, FakeClock())


def run_fork(base, mix, out, *extra):
    args = ["--from", str(base), "--mix", str(mix), "--out", str(out), "--rows", str(B)]
    args += ["--seq-len", str(T), "--buffer", "4", "--print-every", "0", "--ckpt-every", "1"]
    return fork.main([*args, *extra], Run, Checkpointer, FakeClock())


def write_mix(path, text, chat, share=0.1, reserved=(1, 2)):
    comps = [
        {"name": "text", "path": str(text), "base": True},
        {"name": "chat", "path": str(chat), "share": share, "reserved": list(reserved)},
    ]
    path.write_text(json.dumps({"format": FORMAT, "components": comps}))
    return path


@pytest.fixture
def setup(tmp_path):
    text = write_split(tmp_path / "text", 300, 0)
    chat = write_split(tmp_path / "chat", 60, 1, head=(1,))
    return tmp_path, text, chat, write_mix(tmp_path / "mix.json", text, chat, share=0.3)


def digest(path: Path) -> dict[str, str]:
    return {
        str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(path.rglob("*"))
        if f.is_file()
    }


def newest(out):
    path = ckpt.latest(out)
    assert path is not None
    return path


def final_state(out):
    path = ckpt.latest(out)
    assert path is not None
    c = ckpt.load(path)
    arrays = {
        f"{f.stem}/{k}": np.array(v)
        for f in sorted(c.path.glob("*.safetensors"))
        for k, v in c.arrays(f.stem).items()
    }
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    return c.step, arrays, c.state, [{k: v for k, v in x.items() if k not in VARY} for x in lines]


@pytest.mark.parametrize("table", [False, True])
def test_a_fork_branches_the_pin_on_the_mix_and_leaves_the_pin_alone(setup, capsys, table):
    tmp, text, _, mix = setup
    base = tmp / "base"
    assert base_run(base, text, "--pin-decay", *(TABLE if table else ())) == entry.EXIT_OK
    (pin,) = [p for p in ckpt.checkpoints(base) if ckpt.pinned(p)]
    assert pin.name == f"ckpt-{PIN:08d}"
    before, listing = digest(base), sorted(p.name for p in base.iterdir())
    out = tmp / "fork"
    assert run_fork(base, mix, out, "--decay-steps", "3") == entry.EXIT_OK
    assert digest(base) == before  # the pinned checkpoint and the run are only read
    assert sorted(p.name for p in base.iterdir()) == listing
    c = ckpt.load(newest(out))
    assert c.step == PIN + 3
    model = c.state["config"]["model"]
    assert model["masked_ids"] == list(range(3, 17))  # ids 1 and 2 are trained in the cool-down
    assert c.state["source"]["kind"] == "mix"
    used = c.state["source"]["mix_used"]
    assert used["chat"] > 0
    assert used["text"] > used["chat"]
    assert ((c.path / "table").is_dir()) == table
    man = json.loads((out / "run.json").read_text())
    assert man["schedule"]["steps"] == PIN + 3
    assert man["schedule"]["decay_steps"] == 3
    assert man["fork"]["pin"] == str(pin.resolve())
    assert man["fork"]["unmasked"] == [1, 2]
    assert man["fork"]["format"] == json.loads((out / "fork.json").read_text())["format"]
    assert fork.FORMAT == "metalforge.fork/v1"
    assert (
        man["fork"]["mix"][1]["manifest_sha256"]
        == hashlib.sha256((tmp / "chat" / "manifest.json").read_bytes()).hexdigest()
    )
    assert set(man["pool"]) == {"text", "chat"}
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [x["step"] for x in lines] == [PIN, PIN + 1, PIN + 2]
    assert "forked from" in capsys.readouterr().err
    # Everything but the unmasked ids is the pin's configuration.
    pinned = ckpt.load(pin).state["config"]
    assert {k: v for k, v in c.state["config"].items() if k != "model"} == {
        k: v for k, v in pinned.items() if k != "model"
    }
    assert {k: v for k, v in model.items() if k != "masked_ids"} == {
        k: v for k, v in pinned["model"].items() if k != "masked_ids"
    }


def test_the_fork_starts_from_the_pinned_weights_and_step(setup):
    tmp, text, _, mix = setup
    base = tmp / "base"
    assert base_run(base, text, "--pin-decay") == entry.EXIT_OK
    (pin,) = [p for p in ckpt.checkpoints(base) if ckpt.pinned(p)]
    seen = {}

    class Spy(Run):
        def train(self, until=None, on_step=None):
            seen["step"] = self.step_no
            seen["params"] = {k: np.array(v) for k, v in self.stepper.params.items()}
            seen["sched"] = self.sched
            return super().train(until, on_step)

    args = ["--from", str(base), "--mix", str(mix), "--out", str(tmp / "f"), "--rows", str(B)]
    args += ["--seq-len", str(T), "--buffer", "4", "--print-every", "0"]
    assert fork.main(args, Spy, Checkpointer, FakeClock()) == entry.EXIT_OK
    dense = ckpt.load(pin).arrays("dense")
    assert seen["step"] == PIN
    assert [k for k in dense if not np.array_equal(np.array(dense[k]), seen["params"][k])] == []
    assert seen["sched"].decay_start() == PIN
    assert seen["sched"].steps == PIN + 1  # D defaults to 20% of the pinned step


def test_a_stopped_fork_resumes_bitwise(setup):
    tmp, text, _, mix = setup
    base = tmp / "base"
    assert base_run(base, text, "--pin-decay") == entry.EXIT_OK
    whole, cut = tmp / "whole", tmp / "cut"
    assert run_fork(base, mix, whole, "--decay-steps", "3") == entry.EXIT_OK
    assert run_fork(base, mix, cut, "--decay-steps", "3", "--steps", "1") == entry.EXIT_STOPPED
    assert ckpt.load(newest(cut)).step == PIN + 1
    assert run_fork(base, mix, cut, "--decay-steps", "3") == entry.EXIT_OK
    a, b = final_state(whole), final_state(cut)
    assert a[0] == b[0]
    assert [k for k in a[1] if not np.array_equal(a[1][k], b[1][k])] == []
    assert a[2] == b[2]
    assert a[3] == b[3]


def test_the_fork_refuses_what_it_cannot_branch(setup, capsys):
    tmp, text, chat, mix = setup
    base, unpinned = tmp / "base", tmp / "unpinned"
    assert base_run(base, text, "--pin-decay") == entry.EXIT_OK
    assert base_run(unpinned, text) == entry.EXIT_OK
    assert run_fork(base, mix, base) == entry.EXIT_CONFIG
    assert run_fork(unpinned, mix, tmp / "a") == entry.EXIT_CONFIG
    assert run_fork(base, mix, tmp / "b", "--rows", "4") == entry.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "the fork writes elsewhere" in err
    assert "0 pinned checkpoints; a fork needs exactly one (run it with --pin-decay)" in err
    assert "is not the pinned run's split" in err
    # A rerun with another mix or decay length is another branch, so it needs another --out.
    c = tmp / "c"
    assert run_fork(base, mix, c, "--decay-steps", "3", "--steps", "1") == entry.EXIT_STOPPED
    other = write_mix(tmp / "other.json", text, chat, share=0.2)
    assert run_fork(base, other, c, "--decay-steps", "3") == entry.EXIT_CONFIG
    assert run_fork(base, mix, c, "--decay-steps", "2") == entry.EXIT_CONFIG
    assert "records another branch" in capsys.readouterr().err
    # A synthetic run has no store order to continue.
    synth = tmp / "synth"
    assert base_run(synth, "synthetic", "--pin-decay") == entry.EXIT_OK
    assert run_fork(synth, mix, tmp / "d") == entry.EXIT_CONFIG
    assert "source is 'synthetic', not 'packed'" in capsys.readouterr().err


def test_a_reserved_id_the_mix_does_not_name_is_a_data_error(setup, capsys):
    tmp, text, _, _ = setup
    base = tmp / "base"
    assert base_run(base, text, "--pin-decay") == entry.EXIT_OK
    stray = write_split(tmp / "stray", 60, 2, head=(3,))
    mix = write_mix(tmp / "stray.json", text, stray, reserved=(1, 2))
    assert run_fork(base, mix, tmp / "e") == entry.EXIT_DATA
    assert "mix component 'chat'" in capsys.readouterr().err


def test_the_module_entry_starts_with_tf32_unset_and_loads_no_mlx_first():
    """`python -m akeratos.train.fork` turns TF32 off before anything imports MLX."""
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    cmd = [sys.executable, "-m", "akeratos.train.fork", "--help"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("usage: python -m akeratos.train.fork")


def test_fork_path_overrides_record_and_refuse_mismatch_on_resume(setup, capsys):
    tmp, text, _, mix = setup
    base, out = tmp / "base", tmp / "fork_override"
    assert base_run(base, text, "--pin-decay") == entry.EXIT_OK
    rc = run_fork(base, mix, out, "--attn-path", "masked", "--loss-path", "chunked")
    assert rc == entry.EXIT_OK
    fork_rec = json.loads((out / "fork.json").read_text())
    run_rec = json.loads((out / "run.json").read_text())
    assert run_rec["config"]["model"]["attn_path"] == "masked"
    assert run_rec["config"]["model"]["loss_path"] == "chunked"
    assert fork_rec["attn_path"] == "masked"
    assert fork_rec["loss_path"] == "chunked"
    assert run_fork(base, mix, out, "--attn-path", "fused") == entry.EXIT_CONFIG
    assert "attn_path" in capsys.readouterr().err
