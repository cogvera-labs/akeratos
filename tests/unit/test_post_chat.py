"""`bake chat` (`akeratos/post/chat.py`) and the weight blend (`akeratos/post/blend.py`).

Both read a real stage-1 fine-tune of `test_post_sft.py`'s tiny table-on base, with a word-level
tokenizer of the model's 512 ids (`test_export.py`'s).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from argparse import Namespace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from akeratos import ckpt, cli, export
from akeratos.data.chat import IM_END, render
from akeratos.errors import ConfigError
from akeratos.eval import heldout, mc
from akeratos.infer import greedy
from akeratos.post import blend, chat, decode, sample, sft
from akeratos.train.saver import Checkpointer
from tests.fakes.clock import FakeClock
from tests.unit.test_export import WORDS, tokenizer
from tests.unit.test_heldout import docs_for
from tests.unit.test_heldout import write_store as heldout_store
from tests.unit.test_mc import items_for, write_set
from tests.unit.test_mc import write_store as mc_store
from tests.unit.test_post_sft import (
    STARTED,
    STEP_TOKENS,
    StartSpy,
    base_run,
    newest,
    sft_args,
    store,
)

T = 32


class Runs:
    """The base run, its fine-tune, the weights the fine-tune started from and the files."""

    def __init__(self, root: Path) -> None:
        self.base = base_run(root / "base")
        self.data = data = store(root / "train")
        STARTED.clear()
        argv = sft_args(self.base, data, root / "sft", 4 * STEP_TOKENS, "--rate", "1")
        assert sft.main(argv, StartSpy, Checkpointer, clock=FakeClock()) == 0
        self.started = dict(STARTED)
        self.sft = root / "sft"
        STARTED.clear()
        argv = sft_args(self.base, data, root / "sft-ema", 2 * STEP_TOKENS, "--rate", "1")
        assert sft.main([*argv, "--weights", "ema"], StartSpy, Checkpointer, FakeClock()) == 0
        self.started_ema = dict(STARTED)
        self.sft_ema = root / "sft-ema"
        self.tok = tokenizer(root / "tokenizer.json", WORDS)
        (root / "LICENSE").write_text("Apache License, Version 2.0\n")
        (root / "NOTICE").write_text("A fixture NOTICE\n")
        self.files = {"tokenizer": self.tok, "licence": root / "LICENSE", "notice": root / "NOTICE"}
        self.chat = root / "chat-export"
        export.export(newest(self.sft).path, self.chat, **self.files)
        self.plain = root / "base-export"
        export.export(newest(self.base).path, self.plain, **self.files)


@pytest.fixture(autouse=True)
def tf32_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Runs:
    with pytest.MonkeyPatch.context() as m:  # module scope runs before the autouse fixture
        m.setenv("MLX_ENABLE_TF32", "0")
        return Runs(tmp_path_factory.mktemp("runs"))


def args(**kw: object) -> Namespace:
    keys = {"max_tokens": 4, "temperature": 0.0, "top_p": 1.0, "seed": 0}
    return Namespace(**(keys | kw))


def bake(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    got = capsys.readouterr()
    return code, got.out, got.err


# ---- bake chat ---------------------------------------------------------------------------------


def test_each_turn_feeds_the_model_renders_ids_and_continues_the_cache(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    fed: list[list[int]] = []
    starts: list[int] = []
    read, start = chat.Chat.read, decode.Model.start

    def spy_read(self: chat.Chat, ids: list[int]) -> decode.Cache:
        fed.append(list(ids))
        return read(self, ids)

    def spy_start(self: decode.Model, ids: list[int]) -> decode.Cache:
        starts.append(len(ids))
        return start(self, ids)

    monkeypatch.setattr(chat.Chat, "read", spy_read)
    monkeypatch.setattr(decode.Model, "start", spy_start)
    e = chat.load(runs.chat)
    c = chat.Chat(e, args(), io.StringIO())
    for text in ("w20 w21", "w22", "w23 w24"):
        c.turn(text, io.StringIO())
    assert [m["role"] for m in c.messages] == ["user", "assistant"] * 3  # three answers
    for k in range(3):
        # The conversation so far, through this turn's answer: what was fed, then the answer.
        so_far = render(c.messages[: 2 * k + 2], e.encode).ids.tolist()
        assert fed[k] + e.encode(c.messages[2 * k + 1]["content"]) + [IM_END] == so_far, k
    assert len(starts) == 1  # each later turn continued the cache


def test_one_answer_is_greedys_at_temperature_0(
    runs: Runs, capsys: pytest.CaptureFixture[str]
) -> None:
    e = export.load(runs.chat)
    want = greedy(e.params, e.cfg, e.context("w20 w21"), 4, table=e.table)
    assert want.ids  # the tiny model answers something
    text = e.tokenizer.decode(list(want.ids)) + "\n"
    flags = ["--prompt", "w20 w21", "--max-tokens", "4", "--temperature", "0"]
    assert bake(["chat", str(runs.chat), *flags], capsys) == (0, text, "")
    assert bake(["generate", str(runs.chat), *flags[:4]], capsys) == (0, text, "")
    run = ["chat", str(runs.sft), "--tokenizer", str(runs.tok), *flags]
    assert bake(run, capsys) == (0, text, "")  # the run folder, before any export
    sampled = bake(["chat", str(runs.chat), "--prompt", "w20 w21"], capsys)
    assert sampled[0] == 0
    assert bake(["chat", str(runs.chat), "--prompt", "w20 w21"], capsys) == sampled  # seed 0


@pytest.mark.parametrize(
    ("flag", "value"), [("--top-p", "0"), ("--top-p", "1.5"), ("--temperature", "-1")]
)
def test_a_bad_sampling_flag_is_refused_before_the_model_loads(
    flag: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = bake(["chat", str(tmp_path / "none"), "--prompt", "w20", flag, value], capsys)
    assert (code, out) == (78, "")
    assert err.startswith(f"configuration error: {flag} {value}")
    assert "none" not in err  # refused before the model is looked for


def test_chat_refuses_a_base_model_and_a_tokenizer_of_another_vocabulary(
    runs: Runs, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = bake(["chat", str(runs.plain), "--prompt", "w20"], capsys)
    assert (code, out) == (78, "")
    assert "base model" in err
    assert "bake generate" in err
    small = tokenizer(tmp_path / "small.json", WORDS[:100])
    code, _, err = bake(
        ["chat", str(runs.sft), "--tokenizer", str(small), "--prompt", "w20"], capsys
    )
    assert code == 78
    assert "vocabulary" in err


def test_the_oldest_exchange_goes_when_the_context_is_full(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat, "Model", partial(decode.Model, limit=40))
    err = io.StringIO()
    c = chat.Chat(chat.load(runs.chat), args(), err)
    long = " ".join(f"w{i}" for i in range(20, 32))  # 12 words: 18 ids with the frame
    c.turn(long, io.StringIO())
    assert len(c.messages) == 2
    c.turn(long, io.StringIO())
    assert err.getvalue().count("oldest exchange is dropped") == 1
    assert [m["content"] for m in c.messages][::2] == [long]
    assert c.cache is not None
    assert len(c.cache.ids) <= 40
    # A message that cannot fit alone leaves the history and stderr as they were.
    before, said = list(c.messages), err.getvalue()
    with pytest.raises(ConfigError, match="context"):
        c.turn(" ".join(f"w{i}" for i in range(20, 60)), io.StringIO())
    assert c.messages == before
    assert err.getvalue() == said


def test_an_answer_that_reads_back_as_a_reserved_id_is_dropped(
    runs: Runs, monkeypatch: pytest.MonkeyPatch
) -> None:
    show = chat.show
    answers = iter(["w30 <|im_end|> w31"])

    def spelled(tokens: list[int], decode_: chat.Decode, out: io.StringIO) -> str:
        return next(answers, None) or show(tokens, decode_, out)

    monkeypatch.setattr(chat, "show", spelled)
    err = io.StringIO()
    c = chat.Chat(chat.load(runs.chat), args(), err)
    c.turn("w20", io.StringIO())
    assert c.messages == []
    assert "reserved token" in err.getvalue()
    assert "exchange is dropped" in err.getvalue()
    c.turn("w22", io.StringIO())  # the conversation goes on
    assert [m["role"] for m in c.messages] == ["user", "assistant"]


def test_a_conversation_through_stdin(
    runs: Runs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    flags = ["--temperature", "0", "--max-tokens", "4"]
    one = bake(["chat", str(runs.chat), "--prompt", "w20 w21", *flags], capsys)[1]
    two = bake(["chat", str(runs.chat), "--prompt", "w22", *flags], capsys)[1]
    # /reset makes the second answer a fresh conversation's; the empty line ends it.
    monkeypatch.setattr("sys.stdin", io.StringIO("w20 w21\n/reset\nw22\n\nw23\n"))
    code, out, _ = bake(["chat", str(runs.chat), *flags], capsys)
    assert code == 0
    assert out == one + two + "\n"
    monkeypatch.setattr("sys.stdin", io.StringIO("w20 <|im_end|>\nw22\n"))
    code, out, err = bake(["chat", str(runs.chat), *flags], capsys)
    assert code == 0
    assert "reserved" in err
    assert out == "\n" + two + "\n"


def test_an_answer_never_prints_half_a_character() -> None:
    text = {(5,): "a�", (5, 6): "aé", (5, 6, 7): "aé b"}
    writes: list[str] = []

    class Out(io.StringIO):
        def write(self, s: str) -> int:
            writes.append(s)
            return len(s)

    got = chat.show([5, 6, 7], lambda ids: text[tuple(ids)], Out())
    assert got == "aé b"
    assert "".join(writes) == "aé b"
    assert not any("�" in w for w in writes)


# ---- the blend --------------------------------------------------------------------------------


def dense(path: Path) -> dict[str, np.ndarray]:
    return {k: np.array(v) for k, v in ckpt.load(path).arrays("dense").items()}


def blended(runs: Runs, alpha: float, out: Path) -> Path:
    argv = ["--base", str(runs.base), "--chat", str(runs.sft), "--alpha", str(alpha)]
    assert blend.main([*argv, "--out", str(out)]) == 0
    found = ckpt.latest(out)
    assert found is not None
    return found


def test_alpha_0_and_1_are_the_sources_bit_for_bit_and_a_half_is_the_mean(
    runs: Runs, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    final = dense(newest(runs.sft).path)
    for alpha, want in ((0.0, runs.started), (1.0, final)):
        got = dense(blended(runs, alpha, tmp_path / f"a{alpha}"))
        assert set(got) == set(want)
        assert all(got[k].tobytes() == want[k].tobytes() for k in got)
    # A fine-tune that started from the base's EMA: alpha 0 is that EMA, marker rows reset.
    capsys.readouterr()
    argv = ["--base", str(runs.base), "--chat", str(runs.sft_ema), "--alpha", "0"]
    assert blend.main([*argv, "--out", str(tmp_path / "ema")]) == 0
    assert json.loads(capsys.readouterr().out)["base"]["weights"] == "ema"
    found = ckpt.latest(tmp_path / "ema")
    assert found is not None
    got = dense(found)
    assert all(got[k].tobytes() == runs.started_ema[k].tobytes() for k in got)
    raw = dense(newest(runs.base).path)
    assert any(not np.array_equal(raw[k], runs.started_ema[k]) for k in raw)  # not the raw
    half = dense(blended(runs, 0.5, tmp_path / "half"))
    for k, a in runs.started.items():
        mean = (0.5 * a.astype(np.float64) + 0.5 * final[k].astype(np.float64)).astype(np.float32)
        assert half[k].tobytes() == mean.tobytes(), k
    assert any(not np.array_equal(runs.started[k], final[k]) for k in final)  # a real fine-tune
    capsys.readouterr()


def test_the_blend_folder_links_the_frozen_table_and_its_bytes_repeat(
    runs: Runs, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    at = blended(runs, 0.75, tmp_path / "one")
    rec = json.loads(capsys.readouterr().out)
    c, m = newest(runs.sft), newest(runs.base)
    assert rec == json.loads((tmp_path / "one" / "blend.json").read_text())
    assert rec["format"] == "metalforge.blend/v1"
    assert rec["alpha"] == 0.75
    assert rec["chat"] == {"path": str(c.path.resolve()), "step": c.step}
    assert rec["base"] == {"path": str(m.path.resolve()), "step": m.step, "weights": "raw"}
    assert rec["table"] == str((c.path / "table").resolve())
    assert "stops opening if that checkpoint is moved, deleted" in rec["table_note"]
    assert (at / "table").is_symlink()
    held = [p for root, _, names in os.walk(tmp_path / "one") for p in names]
    assert sorted(held) == ["blend.json", "dense.safetensors", "state.json"]  # no table copied
    again = blended(runs, 0.75, tmp_path / "two")
    for name in ("dense.safetensors", "state.json"):
        assert (again / name).read_bytes() == (at / name).read_bytes()
    one, two = ((tmp_path / d / "blend.json").read_text() for d in ("one", "two"))
    assert one == two
    assert not list(tmp_path.glob(".tmp-*"))


def test_the_blend_refuses_what_it_cannot_blend(
    runs: Runs, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def refused(base: Path, chat_run: Path, alpha: str, out: Path, why: str) -> None:
        argv = ["--base", str(base), "--chat", str(chat_run), "--alpha", alpha, "--out", str(out)]
        assert blend.main(argv) == blend.EXIT_CONFIG
        assert why in capsys.readouterr().err
        assert not out.exists() or out == runs.sft

    for alpha in ("-0.1", "1.5", "nan"):
        refused(runs.base, runs.sft, alpha, tmp_path / "x", "[0, 1]")
    refused(runs.base, runs.sft, "0.5", runs.sft, "exists")
    refused(runs.base, runs.base, "0.5", tmp_path / "x", "not a fine-tune")
    refused(runs.sft, runs.sft, "0.5", tmp_path / "x", "was fine-tuned from")
    other = tmp_path / "other"
    shutil.copytree(runs.sft, other)
    doc = json.loads((newest(other).path / ckpt.STATE).read_text())
    doc["state"]["table_event"] += 1
    (newest(other).path / ckpt.STATE).write_text(json.dumps(doc))
    refused(runs.base, other, "0.5", tmp_path / "x", "table")
    m = newest(runs.base).path
    elsewhere = recorded(runs.sft, tmp_path / "step", str(m.parent / "ckpt-00000099"), 99)
    refused(runs.base, elsewhere, "0.5", tmp_path / "x", "was fine-tuned from")
    relative = recorded(runs.sft, tmp_path / "relative", m.name, newest(runs.base).step)
    refused(runs.base, relative, "0.5", tmp_path / "x", "not an absolute path")


def recorded(run: Path, at: Path, base: str, step: int) -> Path:
    """A copy of the fine-tune `run` whose record names `base` at `step` as its base."""
    shutil.copytree(run, at)
    path = newest(at).path / ckpt.STATE
    doc = json.loads(path.read_text())
    doc["state"]["config"]["post"] |= {"base": base, "base_step": step}
    path.write_text(json.dumps(doc))
    return at


def test_a_blend_whose_table_is_gone_says_so(
    runs: Runs, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    moved = tmp_path / "sft"
    shutil.copytree(runs.sft, moved)
    argv = ["--base", str(runs.base), "--chat", str(moved), "--alpha", "0.5"]
    assert blend.main([*argv, "--out", str(tmp_path / "w")]) == 0
    shutil.rmtree(moved)
    split = heldout_store(tmp_path / "store", docs_for(15, 4))
    capsys.readouterr()
    assert heldout.main(["--ckpt", str(tmp_path / "w"), "--data", str(split)]) != 0
    assert "the table it reads" in capsys.readouterr().err


def test_the_blend_module_loads_mlx_only_after_tf32_is_off(tmp_path: Path) -> None:
    code = (
        "import os, sys\n"
        "from akeratos.post import blend\n"
        "assert 'mlx.core' not in sys.modules, 'MLX loaded on import'\n"
        "assert blend.main(['--base', 'm', '--chat', 'c', '--alpha', '2', '--out', 'o']) == 78\n"
        "print(os.environ['MLX_ENABLE_TF32'])\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "MLX_ENABLE_TF32"}
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == "0\n"


def test_a_blend_opens_where_its_fine_tune_opens(
    runs: Runs, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """At alpha 1 every reader of C reads the blend as it reads C, `bake export` included."""
    blended(runs, 1.0, tmp_path / "w")
    capsys.readouterr()
    split = heldout_store(tmp_path / "store", docs_for(15, 12))
    scores = []
    for path in (runs.sft, tmp_path / "w"):
        assert heldout.main(["--ckpt", str(path), "--data", str(split), "--seq-len", str(T)]) == 0
        rec = json.loads(capsys.readouterr().out)
        rec.pop("ckpt")
        scores.append(rec)
    assert scores[0] == scores[1]
    assert scores[0]["table"] == "on"
    evals = write_set(tmp_path / "evals", items_for(3))
    sets = ["--set", str(evals), "--store", str(mc_store(tmp_path / "mc")), "--seq-len", str(T)]
    picked = []
    for path in (runs.sft, tmp_path / "w"):
        assert mc.main(["--ckpt", str(path), *sets]) == 0
        assert sample.main(["--ckpt", str(path), "--data", str(runs.data), "--n", "2"]) == 0
        picked.append([json.loads(x) for x in capsys.readouterr().out.splitlines()])
        for rec in picked[-1]:
            rec.pop("ckpt")
    assert picked[0] == picked[1]
    flags = ["--tokenizer", str(runs.tok), "--prompt", "w20 w21", "--temperature", "0"]
    want = bake(["chat", str(runs.sft), *flags], capsys)
    assert want[0] == 0
    assert bake(["chat", str(tmp_path / "w"), *flags], capsys) == want
    found = ckpt.latest(tmp_path / "w")
    assert found is not None
    export.export(found, tmp_path / "export", **runs.files)
    text = (tmp_path / "export" / export.RUN).read_text()
    shipped = json.loads(text)
    assert shipped["format"] == "metalforge.blend/v1"
    assert str(tmp_path) not in text  # an export is published: no path of this machine in it
    assert str(runs.sft.parent) not in text
    assert not (tmp_path / "export" / export.LOG).exists()
    assert bake(["chat", str(tmp_path / "export"), *flags[2:]], capsys) == want


def test_bake_generate_says_where_its_context_ends(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit):
        cli.main(["generate", "--help"])
    out = capsys.readouterr().out
    assert "over 2,048 ids it is refused" in out
    assert "prompt and new tokens stop at 2,048" in out
