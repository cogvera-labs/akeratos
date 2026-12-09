"""`bake score` (`akeratos/post/score.py`): the harness adapter's plain code, without `lm_eval`.

The scorer's log-likelihoods and greedy flags are held to the project's scorer (`tasks.py` and
`mc.py`), its chat prompts to `data.chat.render`'s ids, and its answers to `infer.greedy`. The
harness's class is made on a stand-in base with `TemplateLM`'s method names, and the command
runs on a stand-in harness. Models are tiny and random, on MLX's CPU device; the tokenizer is
`test_mc`'s byte-level one, with ids 0-16 registered as special tokens `<|s0|>` to `<|s16|>`.
"""

from __future__ import annotations

import abc
import importlib
import json
import math
import sys
import types
from argparse import Namespace
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from tokenizers import Tokenizer

from akeratos import ckpt, cli, export
from akeratos.configs import ModelConfig
from akeratos.data.chat import IM_START, ChatDropError, headers, render
from akeratos.errors import ConfigError
from akeratos.eval import mc, tasks
from akeratos.eval.heldout import scoring_config, table_term_of
from akeratos.infer import greedy
from akeratos.model import EMBED
from akeratos.post import decode, score
from akeratos.post.score import CHAT, Scorer, answer, first_stop, sequence
from tests.unit.test_decode import table_for, weights
from tests.unit.test_mc import items_for, tokenizer_json, write_store

mx.set_default_device(mx.cpu)

V, T = 273, 32  # the byte tokenizer's 17 + 256 ids; a short context for the cut
CFG = ModelConfig(
    d_model=64,
    n_layers=2,
    n_heads=2,
    head_dim=32,
    n_kv_heads=1,
    ffn=128,
    vocab_size=V,
    window=16,
    table=False,
    param_kind="sp",
)
CHAT_CFG = replace(CFG, masked_ids=tuple(range(3, 17)))  # ids 1 and 2 unmasked, as after SFT


@pytest.fixture(autouse=True)
def tf32_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")


def tok() -> Tokenizer:
    t = Tokenizer.from_str(tokenizer_json().decode())
    t.add_special_tokens([f"<|s{i}|>" for i in range(17)])  # `<|s2|>` text now matches id 2
    return t


def model(cfg: ModelConfig = CFG, table: bool = False, chat: bool = False) -> export.Export:
    cfg = replace(cfg, table=table)
    return export.Export(cfg, weights(cfg), table_for(cfg) if table else None, tok(), chat)


class Req:
    """A stand-in for the harness's `Instance`: its `args`."""

    def __init__(self, *args: Any) -> None:
        self.args = args


def windows(ids: list[int], limit: int) -> list[tuple[list[int], list[int]]]:
    """lm-eval 0.4.13's `get_rolling_token_windows` (context_len 1), made disjoint."""
    if not ids:
        return []
    first = min(limit, len(ids))
    out = [([0], ids[:first])]
    done = first
    while done < len(ids):
        end = done + min(len(ids) - done, limit)
        out.append((ids[end - limit - 1 : done], ids[done:end]))
        done = end
    return out


# ---- scores -------------------------------------------------------------------------------------


@pytest.mark.parametrize("table", [False, True], ids=["table-off", "table-on"])
def test_scores_and_greedy_flags_are_the_project_scorers(table: bool, tmp_path: Path) -> None:
    e = model(table=table)
    s = Scorer(e, limit=T)
    reqs = [
        (q["context"], q["continuation"])
        for its in items_for(3).values()
        for it in its
        for q in it["requests"]
    ]
    reqs += [("", " alone"), ("word " * 30, "end"), ("spaces  ", "x"), ("a <|s2|>", " b")]
    seqs = [tasks.encode_pair(s.encode, c, k, [0], T) for c, k in reqs]
    assert any(ids[0] != 0 for ids, _ in seqs)  # the left cut is in the set
    term = table_term_of(e.table, CFG.d_model, mx.float32) if e.table is not None else None
    want = mc.loglikelihoods(e.params, scoring_config(e.cfg), seqs, 8, mx.float32, term)
    assert s.pairs(reqs) == want
    lm = lm_class()(s)
    assert lm.loglikelihood([Req(c, k) for c, k in reqs]) == want
    # The scorer reads special-token text as `mc.encoder` does: as plain bytes.
    store_encode, _ = mc.encoder(write_store(tmp_path))
    assert s.encode("a <|s2|> b") == store_encode("a <|s2|> b")


def test_a_scored_sequence_opens_with_id_0_until_the_left_cut() -> None:
    assert sequence([5, 6], [7], 4) == ([0, 5, 6, 7], 1)
    assert sequence([5, 6, 7], [8], 4) == ([0, 5, 6, 7, 8], 1)  # 5 ids: the limit + 1
    assert sequence([5, 6, 7, 8], [9], 4) == ([5, 6, 7, 8, 9], 1)  # one more: id 0 goes
    assert sequence([0, 5], [6], 4) == ([0, 5, 6], 1)  # no second id 0
    assert sequence([], [5, 6, 7, 8], 4) == ([0, 5, 6, 7, 8], 4)
    for cont in ([], [5, 6, 7, 8, 9]):
        with pytest.raises(ValueError, match="can be scored"):
            sequence([5], cont, 4)
    encode = Scorer(model(), limit=T).encode
    for n in (T - 2, T - 1, T, T + 5):  # both sides of the cut, as `tasks.encode_pair` cuts
        ids, k = tasks.encode_pair(encode, "x" * n, " y", [0])
        assert sequence(ids[:-k], ids[-k:], T) == tasks.encode_pair(encode, "x" * n, " y", [0], T)


def test_rolling_scores_every_token_once_in_the_harness_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = model()
    flat = dict(e.params)
    flat[EMBED] = mx.zeros_like(flat[EMBED])  # every unmasked id equally likely
    s = Scorer(replace(e, params=flat), limit=T)
    seen: list[list[int]] = []
    score_seqs = mc.loglikelihoods

    def spy(p: Any, cfg: Any, seqs: list[tuple[list[int], int]], *a: Any) -> Any:
        seen.extend(ids for ids, _ in seqs)
        return score_seqs(p, cfg, seqs, *a)

    monkeypatch.setattr(mc, "loglikelihoods", spy)
    for text in ("short text", "a longer text " * 6):
        n = len(s.encode(text))
        seen.clear()
        assert s.rolling(text, windows) == pytest.approx(-n * math.log(V - 16), rel=1e-5)
        assert [ids[0] == 0 for ids in seen] == [True] + [False] * (len(seen) - 1)
        assert all(len(ids) <= T + 1 for ids in seen)
    assert len(seen) == 3  # 84 ids in windows of 32
    assert s.rolling("", windows) == 0.0
    real = Scorer(e, limit=T)
    ids = real.encode("short text")
    assert real.rolling("short text", windows) == real.tokens([([0], ids)])[0][0]


# ---- answers ------------------------------------------------------------------------------------


def test_an_answer_ends_before_the_first_stop_string() -> None:
    text = {1: "ab", 2: "c\n\nd", 3: "Q: e", 4: "f"}
    read: list[int] = []

    def tokens() -> Iterator[int]:
        for t in (1, 2, 3, 4):
            read.append(t)
            yield t

    def dec(ids: list[int]) -> str:
        return "".join(text[i] for i in ids)

    assert answer(tokens(), dec, ["\n\n"]) == "abc"  # found inside the second token
    assert read == [1, 2]  # and nothing more is made
    read.clear()
    assert answer(tokens(), dec, ["Q:", "c\n"]) == "ab"  # the earlier of two candidates
    read.clear()
    assert answer(tokens(), dec, ["zz", ""]) == "abc\n\ndQ: ef"  # none: every token
    assert read == [1, 2, 3, 4]
    assert first_stop("abc", []) is None
    read.clear()
    text[2] = "c\n"
    text[3] = "\nQ"
    assert answer(tokens(), dec, ["\n\n"]) == "abc"  # a stop string across two tokens
    assert read == [1, 2, 3]


def test_generation_is_greedy_and_ends_at_the_cap_or_the_context() -> None:
    e = model()
    s = Scorer(e, limit=T)
    prompt = [0, *s.encode("Question: why?")]
    want = greedy(e.params, e.cfg, prompt, 5)
    assert want.ids
    greedy_kw = {"until": [], "max_gen_toks": 5, "do_sample": False}
    full = s.generate("Question: why?", greedy_kw)
    assert full == e.tokenizer.decode(list(want.ids))
    assert s.counts == {"no_room": 0, "short_room": 0}
    if len(full) > 2:  # a stop string from the answer itself cuts it there
        stop = full[1:3]
        assert (
            s.generate("Question: why?", greedy_kw | {"until": [stop]}) == full[: full.find(stop)]
        )
    long = "x" * (T - 3)  # T - 2 ids with id 0: room for 2 of the 5 tokens
    short = s.generate(long, greedy_kw)
    assert short == e.tokenizer.decode(list(greedy(e.params, e.cfg, [0, *s.encode(long)], 2).ids))
    assert s.counts == {"no_room": 0, "short_room": 1}
    for text in ("x" * (T - 1), "x" * (T + 10)):  # no room, and past the context: never cut
        assert s.generate(text, greedy_kw) == ""
    assert s.counts == {"no_room": 2, "short_room": 1}
    sample_kw = greedy_kw | {"do_sample": True, "temperature": 1.0, "max_gen_toks": 12}
    fresh = [Scorer(e, limit=T).generate("Question: why?", sample_kw) for _ in range(2)]
    assert fresh[0] == fresh[1]  # one seed, one sample
    again = Scorer(e, limit=T)
    assert again.generate("Question: why?", sample_kw) == fresh[0]
    assert again.generate("Question: why?", sample_kw) != fresh[0]  # the generator moved on
    # A greedy request ignores `top_p`, which `Stream` would refuse at 0.
    assert s.generate("Question: why?", greedy_kw | {"top_p": 0.0}) == full


# ---- the chat template --------------------------------------------------------------------------

CONVERSATIONS = [
    [{"role": "user", "content": "Hi there"}],
    [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ],
    [
        {"role": "user", "content": "\nline one\n"},
        {"role": "assistant", "content": "answer\n"},
        {"role": "user", "content": "\nnext"},
    ],
    [{"role": "user", "content": "it says <|s2|> here"}],
]


def rendered(messages: list[dict[str, str]], encode: Any) -> list[int]:
    """`render`'s ids through the assistant header that follows `messages`."""
    ids = render([*messages, {"role": "assistant", "content": "x"}], encode).ids.tolist()
    opener = len(ids) - 1 - ids[::-1].index(IM_START)
    return ids[: opener + 1 + len(headers(encode)["assistant"])]


@pytest.mark.parametrize("conv", CONVERSATIONS, ids=["one", "few-shot", "newlines", "reserved"])
def test_a_chat_prompt_is_renders_ids(
    conv: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    e = model(CHAT_CFG, table=True, chat=True)
    s = Scorer(e, limit=T * 4)
    fed: list[list[int]] = []
    start = decode.Model.start

    def spy(self: decode.Model, ids: list[int]) -> decode.Cache:
        fed.append(list(ids))
        return start(self, ids)

    monkeypatch.setattr(decode.Model, "start", spy)
    text = lm_class()(s).apply_chat_template(conv)
    assert text.startswith(CHAT)
    s.generate(text, {"until": [], "max_gen_toks": 2})
    want = rendered(conv, s.encode)
    assert fed == [want]
    seqs = [sequence(want, s.encode(" A"), s.limit)]
    cfg = scoring_config(e.cfg)
    assert s.pairs([(text, " A")]) == mc.loglikelihoods(e.params, cfg, seqs, 8, term=s.term)


def test_a_spelled_reserved_token_is_text_and_other_shapes_are_refused() -> None:
    e = model(CHAT_CFG, chat=True)
    s = Scorer(e, limit=T * 4)
    spelled = CONVERSATIONS[3]
    with pytest.raises(ChatDropError, match="reserved_in_text"):  # what `render` does with id 2
        rendered(spelled, lambda t: e.tokenizer.encode(t, add_special_tokens=False).ids)
    assert rendered(spelled, s.encode).count(2) == 1  # the turn's end: the text is characters
    system = [{"role": "system", "content": "Be brief."}, *CONVERSATIONS[0]]
    with pytest.raises(ConfigError, match="system"):
        s.chat(system, True)
    with pytest.raises(ConfigError, match="gen_prefix"):
        s.chat(CONVERSATIONS[0], False)
    with pytest.raises(ConfigError, match="cannot carry"):
        s.chat([*CONVERSATIONS[0], *CONVERSATIONS[0]], True)


# ---- the harness's class -------------------------------------------------------------------------


class StandIn(abc.ABC):
    """`TemplateLM`'s abstract members, by name."""

    @property
    @abc.abstractmethod
    def eot_token_id(self) -> int: ...

    @abc.abstractmethod
    def tok_encode(self, string: str, add_special_tokens: bool | None = None) -> list[int]: ...

    @abc.abstractmethod
    def _loglikelihood_tokens(self, requests: Any, **kwargs: Any) -> Any: ...

    @abc.abstractmethod
    def loglikelihood_rolling(self, requests: Any, disable_tqdm: bool = False) -> Any: ...

    @abc.abstractmethod
    def generate_until(self, requests: Any, disable_tqdm: bool = False) -> Any: ...


def lm_class() -> Any:
    return score.adapter(StandIn, windows, lambda kw: {"max_gen_toks": 4, **kw})


def test_the_harness_class_passes_each_call_through() -> None:
    s = Scorer(model(CHAT_CFG, chat=True), limit=T)
    lm = lm_class()(s)
    assert (lm.eot_token_id, lm.prefix_token_id, lm.max_length) == (0, 0, T)
    assert lm.tokenizer_name == "akeratos/chatml-ids-1-2/v1"
    assert lm.chat_template(True) == "chatml-ids-1-2/v1"
    assert lm.chat_template(False) is None
    assert lm.tok_encode("ab") == s.encode("ab")
    pairs = [([0, 20], [21, 22]), ([30], [31])]
    assert lm._loglikelihood_tokens([(("a", "b"), c, k) for c, k in pairs]) == s.tokens(pairs)
    assert lm.loglikelihood_rolling([Req("some text")]) == [s.rolling("some text", windows)]
    kw = {"until": ["\n"], "max_gen_toks": 3}
    assert lm.generate_until([Req("hello", kw)]) == [s.generate("hello", kw)]
    capped = s.generate("hello", {"until": [], "max_gen_toks": 4})
    assert lm.generate_until([Req("hello", {"until": []})]) == [capped]


# ---- the command -------------------------------------------------------------------------------


class Fake:
    """A stand-in harness: its `simple_evaluate` asks the model one score and one answer."""

    def __init__(self) -> None:
        self.kw: dict[str, Any] = {}
        self.when = 0.0
        self.fetch = False  # import a task whose module asks NLTK for data, as IFEval's does

    def evaluate(self, model: Any, **kw: Any) -> dict[str, Any]:
        self.kw = kw
        if self.fetch:
            importlib.import_module("nltk").download("punkt_tab")
        ctx = "hi"
        if kw["apply_chat_template"]:
            ctx = model.apply_chat_template([{"role": "user", "content": "hi"}])
        ll = model.loglikelihood([Req("Question: a\nAnswer:", " b")])
        said = model.generate_until([Req(ctx, {"until": ["\n"], "max_gen_toks": 3})])
        self.when += 1
        sample = {"doc_id": 0, "arguments": [ctx], "resps": [ll, said]}
        return {"results": {"t": {"acc,none": 0.5}}, "samples": {"t": [sample]}, "date": self.when}

    def harness(self) -> score.Harness:
        cls = score.adapter(StandIn, windows, lambda kw: kw)
        return score.Harness(cls, self.evaluate, "0.4.13", str)


def saved(root: Path, cfg: ModelConfig, chat: bool) -> Path:
    state: dict[str, Any] = {"config": {"model": asdict(cfg), "compute_dtype": "float32"}}
    if chat:
        state["config"]["post"] = {"stage": 1}
    ckpt.save(root, 5, arrays={"dense": weights(cfg)}, state=state)
    return root


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Namespace:
    for name in score.OFFLINE:
        monkeypatch.setenv(name, "1")
    (tmp_path / "tokenizer.json").write_text(tok().to_str())
    fake = Fake()
    monkeypatch.setattr(score, "harness", fake.harness)
    return Namespace(
        base=saved(tmp_path / "base", CFG, False),
        chat=saved(tmp_path / "chat", CHAT_CFG, True),
        tok=tmp_path / "tokenizer.json",
        fake=fake,
        root=tmp_path,
    )


def bake(f: Namespace, run: Path, out: str, *flags: str) -> int:
    argv = ["score", str(run), "--tokenizer", str(f.tok), "--tasks", "t", "--out"]
    return cli.main([*argv, str(f.root / out), *flags])


def test_score_writes_the_harness_results_and_its_own_record(
    files: Namespace, capsys: pytest.CaptureFixture[str]
) -> None:
    f = files
    assert bake(f, f.base, "one") == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec == json.loads((f.root / "one" / "run.json").read_text())
    assert rec["model"]["ckpt"] == str(f.base / "ckpt-00000005")
    assert {k: rec["model"][k] for k in ("step", "weights", "table", "chat")} == {
        "step": 5,
        "weights": "raw",
        "table": "off",
        "chat": False,
    }
    assert rec["model"]["tokenizer_sha256"] == export.file_sha256(f.tok)
    assert (rec["dtype"], rec["context"], rec["prefix"]) == ("mlx.core.float32", 2048, [0])
    assert (rec["lm_eval"], rec["chat_template"], rec["limit"], rec["score"]) == (
        "0.4.13",
        False,
        None,
        True,
    )
    assert rec["seed"] == 0
    assert f.fake.kw == {
        "tasks": ["t"],
        "limit": None,
        "log_samples": True,
        "apply_chat_template": False,
        "fewshot_as_multiturn": False,
    }
    results = json.loads((f.root / "one" / "results.json").read_text())
    assert "samples" not in results
    assert results["results"] == {"t": {"acc,none": 0.5}}
    sample = json.loads((f.root / "one" / "samples_t.jsonl").read_text())
    assert sample["doc_id"] == 0
    # The same inputs, the same files, apart from the harness's start time.
    assert bake(f, f.base, "two") == 0
    for name in ("run.json", "samples_t.jsonl"):
        assert (f.root / "one" / name).read_bytes() == (f.root / "two" / name).read_bytes()
    again = json.loads((f.root / "two" / "results.json").read_text())
    assert again.pop("date") != results.pop("date")
    assert again == results
    assert bake(f, f.base, "limited", "--limit", "2", "--shots", "0") == 0
    rec = json.loads((f.root / "limited" / "run.json").read_text())
    assert (rec["limit"], rec["score"], rec["shots"]) == (2, False, 0)
    assert (f.fake.kw["limit"], f.fake.kw["num_fewshot"]) == (2, 0)


def test_score_with_the_chat_template(files: Namespace, capsys: pytest.CaptureFixture[str]) -> None:
    f = files
    assert bake(f, f.chat, "scored", "--chat-template") == 0
    rec = json.loads(capsys.readouterr().out)
    assert (rec["chat_template"], rec["model"]["chat"]) == (True, True)
    assert (f.fake.kw["apply_chat_template"], f.fake.kw["fewshot_as_multiturn"]) == (True, True)
    sample = json.loads((f.root / "scored" / "samples_t.jsonl").read_text())
    assert sample["arguments"][0].startswith(CHAT)


def test_score_refusals(
    files: Namespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    f = files

    def refused(run: Path, out: str, why: str, *flags: str) -> None:
        assert bake(f, run, out, *flags) == cli.EXIT_CONFIG
        assert why in capsys.readouterr().err

    refused(f.base, "a", "masks the chat markers", "--chat-template")
    refused(f.base, "a", "--limit 0", "--limit", "0")
    (f.root / "full").mkdir()
    (f.root / "full" / "x").write_text("")
    refused(f.base, "full", "holds files")
    monkeypatch.delenv("HF_DATASETS_OFFLINE")
    refused(f.base, "a", "HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1")
    assert bake(f, f.base, "online", "--online") == 0
    assert json.loads(capsys.readouterr().out)["online"] is True
    monkeypatch.undo()
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    for name in score.OFFLINE:
        monkeypatch.setenv(name, "1")

    real = score.importlib.import_module

    def missing(name: str) -> Any:
        if name.startswith("lm_eval"):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real(name)

    monkeypatch.setattr(score.importlib, "import_module", missing)
    refused(f.base, "b", "the package's `eval` extra")


def test_without_online_nltk_cannot_download(
    files: Namespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    f = files
    asked: list[object] = []
    stub = types.ModuleType("nltk")

    def fetch(info_or_id: object = None, **_: object) -> bool:
        asked.append(info_or_id)
        return True

    stub.__dict__["download"] = fetch
    monkeypatch.setitem(sys.modules, "nltk", stub)
    f.fake.fetch = True
    assert bake(f, f.base, "a") == cli.EXIT_CONFIG
    err = capsys.readouterr().err
    assert "NLTK asked to download 'punkt_tab'" in err
    assert "put that data on disk first, or pass --online" in err
    assert asked == []
    assert not (f.root / "a").exists()
    stub.__dict__["download"] = fetch  # a fresh process: the refusal is not installed
    assert bake(f, f.base, "b", "--online") == 0
    assert asked == ["punkt_tab"]


def test_the_record_names_the_data_roots(
    files: Namespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    f = files
    for name, value in zip(score.DATA_ROOTS, ("/r/hf", "/r/hf/datasets", "/r/nltk"), strict=True):
        monkeypatch.setenv(name, value)
    assert bake(f, f.base, "a") == 0
    assert json.loads(capsys.readouterr().out)["data_roots"] == {
        "HF_HOME": "/r/hf",
        "HF_DATASETS_CACHE": "/r/hf/datasets",
        "NLTK_DATA": "/r/nltk",
    }
    monkeypatch.delenv("NLTK_DATA")
    assert bake(f, f.base, "b") == 0
    assert json.loads(capsys.readouterr().out)["data_roots"]["NLTK_DATA"] is None
