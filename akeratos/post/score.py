"""`bake score`: a model under lm-evaluation-harness 0.4.13, the harness peers' tables came from.

The harness calls a model through one class, a subclass of its `TemplateLM`. Here that class is
thin: `adapter` makes it, inside a function, from the base class it is given, and each method
it names passes its call to a `Scorer`, which holds every rule and imports nothing from `lm_eval`.
It replaces the base's `loglikelihood` too, so every pair goes through the project's split.
`harness()` imports `lm_eval` when the command runs; without it the command refuses and names
the package's `eval` extra.

A scored sequence is the model's own input. Every training document opens with id 0, and the
project's scorer (`eval/tasks.py`, `eval/mc.py`) scores `[0] + context + continuation`; so does
this one, through those modules: `tasks.encode_pair` splits a pair as the harness's
`_encode_pair` does, and `mc.loglikelihoods` scores it, float32, with the model's own mask, the
table read and never written. The context limit is 2,048 ids, id 0 included: a longer sequence
is cut from the left to its last 2,049 ids (`sequence`), so id 0 goes with the rest, as
`tasks.encode_pair` and the harness's Hugging Face class cut. `loglikelihood_rolling` scores the
windows of the harness's own helper, each laid out by the same rule.

Generation runs on the cached decoder (`post/decode.py`): greedy unless the request samples,
from one seeded generator for the whole run (seed 0, recorded), so repeated requests draw anew. It
ends where the decoder's stream ends (id 2, a turn's end; id 0, which would open a new document;
the context's end), at `max_gen_toks`, or where the text first holds one of the request's
`until` strings, cut before it. A prompt is never cut: cutting it from the left would drop id 0,
and a chat prompt's first turns, and the model would read a sequence unlike any it trained on.
So a prompt that leaves less room than `max_gen_toks` gets a shorter answer, ended at the
context's end, and one that leaves no room at all gets an empty answer. The run's record counts
both (`short_room`, `no_room`).

The chat template is the training format, id for id. `apply_chat_template` must return a
string, which the harness hands back as the context of a request. The string here is `CHAT`
followed by the messages as JSON; the scorer reads them back and lays them out with
`post.chat.layout`, which gives `data.chat.render`'s ids through the next assistant header. So
the ids the model reads are `render`'s, whatever the text holds. The scorer encodes with
special-token text read as plain text, as `mc.encoder` does, so a message that spells
`<|im_end|>` is read as those characters and never as id 2. A system turn and a prefilled answer
(a task's `gen_prefix`) have no place in the training format and are refused.

The harness loads a stock task's data from the Hugging Face Hub. This command fetches nothing of
its own and runs only with `HF_HUB_OFFLINE=1` (the Hub client, which the harness and the
`datasets` library use) and `HF_DATASETS_OFFLINE=1` (the `datasets` library) set, unless
`--online` is given, so a night run cannot fetch. Neither variable stops NLTK, whose data
IFEval's checker downloads when it is imported and the data is missing; so without `--online`
the run replaces `nltk.download` with a refusal that names what was asked for. The run's record
names the data roots in force (`HF_HOME`, `HF_DATASETS_CACHE`, `NLTK_DATA`), None for one unset;
`scripts/data/prepare_harness.py verify` shows what a root holds. With `HF_DATASETS_CACHE` and
`HF_HOME` both unset, `datasets` reads its prepared cache from `~/.cache/huggingface/datasets`
(`$XDG_CACHE_HOME/huggingface/datasets` when that is set), and with `NLTK_DATA` unset NLTK searches
its default folders, such as `~/nltk_data`.

The command writes into DIR `results.json` (the harness's results without the samples: scores,
task versions and configurations, item counts), `samples_<task>.jsonl` (every sample's record)
and `run.json` (this run's record). The same inputs give the same files apart from the harness's
`date`, the start time; `git_hash`, `upper_git_hash` and `pretty_env_info` hold the working
folder's commit and the machine.
"""

from __future__ import annotations

import argparse
import importlib
import json
import types
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol, cast

import mlx.core as mx
from tokenizers import Tokenizer

from akeratos import env, export
from akeratos.configs import SEP_ID
from akeratos.data.chat import (
    FORMAT,
    IM_END,
    IM_START,
    MAX_DOC_TOKENS,
    ROLES,
    ChatDropError,
    Message,
)
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.eval import mc, tasks
from akeratos.eval.heldout import scoring_config, table_term_of
from akeratos.post.chat import layout, load
from akeratos.post.decode import Model, Stream, generator

CHAT = "<|metalforge.chat/v1|>"  # opens a context that holds a conversation as JSON
OFFLINE = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")
DATA_ROOTS = ("HF_HOME", "HF_DATASETS_CACHE", "NLTK_DATA")
MAX_GEN = 256  # the harness's default `max_gen_toks`, as its Hugging Face class has it
Pair = tuple[list[int], list[int]]
Windows = Callable[[list[int], int], list[Pair]]
Normalize = Callable[[Mapping[str, Any]], Mapping[str, Any]]
Scored = tuple[float, bool]


def sequence(ctx: Sequence[int], cont: Sequence[int], limit: int) -> tuple[list[int], int]:
    """(ids, n): `[0] + ctx + cont` cut from the left to its last `limit` + 1 ids, n = len(cont).

    A context that opens with id 0 already (the harness's first rolling window) gets no second.
    A continuation longer than `limit` cannot be scored and raises ValueError.
    """
    if not cont or len(cont) > limit:
        raise ValueError(f"a continuation of {len(cont)} ids; 1 to {limit} can be scored")
    ids = [*ctx, *cont] if list(ctx[:1]) == [SEP_ID] else [SEP_ID, *ctx, *cont]
    return ids[-(limit + 1) :], len(cont)


def first_stop(text: str, until: Sequence[str]) -> int | None:
    """Where `text` first holds any of the strings `until`, or None."""
    found = [text.find(s) for s in until if s and s in text]
    return min(found, default=None)


def answer(tokens: Iterable[int], decode: Callable[[list[int]], str], until: Sequence[str]) -> str:
    """The text of `tokens`, ended before the first stop string it holds; it reads no further."""
    ids: list[int] = []
    text = ""
    for tok in tokens:
        ids.append(tok)
        text = decode(ids)
        cut = first_stop(text, until)
        if cut is not None:
            return text[:cut]
    return text


class Scorer:
    """Everything the harness asks of a model, in plain code: scores, answers and chat ids."""

    def __init__(
        self,
        e: export.Export,
        *,
        rows: int = 8,
        seed: int = 0,
        limit: int = MAX_DOC_TOKENS,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        self.e, self.rows, self.seed, self.limit, self.dtype = e, rows, seed, limit, dtype
        self.cfg = scoring_config(e.cfg)
        tok = Tokenizer.from_str(e.tokenizer.to_str())
        tok.encode_special_tokens = True  # special-token text is plain text, as in `mc.encoder`
        self.tok = tok
        self.term = None if e.table is None else table_term_of(e.table, e.cfg.d_model, dtype)
        self.model = Model(e.params, e.cfg, table=e.table, dtype=dtype, limit=limit)
        self.counts = {"no_room": 0, "short_room": 0}
        self.rng = generator(seed)  # one stream of draws for the run, so repeats differ

    def encode(self, text: str) -> list[int]:
        """The ids of `text`, no special tokens added and none matched."""
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def context_ids(self, context: str) -> list[int]:
        """A context's ids: a conversation's `layout`, or `[0]` and the text's ids."""
        if not context.startswith(CHAT):
            return [SEP_ID, *self.encode(context)]
        msgs: list[Message] = json.loads(context[len(CHAT) :])
        try:
            return layout(msgs, self.encode)
        except ChatDropError as e:
            raise ConfigError(f"a conversation the chat format cannot carry: {e}") from e

    def pairs(self, reqs: Sequence[tuple[str, str]]) -> list[Scored]:
        """(Σ log p, greedy) of each (context, continuation), `tasks.encode_pair`'s split.

        After a conversation the continuation is encoded alone, as `render` encodes an answer.
        """
        out: list[Pair] = []
        for ctx, cont in reqs:
            if ctx.startswith(CHAT):
                out.append((self.context_ids(ctx), self.encode(cont)))
                continue
            try:
                ids, n = tasks.encode_pair(self.encode, ctx, cont, [SEP_ID])
            except ValueError as e:
                raise DataMismatchError(f"a request that cannot be scored: {e}") from e
            out.append((ids[:-n], ids[-n:]))
        return self.tokens(out)

    def tokens(self, reqs: Sequence[Pair]) -> list[Scored]:
        """(Σ log p, greedy) of each (context ids, continuation ids), laid out by `sequence`."""
        try:
            seqs = [sequence(c, k, self.limit) for c, k in reqs]
        except ValueError as e:
            raise DataMismatchError(f"a request that cannot be scored: {e}") from e
        return mc.loglikelihoods(self.e.params, self.cfg, seqs, self.rows, self.dtype, self.term)

    def rolling(self, text: str, windows: Windows) -> float:
        """Σ log p of the whole of `text`, over the windows `windows(ids, limit)` gives."""
        ws = windows(self.encode(text), self.limit)
        return sum(ll for ll, _ in self.tokens(ws)) if ws else 0.0

    def generate(self, context: str, kw: Mapping[str, Any]) -> str:
        """The answer to `context` under the harness's normalised generation keywords `kw`.

        It honours `until`, `max_gen_toks`, `do_sample`, `temperature` and `top_p` (the last two
        only when sampling) and ignores any other keyword.
        """
        ids = self.context_ids(context)
        cap = int(kw.get("max_gen_toks", MAX_GEN))
        room = self.limit - len(ids)
        if room < 1:
            self.counts["no_room"] += 1
            return ""
        if room < cap:
            self.counts["short_room"] += 1
        temperature = float(kw.get("temperature", 0.0)) if kw.get("do_sample") else 0.0
        sampled = temperature > 0
        stream = Stream(
            self.model,
            self.model.start(ids),
            cap,
            temperature=temperature,
            top_p=float(kw.get("top_p", 1.0)) if sampled else 1.0,
            rng=self.rng if sampled else None,
        )
        until: str | list[str] = kw.get("until") or []
        return answer(stream, self.e.tokenizer.decode, [until] if isinstance(until, str) else until)

    def chat(self, history: Sequence[Mapping[str, str]], add_generation_prompt: bool) -> str:
        """A conversation as a context string: `CHAT` and its messages as JSON, checked now."""
        if not add_generation_prompt:
            raise ConfigError("a task that prefills the answer (gen_prefix) has no chat layout")
        msgs = [{"role": m["role"], "content": m["content"]} for m in history]
        if any(m["role"] not in ROLES for m in msgs):
            raise ConfigError("the chat format has no system turn: user and assistant only")
        text = CHAT + json.dumps(msgs, ensure_ascii=False)
        self.context_ids(
            text
        )  # a conversation the format cannot carry is refused before any scoring
        return text


class Request(Protocol):
    """The harness's `Instance`, as the adapter reads it: the request's arguments."""

    @property
    def args(self) -> tuple[Any, ...]: ...


class Calls:
    """The harness's model: a `Scorer`, under the method names `adapter` gives the harness."""

    def __init__(self, scorer: Scorer) -> None:
        super().__init__()
        self.scorer = scorer


def _sep(_: Calls) -> int:
    return SEP_ID


def _limit(lm: Calls) -> int:
    return lm.scorer.limit


def _name(_: Calls) -> str:
    return f"akeratos/{FORMAT}"


def _template(_: Calls, chat_template: bool | str = False) -> str | None:
    return FORMAT if chat_template else None


def _encode(lm: Calls, string: str, *_: object, **__: object) -> list[int]:
    return lm.scorer.encode(string)


def _pairs(lm: Calls, requests: Sequence[Request], *_: object, **__: object) -> list[Scored]:
    return lm.scorer.pairs([(r.args[0], r.args[1]) for r in requests])


def _tokens(
    lm: Calls, requests: Sequence[tuple[object, list[int], list[int]]], **_: object
) -> list[Scored]:
    return lm.scorer.tokens([(c, k) for _, c, k in requests])


def _chat(
    lm: Calls, chat_history: Sequence[Mapping[str, str]], add_generation_prompt: bool = True
) -> str:
    return lm.scorer.chat(chat_history, add_generation_prompt)


def adapter(base: type, windows: Windows, normalize: Normalize) -> type[Calls]:
    """The harness's model class on `base`, its `TemplateLM`: each call goes to the `Scorer`.

    The keys are the names lm-eval 0.4.13 calls (`lm_eval/api/model.py`); `windows` is its
    windowing helper and `normalize` its reading of a request's generation keywords.
    """

    def rolling(lm: Calls, requests: Sequence[Request], *_: object, **__: object) -> list[float]:
        return [lm.scorer.rolling(r.args[0], windows) for r in requests]

    def until(lm: Calls, requests: Sequence[Request], *_: object, **__: object) -> list[str]:
        return [lm.scorer.generate(r.args[0], normalize(r.args[1])) for r in requests]

    calls: dict[str, object] = {
        "eot_token_id": property(_sep),
        "prefix_token_id": property(_sep),
        "max_length": property(_limit),
        "tokenizer_name": property(_name),
        "chat_template": _template,
        "tok_encode": _encode,
        "loglikelihood": _pairs,
        "_loglikelihood_tokens": _tokens,
        "loglikelihood_rolling": rolling,
        "generate_until": until,
        "apply_chat_template": _chat,
    }
    made = types.new_class("Adapter", (Calls, base), exec_body=lambda ns: ns.update(calls))
    return cast("type[Calls]", made)


@dataclass(frozen=True)
class Harness:
    """What the command takes from `lm_eval`: the class, the run, the helpers and the version."""

    model: Callable[[Scorer], Calls]
    evaluate: Callable[..., Mapping[str, Any]]
    version: str
    default: Callable[[object], object]  # JSON for what `json` cannot write, the harness's own


def harness() -> Harness:
    """`lm_eval`'s pieces, imported now; a missing `lm_eval` is a refusal."""
    try:
        api: Any = importlib.import_module("lm_eval.api.model")
        utils: Any = importlib.import_module("lm_eval.utils")
        gen: Any = importlib.import_module("lm_eval.models.utils")
        run: Any = importlib.import_module("lm_eval.evaluator")
        version = metadata.version("lm_eval")
    except ImportError as e:  # `metadata.PackageNotFoundError` too
        raise ConfigError(
            f"lm-eval is not installed ({e}): install the package's `eval` extra "
            "(uv sync --extra eval)"
        ) from e

    def windows(ids: list[int], limit: int) -> list[Pair]:
        made = utils.get_rolling_token_windows(
            token_list=ids, prefix_token=SEP_ID, max_seq_len=limit, context_len=1
        )
        return [utils.make_disjoint_window(w) for w in made]

    cls = adapter(api.TemplateLM, windows, lambda kw: gen.normalize_gen_kwargs(kw, MAX_GEN))
    return Harness(cls, run.simple_evaluate, version, utils.handle_non_serializable)


def _refuse(a: argparse.Namespace) -> None:
    """Refuse, before any loading, flags and places a run cannot use."""
    if not a.online and any(env.get(k) != "1" for k in OFFLINE):
        raise ConfigError(
            f"set {'=1 and '.join(OFFLINE)}=1 so the harness cannot fetch, or --online"
        )
    if a.limit is not None and a.limit < 1:
        raise ConfigError(f"--limit {a.limit}: at least 1")
    if a.shots is not None and a.shots < 0:
        raise ConfigError(f"--shots {a.shots}: 0 or more")
    if a.out.exists() and (not a.out.is_dir() or sorted(a.out.iterdir())):
        raise ConfigError(f"{a.out} holds files: a score goes to a new folder")


def _identity(a: argparse.Namespace, e: export.Export) -> dict[str, Any]:
    """The model as the other readers record a checkpoint, with its weights and tokenizer."""
    c = export.checkpoint(a.model)
    tok = a.tokenizer if a.tokenizer is not None else a.model / export.TOKENIZER
    rec: dict[str, Any] = {"ckpt": str(c.path), "step": c.step, "weights": a.weights}
    rec |= {"table": "off" if e.table is None else "on", "chat": e.chat}
    rec |= {"tokenizer_sha256": export.file_sha256(tok)}
    if e.table is not None:
        rec["table_event"] = e.table.event
    return rec


def _write(
    out: Path, res: Mapping[str, Any], rec: Mapping[str, Any], default: Callable[[object], object]
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rest = {k: v for k, v in res.items() if k != "samples"}
    text = json.dumps(rest, indent=2, default=default, ensure_ascii=False)
    (out / "results.json").write_text(text + "\n", encoding="utf-8")
    samples: Mapping[str, Sequence[object]] = res.get("samples") or {}
    for task, rows in samples.items():
        lines = "".join(json.dumps(s, default=default, ensure_ascii=False) + "\n" for s in rows)
        (out / f"samples_{task}.jsonl").write_text(lines, encoding="utf-8")
    (out / "run.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")


def no_download() -> None:
    """Make `nltk.download` a refusal for this process, where `nltk` is installed."""
    try:
        nltk: Any = importlib.import_module("nltk")
    except ImportError:
        return

    def refuse(info_or_id: object = None, *_: object, **__: object) -> bool:
        raise ConfigError(
            f"NLTK asked to download {info_or_id!r}: put that data on disk first, or pass --online"
        )

    vars(nltk)["download"] = refuse  # IFEval's checker calls `nltk.download` by name


def run(a: argparse.Namespace, h: Harness | None = None) -> str:
    """`bake score`: score MODEL on the tasks, write DIR and return the run's record as JSON."""
    _refuse(a)
    if not a.online:
        no_download()
    h = harness() if h is None else h
    e = load(a.model, a.tokenizer, a.weights)
    if a.chat_template and {IM_START, IM_END} & set(e.cfg.masked_ids):
        raise ConfigError(
            "this model still masks the chat markers (ids 1 and 2): a base model has no chat "
            "template"
        )
    scorer = Scorer(e)
    kw: dict[str, Any] = {"tasks": list(a.tasks), "limit": a.limit, "log_samples": True}
    kw |= {"apply_chat_template": a.chat_template, "fewshot_as_multiturn": a.chat_template}
    if a.shots is not None:
        kw["num_fewshot"] = a.shots
    res = h.evaluate(model=h.model(scorer), **kw)
    rec: dict[str, Any] = {"model": _identity(a, e), "tasks": list(a.tasks), "shots": a.shots}
    rec |= {"dtype": str(scorer.dtype), "context": scorer.limit, "prefix": [SEP_ID]}
    rec |= {"lm_eval": h.version, "chat_template": a.chat_template, "online": a.online}
    rec |= {"limit": a.limit, "score": a.limit is None, "generation": dict(scorer.counts)}
    rec["seed"] = scorer.seed
    rec["data_roots"] = {k: env.get(k) for k in DATA_ROOTS}
    _write(a.out, res, rec, h.default)
    return json.dumps(rec, sort_keys=True)
