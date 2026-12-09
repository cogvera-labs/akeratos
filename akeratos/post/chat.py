"""`bake chat`: a conversation with a post-trained model, through the cached decoder.

Every prompt is the training format: `data.chat.render` lays the whole conversation out again
after each turn, and the prompt runs to the new answer's assistant header (`last_answer`). The
decoder continues its cache where the cached ids are a prefix of the new layout and reads the
prompt afresh otherwise, as it must when an answer's text encodes to other ids than the ones
generated. When the conversation and room for an answer (`--max-tokens`) pass the trained
context, the oldest exchange is dropped, with a note on stderr. The answer prints as it is made,
never half of a UTF-8 character. An empty line or the end of input ends the conversation;
`/reset` starts a new one.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TextIO

from akeratos import export
from akeratos.configs import from_keys
from akeratos.data.chat import (
    IM_END,
    IM_START,
    ChatDropError,
    Encode,
    Message,
    last_answer,
    render,
)
from akeratos.data.packer import RESERVED
from akeratos.errors import ConfigError
from akeratos.post.decode import Cache, Model, Stream, generator
from akeratos.post.run import base_weights, load_table

RESET = "/reset"
_UNCUT = 1 << 30  # `render`'s token cap, never reached: the context rule here drops turns
Decode = Callable[[list[int]], str]


def load(path: Path, tokenizer: Path | None = None, weights: str = "raw") -> export.Export:
    """The model at `path` with its `weights`, `raw` or `ema`, its table and its tokenizer.

    Without `tokenizer`, `path` is a folder `bake export` wrote. With it, `path` is anything
    `export.checkpoint` opens: a checkpoint, a run folder (its newest checkpoint) or an export.
    """
    if tokenizer is None:
        return export.load(path, weights)
    c = export.checkpoint(path)
    try:
        cfg = from_keys(c.state["config"]["model"])
    except (KeyError, ValueError) as e:
        raise ConfigError(f"{c.path}: the run's model configuration: {e}") from e
    tok = export.read_tokenizer(tokenizer)
    if tok.get_vocab_size() != cfg.vocab_size:
        raise ConfigError(f"{tokenizer}: not the model's {cfg.vocab_size}-token vocabulary")
    params = base_weights(c, weights)
    chat = c.state["config"].get("post") is not None
    return export.Export(cfg, params, load_table(c, cfg), tok, chat)


def layout(messages: list[Message], encode: Encode) -> list[int]:
    """`render`'s ids for `messages`, which end on a user turn, through the next assistant header.

    The user's text stands in for the answer that is not written yet: `last_answer` cuts it off,
    and it is known to encode.
    """
    draft = [*messages, {"role": "assistant", "content": messages[-1]["content"]}]
    r = render(draft, encode, _UNCUT)
    return [int(i) for i in last_answer(r.ids, r.mask)[0]]


class Chat:
    """One conversation: its messages, the decoder's cache and the sampler."""

    def __init__(self, e: export.Export, a: argparse.Namespace, err: TextIO) -> None:
        if {IM_START, IM_END} & set(e.cfg.masked_ids):
            raise ConfigError(
                "this model still masks the chat markers (ids 1 and 2): it is a base model, "
                "which never learned the chat format; `bake generate` is its command"
            )
        self.e, self.a, self.err = e, a, err
        self.model = Model(e.params, e.cfg, table=e.table)
        self.rng = generator(a.seed)
        self.messages: list[Message] = []
        self.cache: Cache | None = None

    def reset(self) -> None:
        """Forget the conversation."""
        self.messages, self.cache = [], None

    def fit(self) -> list[int]:
        """The conversation's prompt ids, dropping the oldest exchanges that do not fit.

        A newest message that alone leaves no room for a token is refused, and the conversation
        is left as it was before it.
        """
        limit, kept, dropped = self.model.limit, self.messages, 0
        while True:
            ids = layout(kept, self.e.encode)
            if len(ids) + self.a.max_tokens <= limit or len(kept) == 1:
                break
            kept, dropped = kept[2:], dropped + 1
        if len(ids) >= limit:
            self.messages.pop()
            raise ConfigError(f"the message passes the model's {limit}-token context")
        self.messages = kept
        self.err.write("note: the oldest exchange is dropped to fit the context\n" * dropped)
        return ids

    def read(self, ids: list[int]) -> Cache:
        """The cache after `ids`: the kept cache continued where it is a prefix, else a new one."""
        c = self.cache
        if c is not None and len(c.ids) < len(ids) and tuple(ids[: len(c.ids)]) == c.ids:
            return self.model.advance(c, ids[len(c.ids) :])
        return self.model.start(ids)

    def turn(self, text: str, out: TextIO) -> None:
        """Answer the user's `text`, printing the answer as it is made."""
        self.messages.append({"role": "user", "content": text})
        try:
            ids = self.fit()
        except ChatDropError as e:
            self.messages.pop()
            raise ConfigError(f"the message cannot be laid out: {e}") from e
        a = self.a
        stream = Stream(
            self.model,
            self.read(ids),
            a.max_tokens,
            temperature=a.temperature,
            top_p=a.top_p,
            rng=self.rng,
        )
        answer = show(stream, self.e.tokenizer.decode, out)
        self.cache = stream.cache
        if not answer.strip():
            self.drop("the model gave no answer")
        elif any(t <= RESERVED[1] for t in self.e.encode(answer)):  # `render` would refuse it
            self.drop("the answer reads back as a reserved token, such as <|im_end|>")
        else:
            self.messages.append({"role": "assistant", "content": answer})

    def drop(self, why: str) -> None:
        """Drop the unanswered exchange: the user's last message."""
        self.messages.pop()
        self.err.write(f"note: {why}; the exchange is dropped\n")


def show(tokens: Iterable[int], decode: Decode, out: TextIO) -> str:
    """Print the text of `tokens` as they come, holding back an unfinished character; return it."""
    ids: list[int] = []
    shown = ""
    for tok in tokens:
        ids.append(tok)
        text = decode(ids)
        if not text.endswith("�") and text.startswith(shown):
            out.write(text[len(shown) :])
            out.flush()
            shown = text
    text = decode(ids)
    out.write(text[len(shown) :] if text.startswith(shown) else "")
    out.flush()
    return text


def converse(a: argparse.Namespace, inp: TextIO, out: TextIO, err: TextIO) -> str:
    """`bake chat`: one answer to `--prompt`, or a conversation read line by line from `inp`."""
    if not a.temperature >= 0:  # NaN too
        raise ConfigError(f"--temperature {a.temperature}: 0 (greedy) or more")
    if not 0 < a.top_p <= 1:
        raise ConfigError(f"--top-p {a.top_p}: above 0 and at most 1")
    if a.max_tokens < 1:
        raise ConfigError(f"--max-tokens {a.max_tokens}: at least 1")
    chat = Chat(load(a.model, a.tokenizer, a.weights), a, err)
    if a.text is not None:
        chat.turn(a.text, out)
        return ""
    for line in inp:
        text = line.rstrip("\n")
        if not text.strip():
            break
        if text.strip() == RESET:
            chat.reset()
            continue
        try:
            chat.turn(text, out)
        except ConfigError as e:
            err.write(f"{e}\n")
        out.write("\n")
        out.flush()
    return ""
