"""The instruction rows of the fine-tuning set: a training split with program-checked rows added.

    python -m akeratos.post.instruct --data STORE/train --tokenizer tokenizer.json --rows N
        --seed S --out DIR

A row is one conversation of the parent split, of one request and one answer, with one
instruction sentence of `instruction-sentences.txt` (beside this file, as Cogvera Labs approved
it) added to the request and an answer that meets it (`forms.py`: the values chosen to fit the
answer, or a named mechanical change). A parent gives at most one row. Every row is checked by the
project's checker; one it rejects is dropped and counted. A line that
`instruction-sentences-left-out.json` (beside it; `--left-out`) leaves out gives no row, so the
approved file stays byte for byte; a form with no line left gives none. The benchmark's own
checker (`tests/hardware/ifeval_rows.py`) has not been run on the rows: the manifest says so, and
nothing may read them as final until it has. A row that checker refuses is left out by
`--refused FILE`, which that file writes: each entry names a parent and a form, the pair is
counted as a drop (`benchmark_refused`) and the form takes its next parent. An entry that names
no parent of the split, no form, or a pair this build would not have fitted is refused.

`--rows N` rows are spread over the forms as evenly as their yields allow: each form ranks the
parents it fits by a key drawn from the seed and the parent's id, and the forms take their next
untaken parent in turn until N are taken. Every choice of a row (the values, the sentence, where
it sits) is drawn from `akeratos.rng` keyed by the seed, the parent's id and the form, so the
same store, sentences file, seed and N give the same bytes, whatever the order of work. The
sentence follows the request on the same line or after a blank line, and the request is
otherwise unchanged.

The texts are decoded and re-encoded with the store's own tokenizer, special-token spellings read
as plain text as the store's preparation read them; a tokenizer file whose SHA-256 is not the one
the store's manifest records is refused. A row is rendered in full before it is counted as a fit:
one that no longer fits 2,048 tokens (capitals and JSON escapes take more tokens), whose unchanged
answer does not re-encode to the parent's own ids, or that the template refuses is dropped and
counted by its reason.

DIR is a chat store of one split: `DIR/train/` holds the parent's shards and `documents.jsonl`
copied byte for byte, then one shard of the rows, so `bake finetune --data DIR/train` reads it
unchanged. `DIR/manifest.json` is the store's manifest, with a fingerprint of its own (SHA-256 over
the parent's fingerprint, the sentences file's SHA-256, the seed, N and the new split's documents
hash), the parent's under `parent`, the parent's tokenizer record, `epochs` and the `instruct`
block. So the contamination scan runs as `python -m akeratos.data.decontam --store DIR ...`,
reads `DIR/train` and names the new fingerprint (`decontam.store_identity`). Each row's line in
`documents.jsonl` names its parent's id and source, the form, the sentence's line in the sentences
file, the values, where the sentence sits and the change made to the answer. The `instruct` block,
also in the split's manifest, holds the parent store's fingerprint, the sentences file's SHA-256,
the left-out lines, the count of sentences in use, the refused pairs, the seed, the counts by
form and the rows' token share. The answer's loss mask is the template's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from tokenizers import Tokenizer

from akeratos.data.chat import (
    IM_END,
    IM_START,
    ChatDropError,
    MaskedSplit,
    Rendered,
    headers,
    render,
)
from akeratos.data.decontam import SFT_STORE
from akeratos.errors import ConfigError, DataMismatchError
from akeratos.post import forms
from akeratos.rng import derive

EXIT_CONFIG, EXIT_DATA = 78, 22
SENTENCES = Path(__file__).with_name("instruction-sentences.txt")
LEFT_OUT = Path(__file__).with_name("instruction-sentences-left-out.json")
SENTENCES_SHA256 = "cb01f1173d4bf959ffd8d6a0a07dee16673b7d2760074e7615688c7323a963c6"
PLACES = (" ", "\n\n")  # the sentence on the request's line, or after a blank line
TURNS = 2  # one request and one answer
MAX_TOKENS = 2048  # the store's longest conversation
SEED_END = 2**64
Json = dict[str, Any]
Encode = Callable[[str], list[int]]
Counts = dict[str, dict[str, Any]]
BENCHMARK = "not run: tests/hardware/ifeval_rows.py, in an environment with IFEval's packages"


@dataclass(frozen=True)
class Line:
    """One sentence of the sentences file: its line number (from 1), its form and its text."""

    number: int
    form: str
    text: str


@dataclass(frozen=True)
class Parent:
    """A conversation of one request and one answer: its index, record and texts."""

    index: int
    record: dict[str, Any]
    request: str
    answer: str
    answer_ids: tuple[int, ...]


def sentences(path: Path) -> dict[str, list[Line]]:
    """The sentences file, checked; refuses it whole on any bad line or any non-ASCII byte."""
    raw = path.read_bytes()
    if not raw.isascii():
        raise ConfigError(f"{path}: a character outside ASCII")
    out: dict[str, list[Line]] = {}
    for number, line in enumerate(raw.decode().splitlines(), 1):
        text = line.rstrip()
        if not text:
            continue
        form, sep, sentence = (x.strip() for x in text.partition("|"))
        if not sep or form not in forms.FORMS or not sentence:
            raise ConfigError(f"{path}:{number}: not `id | sentence` with a known id")
        found = frozenset(re.findall(r"\{(\w*)\}", sentence))
        if found != forms.FORMS[form].placeholders or re.search(r"[{}]", _filled(sentence)):
            raise ConfigError(f"{path}:{number}: placeholders {sorted(found)} for {form}")
        out.setdefault(form, []).append(Line(number, form, sentence))
    return out


def left_out(path: Path, lines: dict[str, list[Line]]) -> tuple[dict[int, str], dict[int, str]]:
    """The left-out file's (left out, kept): line number to why it goes, or why it stays.

    Refuses the file when a number is not a line that holds a sentence, or a line is in both.
    """
    try:
        data = json.loads(path.read_text())
        about, out, kept = data["about"], data["left_out"], data["kept"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ConfigError(f"{path}: not a left-out file: {e!r}") from None
    if not isinstance(about, str):
        raise ConfigError(f"{path}: `about` is not a string")
    numbers = {str(x.number) for v in lines.values() for x in v}
    found: list[dict[int, str]] = []
    for name, part in (("left_out", out), ("kept", kept)):
        if not isinstance(part, dict):
            raise ConfigError(f"{path}: `{name}` is not an object")
        entries = cast("dict[str, object]", part)
        bad = sorted(k for k, v in entries.items() if k not in numbers or not isinstance(v, str))
        if bad:
            raise ConfigError(f"{path}: {name} {bad}: not a line that holds a sentence, or no text")
        found.append({int(k): str(v) for k, v in entries.items()})
    if both := sorted(found[0].keys() & found[1].keys()):
        raise ConfigError(f"{path}: lines {both} both left out and kept")
    return found[0], found[1]


def in_use(lines: dict[str, list[Line]], out: dict[int, str]) -> dict[str, list[Line]]:
    """The lines not left out, by form; a form with none left is absent."""
    kept = {f: [x for x in v if x.number not in out] for f, v in lines.items()}
    return {f: v for f, v in kept.items() if v}


def refused(path: Path | None, ps: Sequence[Parent]) -> set[tuple[str, str]]:
    """The refused file's (parent id, form) pairs: rows the benchmark's own checker refused.

    Refuses the file when an entry names no parent of the split or no form, or a pair twice.
    """
    if path is None:
        return set()
    try:
        data = json.loads(path.read_text())
        about, entries = data["about"], cast("list[dict[str, object]]", data["refused"])
        pairs = [(e["parent"], e["form"]) for e in entries]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ConfigError(f"{path}: not a refused file: {e!r}") from None
    if not isinstance(about, str) or not all(isinstance(v, str) for x in pairs for v in x):
        raise ConfigError(f"{path}: `about`, a parent or a form is not text")
    found = {(str(parent), str(form)) for parent, form in pairs}
    ids = {p.record["id"] for p in ps}
    bad = sorted(x for x in found if x[0] not in ids or x[1] not in forms.FORMS)
    if bad or len(found) != len(pairs):
        raise ConfigError(f"{path}: a pair listed twice, or no such parent or form: {bad[:3]}")
    return found


def _filled(sentence: str) -> str:
    return re.sub(r"\{\w+\}", "", sentence)


def _key(pid: str) -> int:
    return int.from_bytes(hashlib.sha256(pid.encode()).digest()[:8], "little")


def drawer(seed: int, pid: str, form: str, what: str) -> Callable[[int], int]:
    """draw(k): the next integer in [0, k) of the stream (seed, parent, form, what)."""
    key, fi, count = _key(pid), list(forms.FORMS).index(form), [0]

    def draw(k: int) -> int:
        count[0] += 1
        return derive(seed, f"instruct.{what}", key, fi, count[0]) % max(k, 1)

    return draw


def parents(split: MaskedSplit, records: list[Json], tok: Tokenizer) -> list[Parent]:
    """The conversations of one request and one answer that were not cut, with their texts."""
    if len(records) != len(split.lengths):
        raise DataMismatchError(f"{len(records)} records for {len(split.lengths)} documents")
    head = headers(lambda t: tok.encode(t, add_special_tokens=False).ids)
    out: list[Parent] = []
    for i, n in enumerate(split.lengths.tolist()):
        ids = split.read(i, n)
        if int((ids == IM_START).sum()) != TURNS or records[i].get("cut"):
            continue
        starts, ends = np.flatnonzero(ids == IM_START), np.flatnonzero(ids == IM_END)
        user = ids[starts[0] + 1 + len(head["user"]) : ends[0]]
        answer = ids[starts[1] + 1 + len(head["assistant"]) : ends[1]]
        req, ans = tok.decode(user.tolist()), tok.decode(answer.tolist())
        out.append(Parent(i, records[i], req, ans, tuple(int(t) for t in answer)))
    return out


def attempt(
    seed: int, p: Parent, form: str, lines: dict[str, list[Line]], encode: Encode
) -> tuple[Rendered, Json]:
    """The form's row of parent `p`, checked and rendered, with its `documents.jsonl` record.

    Raises `forms.NoFitError` with the drop reason.
    """
    made = forms.make(form, p.request, p.answer, drawer(seed, p.record["id"], form, "values"))
    if not forms.check(form, made.values, made.answer):
        raise forms.NoFitError("checker")
    if made.change is None and tuple(encode(made.answer)) != p.answer_ids:
        raise forms.NoFitError("round_trip")
    draw = drawer(seed, p.record["id"], form, "sentence")
    line = lines[form][draw(len(lines[form]))]
    place = PLACES[draw(len(PLACES))]
    request = p.request.rstrip() + place + forms.fill(line.text, made.values)
    msgs = [{"role": "user", "content": request}, {"role": "assistant", "content": made.answer}]
    try:
        r = render(msgs, encode, MAX_TOKENS)
    except ChatDropError as e:  # too_long, or reserved_in_text
        raise forms.NoFitError(e.reason) from None
    rec: Json = {
        k: p.record[k] for k in ("generator", "licence", "repo", "revision") if k in p.record
    }
    rec |= {
        "id": f"{p.record['id']}#instruct",
        "parent": p.record["id"],
        "source": p.record.get("source"),
        "form": form,
        "line": line.number,
        "values": made.values,
        "place": "same line" if place == " " else "after a blank line",
        "change": made.change,
        "cut": False,
        "tokens": len(r.ids),
    }
    return r, rec


def candidates(
    seed: int,
    ps: Sequence[Parent],
    lines: dict[str, list[Line]],
    encode: Encode,
    gone: AbstractSet[tuple[str, str]] = frozenset(),
) -> tuple[dict[str, list[int]], Counts]:
    """Each form's parents in their drawn order, and the counts by form: fits and drops by reason.

    A fit whose (parent id, form) is in `gone` is a drop, `benchmark_refused`.
    """
    ranked: dict[str, list[tuple[int, int]]] = {f: [] for f in lines}
    counts: Counts = {f: {"fits": 0, "dropped": {}} for f in forms.FORMS}
    for k, p in enumerate(ps):
        for form in lines:
            try:
                attempt(seed, p, form, lines, encode)
                if (p.record["id"], form) in gone:
                    raise forms.NoFitError("benchmark_refused")
            except forms.NoFitError as e:
                d: dict[str, int] = counts[form]["dropped"]
                d[e.reason] = d.get(e.reason, 0) + 1
                continue
            counts[form]["fits"] += 1
            ranked[form].append((drawer(seed, p.record["id"], form, "order")(2**63), k))
    return {f: [k for _, k in sorted(r)] for f, r in ranked.items()}, counts


def choose(ranked: dict[str, list[int]], n: int) -> list[tuple[str, int]]:
    """N (form, parent) pairs: the forms in turn, each taking its next untaken parent."""
    taken: set[int] = set()
    cursor = dict.fromkeys(ranked, 0)
    out: list[tuple[str, int]] = []
    while len(out) < n:
        moved = False
        for form, order in ranked.items():
            while cursor[form] < len(order) and order[cursor[form]] in taken:
                cursor[form] += 1
            if cursor[form] < len(order) and len(out) < n:
                taken.add(order[cursor[form]])
                out.append((form, order[cursor[form]]))
                moved = True
        if not moved:
            raise ConfigError(f"--rows {n}: the forms' yields allow {len(out)} rows")
    return out


def _dump(obj: Json) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_split(src: Path, out: Path, built: list[tuple[Rendered, Json]], block: Json) -> Json:
    """The parent split's files, then a shard of the rows, and the split's manifest."""
    rendered, recs = [r for r, _ in built], [rec for _, rec in built]
    m: Json = json.loads((src / "manifest.json").read_text())
    out.mkdir(parents=True)
    for name in m["shards"]:
        for ext in (".bin", ".idx", ".mask"):
            shutil.copyfile(src / f"{name[:-4]}{ext}", out / f"{name[:-4]}{ext}")
    name = f"{len(m['shards']):06d}"
    lengths = [len(r.ids) for r in rendered]
    (out / f"{name}.bin").write_bytes(np.concatenate([r.ids for r in rendered]).astype("<u2"))
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype("<u8")
    (out / f"{name}.idx").write_bytes(starts.tobytes())
    (out / f"{name}.mask").write_bytes(np.concatenate([r.mask for r in rendered]).tobytes())
    tail = "".join(_dump(r) + "\n" for r in recs).encode()
    (out / "documents.jsonl").write_bytes((src / "documents.jsonl").read_bytes() + tail)
    added = {"documents": len(rendered), "tokens": sum(lengths)}
    added["target_tokens"] = int(sum(int(r.mask.sum()) for r in rendered))
    stats: Json = dict(m.get("stats") or {})
    for k, v in added.items():
        stats[k] = int(stats.get(k, 0)) + v
    stats["by_source"] = dict(stats.get("by_source") or {}) | {"instruct": added["tokens"]}
    block["token_share"] = added["tokens"] / stats["tokens"]
    m |= {"shards": [*m["shards"], f"{name}.bin"], "stats": stats, "instruct": block}
    m["tokens"] = [*m["tokens"], added["tokens"]]
    m["documents"] = [*m["documents"], added["documents"]]
    m["documents_sha256"] = _sha(out / "documents.jsonl")
    m["sha256"] = {
        p.name: _sha(p) for p in sorted(out.iterdir()) if p.suffix in (".bin", ".idx", ".mask")
    }
    return m


def fingerprint(parent: object, block: Json, documents_sha256: str) -> str:
    """The new store's fingerprint: what it was made from and what it holds."""
    keys = ("sentences_sha256", "seed", "rows")
    what = {"parent": parent, "documents_sha256": documents_sha256} | {k: block[k] for k in keys}
    return hashlib.sha256(_dump(what).encode()).hexdigest()


def tokenizer_record(store: Json, path: Path) -> Json:
    """The store's tokenizer record; refuses a tokenizer file that is not the one it names."""
    found = _sha(path)
    rec: Json = dict(store.get("tokenizer") or {"sha256": found})
    if rec.get("sha256") != found:
        raise ConfigError(f"{path}: SHA-256 {found}; the store's tokenizer is {rec.get('sha256')}")
    return rec


def build(a: argparse.Namespace) -> Json:
    """Make, check and write the rows; returns the manifest's `instruct` block."""
    if a.rows < 1 or not 0 <= a.seed < SEED_END:
        raise ConfigError(f"--rows {a.rows} --seed {a.seed}: rows at least 1, seed 0 to 2**64 - 1")
    if a.out.exists():
        raise ConfigError(f"{a.out}: exists; the tool writes a new folder")
    whole = sentences(a.sentences)
    out = left_out(a.left_out, whole)[0]
    lines = in_use(whole, out)
    src = Path(a.data).expanduser()
    top = src.parent / "manifest.json"
    store: Json = json.loads(top.read_text()) if top.is_file() else {}
    tokenizer = tokenizer_record(store, a.tokenizer)
    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.encode_special_tokens = True  # a special-token spelling is text, as the store read it
    try:
        split = MaskedSplit(src, tok.get_vocab_size())
    except OSError as e:
        raise DataMismatchError(f"{src}: not a chat split: {e}") from e
    lines_of = (src / "documents.jsonl").read_text().splitlines()
    records: list[Json] = [json.loads(x) for x in lines_of]

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    ps = parents(split, records, tok)
    gone = refused(a.refused, ps)
    ranked, counts = candidates(a.seed, ps, lines, encode, gone)
    fitted = sum(c["dropped"].get("benchmark_refused", 0) for c in counts.values())
    if fitted != len(gone):
        raise ConfigError(f"{a.refused}: {len(gone) - fitted} of its pairs fit no row here")
    picked = sorted(choose(ranked, a.rows), key=lambda x: ps[x[1]].index)
    built = [attempt(a.seed, ps[k], form, lines, encode) for form, k in picked]
    for form, _ in picked:
        counts[form]["made"] = counts[form].get("made", 0) + 1
    own: Json = json.loads((src / "manifest.json").read_text())
    block: Json = {
        "parent": store.get("fingerprint"),
        "parent_documents_sha256": own.get("documents_sha256"),
        "sentences_sha256": _sha(a.sentences),
        "sentences_approved": _sha(a.sentences) == SENTENCES_SHA256,
        "left_out": sorted(out),
        "sentences_in_use": sum(map(len, lines.values())),
        "refused": sorted([parent, form] for parent, form in gone),
        "seed": a.seed,
        "rows": a.rows,
        "single_exchange_parents": len(ps),
        "forms": counts,
        "benchmark_check": BENCHMARK,
    }
    m = write_split(src, a.out / "train", built, block)
    epochs = {"epochs": store["epochs"]} if "epochs" in store else {}
    (a.out / "train" / "manifest.json").write_text(_pretty(m | epochs))
    head: Json = {
        "schema": SFT_STORE,
        "fingerprint": fingerprint(store.get("fingerprint"), block, m["documents_sha256"]),
        "parent": store.get("fingerprint"),
        "tokenizer": tokenizer,
        "instruct": block,
    }
    (a.out / "manifest.json").write_text(_pretty(head | epochs))
    return block


def _pretty(m: Json) -> str:
    return json.dumps(m, indent=1, sort_keys=True) + "\n"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m akeratos.post.instruct",
        description="A training split with program-checked instruction rows added.",
    )
    p.add_argument("--data", type=Path, required=True, help="the chat store's training split")
    p.add_argument("--tokenizer", type=Path, required=True, help="the store's tokenizer.json")
    p.add_argument("--rows", type=int, required=True, help="instruction rows to make")
    p.add_argument("--seed", type=int, required=True, help="the seed of every choice")
    p.add_argument("--sentences", type=Path, default=SENTENCES, help="the sentences file")
    p.add_argument("--left-out", type=Path, default=LEFT_OUT, help="the lines that give no row")
    p.add_argument("--refused", type=Path, help="rows the benchmark's own checker refused")
    p.add_argument("--out", type=Path, required=True, help="the new store's folder")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Build the split and print its `instruct` block; returns the exit code."""
    a = _parser().parse_args(argv)
    try:
        block = build(a)
    except ConfigError as e:
        sys.stderr.write(f"configuration error: {e}\n")
        return EXIT_CONFIG
    except DataMismatchError as e:
        sys.stderr.write(f"data error: {e}\n")
        return EXIT_DATA
    sys.stdout.write(json.dumps(block, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
