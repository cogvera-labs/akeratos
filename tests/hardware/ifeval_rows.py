"""IFEval's own checker on the instruction rows of a split made by `akeratos.post.instruct`.

Run it from the repository root, in an environment that holds `lm_eval` with IFEval's packages
(`nltk` with its `punkt_tab` data, `langdetect`, `immutabledict`), which neither the unit
environment nor CI holds:

    python -I -B tests/hardware/ifeval_rows.py --split DIR/train --tokenizer tokenizer.json
        [--write-refused FILE]

First it holds `forms.engines_agree` to the engines themselves: for every code point but the
surrogates, Python's `re` and the pattern NLTK compiles for IFEval's word count
(`RegexpTokenizer(r"\\w+")`) must agree wherever the predicate accepts, and outside unassigned
code points (Cn) the predicate must refuse nothing else.

For every instruction row it builds IFEval's instruction from the row's form and values by
`akeratos/post/ifeval-forms.json` and asks whether the row's answer follows it, as IFEval's
strict reading does (an empty answer fails). `--write-refused FILE` writes the rows it refuses,
with those the split's manifest already lists, as the file `akeratos.post.instruct --refused`
reads; the split made with it leaves them out. IFEval's checkers of capital letters, of
lowercase letters and of the answer's language ask a language detector that draws at random:
this file seeds it with 0 and the benchmark does not, so an answer near the detector's line can
pass here and fail there on some draws.

It then compares every sentence of the sentences file with IFEval's wording of its instruction,
the values left out of both: in the sentence every placeholder is a break; IFEval's description
is parsed against the instance's `_description_pattern`, and a field whose rendered text is one
of the form's `const` values ("at least") is wording, every other field a break. A field reads a
`const` value first where one fits, and the shortest and the longest reading of the other fields
must agree, or the description does not parse. A sentence is
listed when it shares a run of four or more words with no break inside, or when the two
wordings, breaks removed, case and spacing ignored, have a difflib ratio of 0.8 or more. A listed
line that `instruction-sentences-left-out.json` leaves out or keeps is printed as such; a
left-out line the check does not list is printed as information.

It exits 1 when the predicate is wrong, the split was not made from the approved sentences file,
a row fails, a row uses a left-out line or is one the manifest lists as refused, or a listed line
is neither left out nor kept, else 0.
It exits 2 when a description does not parse against its pattern, and before anything else when
NLTK cannot find `punkt_tab` (IFEval's module would fetch it). The language detector is seeded.
No suite collects this file.
"""

from __future__ import annotations

import argparse
import difflib
import importlib
import json
import re
import string
import sys
import unicodedata
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT / "akeratos" / "post" / "ifeval-forms.json"
NEAR = 0.8
RUN = 4  # words in a row shared with IFEval's wording
BREAK = "\x00"
SHOW = 20  # code points listed each way when the predicate is wrong
CHUNK = 4096
REFUSED = (
    "Instruction rows that IFEval's own checker refused, by parent and form "
    "(tests/hardware/ifeval_rows.py, its language detector seeded with 0). "
    "`python -m akeratos.post.instruct --refused` leaves each out."
)


class UnparsedError(Exception):
    """A description that does not parse against its pattern."""


def arguments(mapping: dict[str, Any], form: str, values: dict[str, Any]) -> tuple[str, dict]:
    """IFEval's instruction id and build_description arguments for a row's form and values."""
    spec = mapping["forms"][form]
    args = {k: values[v] for k, v in spec["args"].items()} | spec["const"]
    if "language" in args:
        args["language"] = mapping["codes"][args["language"]]
    return spec["id"], args


def built(registry: Any, iid: str, args: dict[str, Any]) -> tuple[Any, str]:
    inst = registry.INSTRUCTION_DICT[iid](iid)
    return inst, inst.build_description(**args)


def rows(split: Path, tokenizer: Path) -> list[tuple[dict[str, Any], str]]:
    """Each instruction row's record and its answer text."""
    chat = importlib.import_module("akeratos.data.chat")
    tok = Tokenizer.from_file(str(tokenizer))
    recs = [json.loads(x) for x in (split / "documents.jsonl").read_text().splitlines()]
    answers = chat.prompts(split, chat.MaskedSplit(split).vocab)
    return [(r, tok.decode(answers[i][1].tolist())) for i, r in enumerate(recs) if "form" in r]


def follows(registry: Any, mapping: dict[str, Any], rec: dict[str, Any], answer: str) -> bool:
    """IFEval's strict reading: a non-empty answer its instruction's checker accepts."""
    inst, _ = built(registry, *arguments(mapping, rec["form"], rec["values"]))
    return bool(answer.strip()) and bool(inst.check_following(answer))


def refused_file(before: list[list[str]], failing: list[dict[str, Any]]) -> str:
    """The refused file's text: the pairs the split's manifest lists and the rows refused now."""
    pairs = sorted({(p, f) for p, f in before} | {(r["parent"], r["form"]) for r in failing})
    data = {"about": REFUSED, "refused": [{"parent": p, "form": f} for p, f in pairs]}
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


# ---- the predicate against the engines --------------------------------------------------------


def _word_chars(findall: Any) -> set[str]:
    """The code points a `\\w+` findall takes, each tried alone between spaces."""
    found: set[str] = set()
    points = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    for i in range(0, len(points), CHUNK):
        for token in findall(" ".join(points[i : i + CHUNK])):
            assert len(token) == 1, token
            found.add(token)
    return found


def predicate_errors(nltk: Any, forms: Any) -> list[str]:
    """Where `forms.engines_agree` is wrong about the two engines; empty when it is right."""
    py = _word_chars(re.compile(r"\w+").findall)
    rx = _word_chars(nltk.tokenize.RegexpTokenizer(r"\w+").tokenize)
    refused = {chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF}
    refused = {c for c in refused if not forms.engines_agree(c)}
    differ = py ^ rx
    missed = sorted(differ - refused)
    extra = sorted(c for c in refused - differ if unicodedata.category(c) != "Cn")
    out = []
    for what, cps in (("differ but accepted", missed), ("agree but refused", extra)):
        if cps:
            shown = " ".join(f"U+{ord(c):04X}" for c in cps[:SHOW])
            out.append(f"{len(cps)} code points {what}: {shown}")
    return out


# ---- the wording check ------------------------------------------------------------------------


def ifeval_wording(inst: Any, description: str, consts: set[str]) -> str:
    """IFEval's description with every field that is not a `const` value made a break."""
    pattern: str = inst._description_pattern  # the template IFEval fills
    if description == pattern:
        return description
    parts = list(string.Formatter().parse(pattern))
    wording = "".join(f"{re.escape(c)}|" for c in sorted(consts))
    found = []
    for any_text in (".*?", ".*"):  # the shortest and the longest reading must agree
        rx = "".join(
            re.escape(lit) + ("" if field is None else f"({wording}{any_text})")
            for lit, field, _, _ in parts
        )
        m = re.fullmatch(rx, description, flags=re.DOTALL)
        found.append(None if m is None else m.groups())
    if found[0] is None or found[0] != found[1]:
        raise UnparsedError(pattern)
    fields = iter(found[0])
    out = []
    for lit, field, _, _ in parts:
        out.append(lit)
        if field is not None:
            text = next(fields)
            out.append(text if text in consts else f" {BREAK} ")
    return "".join(out)


def _words(text: str) -> list[str]:
    return re.findall(rf"[a-z0-9']+|{BREAK}", text.lower())


def longest_run(a: str, b: str) -> list[str]:
    """The longest run of words the two share with no break inside."""
    x, y = _words(a), _words(b)
    best: list[str] = []
    for i in range(len(x)):
        for j in range(len(y)):
            k = 0
            while i + k < len(x) and j + k < len(y) and x[i + k] == y[j + k] != BREAK:
                k += 1
            if k > len(best):
                best = x[i : i + k]
    return best


def ratio(a: str, b: str) -> float:
    """The difflib ratio of the two, breaks removed, case and spacing ignored."""
    x, y = (" ".join(t.replace(BREAK, " ").lower().split()) for t in (a, b))
    return difflib.SequenceMatcher(None, x, y).ratio()


def wording_list(registry: Any, mapping: dict[str, Any], lines: dict[str, list[Any]]) -> list:
    """(number, form, run, ratio, sentence, pattern) of each listed line."""
    listed = []
    for form, these in lines.items():
        spec = mapping["forms"][form]
        inst, desc = built(registry, *arguments(mapping, form, spec["example"]))
        try:
            theirs = ifeval_wording(inst, desc, {str(v) for v in spec["const"].values()})
        except UnparsedError:
            raise UnparsedError(f"{spec['id']} ({form}): {desc!r}") from None
        for x in these:
            ours = re.sub(r"\{\w+\}", f" {BREAK} ", x.text)
            run, r = longest_run(ours, theirs), ratio(ours, theirs)
            if len(run) >= RUN or r >= NEAR:
                listed.append((x.number, form, run, r, x.text, inst._description_pattern))
    return sorted(listed)


def wording_report(listed: list, out: dict[int, str], kept: dict[int, str]) -> tuple[list, int]:
    """The printed lines of the wording check, and how many listed lines are neither."""
    text, open_ = [], 0
    for number, form, run, r, sentence, pattern in listed:
        state = "left out" if number in out else "kept" if number in kept else "LISTED"
        open_ += state == "LISTED"
        flat = pattern.replace("\n", "\\n")
        text.append(
            f"line {number} {form} [{state}]: run {len(run)} '{' '.join(run)}', ratio {r:.2f}: "
            f"{sentence} ~ {flat}"
        )
    numbers = {x[0] for x in listed}
    text += [f"line {n} left out, not listed: {why}" for n, why in out.items() if n not in numbers]
    head = f"{len(listed)} sentences near IFEval's wording, {open_} neither left out nor kept"
    return [head, *text], open_


def main() -> int:
    p = argparse.ArgumentParser(description="IFEval's checker on a split's instruction rows.")
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--write-refused", type=Path, help="write the refused rows to this file")
    a = p.parse_args()
    sys.path.insert(0, str(ROOT))
    nltk = importlib.import_module("nltk")
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        sys.stderr.write("NLTK's punkt_tab is missing; IFEval's module would download it\n")
        return 2
    importlib.import_module("langdetect").DetectorFactory.seed = 0
    registry = importlib.import_module("lm_eval.tasks.ifeval.instructions_registry")
    forms = importlib.import_module("akeratos.post.forms")
    instruct = importlib.import_module("akeratos.post.instruct")
    mapping = json.loads(MAPPING.read_text())
    wrong = predicate_errors(nltk, forms)
    head = "engines_agree: " + ("holds on every code point" if not wrong else "WRONG")
    sys.stdout.write("\n".join([head, *wrong]) + "\n")
    if wrong:
        return 1
    block = json.loads((a.split / "manifest.json").read_text())["instruct"]
    if block["sentences_sha256"] != instruct.SENTENCES_SHA256:
        made_from = block["sentences_sha256"]
        sys.stdout.write(f"the split's sentences file is {made_from}, not the approved one\n")
        return 1
    found = rows(a.split, a.tokenizer)
    failing = [rec for rec, answer in found if not follows(registry, mapping, rec, answer)]
    failed = [f"{rec['id']}: {rec['form']} {json.dumps(rec['values'])[:200]}" for rec in failing]
    before: list[list[str]] = block.get("refused", [])
    back = [
        f"{rec['id']}: the manifest lists this row as refused"
        for rec, _ in found
        if [rec["parent"], rec["form"]] in before
    ]
    if a.write_refused:
        a.write_refused.write_text(refused_file(before, failing), encoding="utf-8")
    lines = instruct.sentences(instruct.SENTENCES)
    out, kept = instruct.left_out(instruct.LEFT_OUT, lines)
    try:
        listed = wording_list(registry, mapping, lines)
    except UnparsedError as e:
        sys.stderr.write(f"a description does not parse against its pattern: {e}\n")
        return 2
    report, open_ = wording_report(listed, out, kept)
    gone = [
        f"{rec['id']}: line {rec['line']} is left out" for rec, _ in found if rec["line"] in out
    ]
    head = f"{len(found)} rows, {len(failed)} fail IFEval's checker, {len(before)} refused before"
    sys.stdout.write("\n".join([head, *failed, *back, *gone, *report]) + "\n")
    return 1 if failed or back or gone or open_ else 0


if __name__ == "__main__":
    raise SystemExit(main())
