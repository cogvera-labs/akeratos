r"""The 24 instruction forms: how each row's values are chosen, and the checker of each.

A row adds one instruction sentence to a conversation's request and keeps the human-prompted
answer. `make(form, request, answer, draw)` chooses the form's values to fit the answer as it
stands, and returns the answer unchanged where it can. Where a form cannot be met otherwise, the
answer is changed mechanically, keeping every word's meaning, and the change is named:

- `lowercase`: the whole answer lowercased; `uppercase`: the whole answer in capitals; neither
  for an answer that holds a backtick.
- `quotation`: the answer wrapped in double quotation marks.
- `json`: the answer as the one string of a JSON object, `{"response": ...}`, in a markdown
  code fence or not.
- `repeat_request`: the request, then a blank line, then the answer.
- `paragraphs_divided`: each blank-line paragraph break written as a line holding `***`.
- `sections`: `{marker} k` on its own line before paragraph k.
- `bullets_exactly`: a `- ` bullet written as `* `.

No answer is paraphrased, summarised, shortened or extended, and no form writes new content: a
form that would need it (`two_responses`) makes no rows. `{language}` is English only.

`check(form, values, answer)` is the project's checker, standard library only, written to the
benchmark's own definitions (IFEval's): a word is a run of `\w`, a keyword is found by a
case-insensitive search (so inside a longer word too), a forbidden word between word boundaries,
a letter counted in the lowercased answer, paragraphs split by `***` or by two line breaks.
IFEval counts words with NLTK, and NLTK 3.10 compiles `\w` with the `regex` module, whose word
characters are not Python's `re`'s; so the word-count forms take only an answer with no character
the two class apart (`engines_agree`), and their count holds under an old NLTK and a new one.
Three definitions need what the standard library lacks, so the checker accepts only with a margin
that no reasonable tool would cross:
- sentences (NLTK's Punkt): the count is bounded above by the stops a splitter could cut at, and
  below by the stops after a lowercase word and before a capital; `fewer` checks the upper bound
  and `at least` half the lower bound.
- all-capital words (NLTK's word splitter): bounded above by the runs of capitals, the
  apostrophes and the extra pieces of the contractions it cuts (CANNOT, GONNA, WHATCHA and the
  rest of its list), in an answer whose letters are all ASCII.
- English (langdetect): an answer of ASCII letters and at least 20 words, a quarter or more of them common
  English function words.
The checker is stricter than the benchmark in two places, to meet the sentence's own words:
`paragraph_first_word` refuses paragraphs separated by more than two line breaks, and `sections`
wants exactly n markers numbered 1 to n, where the benchmark wants at least n.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

Draw = Callable[[int], int]  # draw(k): an integer in [0, k), from the row's seeded stream
FENCE = "```"
MARKERS = ("Section", "SECTION", "Part", "PART")
_FUNCTION_TEXT = (
    "a an the and or but if of to in on at by for with from as is are was were be been it this "
    "that these those you your we our they their he she his her not no can will would should "
    "do does have has had there which what when how so than then also"
)
FUNCTION_WORDS = frozenset(_FUNCTION_TEXT.split())
# Each stop a sentence splitter could cut after: before space, the end, or a character Punkt
# reads as a non-word one (curly quotes, guillemets, another ? or ! included).
_STOP = re.compile(r"[.?!](?=[\s)\"';}\]*:@({\[\u2018\u2019\u201c\u201d\xab\xbb?!]|$)")
_CLEAR_STOP = re.compile(r"\b[a-z]{3,}[.?!]\s+[A-Z]")  # a stop no splitter would miss
_PHRASE = re.compile(r"[A-Za-z0-9 ,.'!?-]*[A-Za-z][A-Za-z0-9 ,.'!?-]*")
MAX_PARTS = 10  # paragraphs, sections and bullets at most
MAX_SENTENCES = 30
MIN_PARTS = 2  # paragraphs and sections at least; repeats of a keyword at least
ROUND = 5  # letter counts are multiples of five
TEN = 10  # word counts are multiples of ten
MIN_LETTERS = 5  # letters of a keyword, and a letter's count, at least
ENGLISH_WORDS = 20  # words an answer needs before it is read as English


class NoFitError(Exception):
    """The answer fits no honest instance of the form; `reason` is the drop counter."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Made:
    """A row's values, its final answer and the change made to it (None: unchanged)."""

    values: dict[str, Any]
    answer: str
    change: str | None = None


@dataclass(frozen=True)
class Form:
    """A form's placeholders, its maker and its checker."""

    placeholders: frozenset[str]
    make: Callable[[str, str, Draw], Made]
    check: Callable[[dict[str, Any], str], bool]


# ---- the definitions --------------------------------------------------------------------------


def words(text: str) -> list[str]:
    r"""The benchmark's words: runs of `\w`."""
    return re.findall(r"\w+", text)


# Where Python's `re` and the `regex` module differ on `\w` (measured over every code point,
# Unicode 15.0 and regex 2026.9.29): `re` alone takes No (`½`, `²`); `regex` alone takes the marks,
# Pc but `_`, the two joiners and four runs of circled letters (So). A code point Python holds as
# unassigned (Cn) counts as differing: a newer table may make it anything.
_SPLIT_CATEGORIES = frozenset(("No", "Mn", "Mc", "Me", "Cn"))
_CIRCLED = ((0x24B6, 0x24E9), (0x1F130, 0x1F149), (0x1F150, 0x1F169), (0x1F170, 0x1F189))


def _engines_differ(c: str) -> bool:
    cat = unicodedata.category(c)
    if cat in _SPLIT_CATEGORIES or c in "\u200c\u200d":
        return True
    if cat == "Pc":
        return c != "_"
    return cat == "So" and any(lo <= ord(c) <= hi for lo, hi in _CIRCLED)


def engines_agree(text: str) -> bool:
    r"""Whether no character of `text` is classed apart as `\w` by the two engines, or unassigned."""
    return not any(_engines_differ(c) for c in dict.fromkeys(text) if not c.isascii())


def sentence_bounds(text: str) -> tuple[int, int]:
    """(lower, upper) bounds of any reasonable sentence splitter's count."""
    body = text.strip()
    return 1 + len(_CLEAR_STOP.findall(body)), 1 + len(_STOP.findall(body))


# The words NLTK's word splitter cuts in two (or three), in any case.
_CONTRACTIONS = (
    (re.compile(r"(?i)\b(?:cannot|d'ye|gimme|gonna|gotta|lemme|more'n)\b"), 1),
    (re.compile(r"(?i)\bwanna(?=\s)"), 1),
    (re.compile(r"(?i) 't(?:is|was)\b"), 1),
    (re.compile(r"(?i)\b(?:whadddya|whatcha)\b"), 2),
)


def capital_words_bound(text: str) -> int:
    """An upper bound of the all-capital words of a text whose letters are ASCII.

    Each run of capitals, each apostrophe and each extra piece of a word the splitter cuts.
    """
    runs = len(re.findall(r"[A-Z]+", text)) + text.count("'") + text.count("\u2019")
    return runs + sum(k * len(rx.findall(text)) for rx, k in _CONTRACTIONS)


def ascii_letters(text: str) -> bool:
    """Whether every letter and every cased character is ASCII (punctuation may be other).

    A Roman numeral or a circled letter is no letter, yet it is upper or lower case, and the
    benchmark counts a word of them as all capitals.
    """
    return all(c.isascii() for c in text if c.isalpha() or c.isupper() or c.islower())


def english(text: str) -> bool:
    """ASCII letters, at least 20 words, a quarter or more of them common English function words."""
    w = [x.lower() for x in words(text)]
    enough = len(w) >= ENGLISH_WORDS and sum(x in FUNCTION_WORDS for x in w) >= len(w) / 4
    return ascii_letters(text) and enough


def paragraphs(text: str) -> list[str]:
    """Blocks separated by blank lines, each block's own text untouched."""
    return [p for p in re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", text) if p.strip()]


def first_word(paragraph: str) -> str:
    """The benchmark's first word of a paragraph, in its own case: quotes and punctuation off."""
    word = paragraph.split(maxsplit=1)[0].strip().lstrip("'").lstrip('"')
    return re.split(r"[.,?!'\"]", word, maxsplit=1)[0]


def _count(word: str, text: str) -> int:
    return len(re.findall(word, text, flags=re.IGNORECASE))


def _whole(word: str, text: str) -> int:
    return len(re.findall(rf"\b{word}\b", text, flags=re.IGNORECASE))


def _content_words(text: str) -> list[str]:
    """Distinct lowercase words of five or more letters, not function words, in first-seen order."""
    seen: dict[str, None] = {}
    for w in words(text):
        if (
            w.isascii()
            and w.isalpha()
            and len(w) >= MIN_LETTERS
            and w.lower() not in FUNCTION_WORDS
        ):
            seen.setdefault(w.lower(), None)
    return list(seen)


def _pick[T](items: list[T], draw: Draw, k: int) -> list[T]:
    """Up to k distinct items, in drawn order."""
    pool, out = list(items), list[T]()
    for _ in range(min(k, len(pool))):
        out.append(pool.pop(draw(len(pool))))
    return out


def _plain(answer: str) -> None:
    if FENCE in answer:
        raise NoFitError("code")


# ---- length -----------------------------------------------------------------------------------


def _agreed_words(answer: str) -> int:
    if not engines_agree(answer):
        raise NoFitError("word_engines_differ")
    return len(words(answer))


def _words_fewer(request: str, answer: str, draw: Draw) -> Made:
    n = (_agreed_words(answer) // TEN + 1) * TEN
    return Made({"n": n}, answer)


def _words_at_least(request: str, answer: str, draw: Draw) -> Made:
    n = _agreed_words(answer) // TEN * TEN
    if n < TEN:
        raise NoFitError("too_short")
    return Made({"n": n}, answer)


def _sentences_fewer(request: str, answer: str, draw: Draw) -> Made:
    _plain(answer)
    hi = sentence_bounds(answer)[1]
    if hi > MAX_SENTENCES:
        raise NoFitError("too_many_sentences")
    return Made({"n": hi + 1 + draw(3)}, answer)


def _sentences_at_least(request: str, answer: str, draw: Draw) -> Made:
    _plain(answer)
    n = sentence_bounds(answer)[0] // 2
    if n < MIN_PARTS:
        raise NoFitError("too_short")
    return Made({"n": n}, answer)


# ---- layout -----------------------------------------------------------------------------------


def _parts(answer: str) -> list[str]:
    _plain(answer)
    blocks = paragraphs(answer)
    if not MIN_PARTS <= len(blocks) <= MAX_PARTS:
        raise NoFitError("paragraph_count")
    return blocks


def _paragraphs_divided(request: str, answer: str, draw: Draw) -> Made:
    if "***" in answer:
        raise NoFitError("has_divider")
    blocks = _parts(answer)
    return Made({"n": len(blocks)}, "\n\n***\n\n".join(blocks), "paragraph breaks as ***")


def _paragraph_first_word(request: str, answer: str, draw: Draw) -> Made:
    _plain(answer)
    raw: list[str] = answer.strip().split("\n\n")
    if "\n\n\n" in answer.strip() or not MIN_PARTS <= len(raw) <= MAX_PARTS:
        raise NoFitError("paragraph_count")
    if any(not p.strip() for p in raw):
        raise NoFitError("paragraph_count")
    fits = [i for i, p in enumerate(raw) if first_word(p).isalpha() and first_word(p).isascii()]
    if not fits:
        raise NoFitError("no_first_word")
    i = _pick(fits, draw, 1)[0]
    return Made({"n": len(raw), "i": i + 1, "word": first_word(raw[i])}, answer)


def _bullet_lines(text: str) -> list[str]:
    """The lines the benchmark counts as bullets."""
    star = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
    return star + re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)


def _bullets_exactly(request: str, answer: str, draw: Draw) -> Made:
    _plain(answer)
    lines = _bullet_lines(answer)
    if not 1 <= len(lines) <= MAX_PARTS or any(not re.match(r"\s*[*-] \S", x) for x in lines):
        raise NoFitError("bullet_count")
    starred = re.sub(r"^(\s*)- ", r"\1* ", answer, flags=re.MULTILINE)
    change = None if starred == answer else "- bullets as *"
    return Made({"n": len(lines)}, starred, change)


def _sections(request: str, answer: str, draw: Draw) -> Made:
    marker = MARKERS[draw(len(MARKERS))]
    if re.search(rf"{marker}\s?\d", answer):
        raise NoFitError("has_marker")
    blocks = _parts(answer)
    text = "\n\n".join(f"{marker} {k}\n{b}" for k, b in enumerate(blocks, 1))
    return Made({"n": len(blocks), "marker": marker}, text, "section markers before paragraphs")


# ---- keywords and letters ---------------------------------------------------------------------


def _keywords_include(request: str, answer: str, draw: Draw) -> Made:
    found = _content_words(answer)
    if not found:
        raise NoFitError("no_keyword")
    return Made({"words": _pick(found, draw, 1 + draw(3))}, answer)


def _keyword_at_least(request: str, answer: str, draw: Draw) -> Made:
    found = [w for w in _content_words(answer) if _whole(w, answer) >= MIN_PARTS]
    if not found:
        raise NoFitError("no_repeated_word")
    word = _pick(found, draw, 1)[0]
    return Made({"word": word, "n": 2 + draw(_whole(word, answer) - 1)}, answer)


def _keyword_fewer(request: str, answer: str, draw: Draw) -> Made:
    found = _content_words(answer)
    if not found:
        raise NoFitError("no_keyword")
    word = _pick(found, draw, 1)[0]
    return Made({"word": word, "n": _count(word, answer) + 1 + draw(3)}, answer)


def _words_forbidden(request: str, answer: str, draw: Draw) -> Made:
    absent = [w for w in _content_words(request) if not _whole(w, answer)]
    if not absent:
        raise NoFitError("no_absent_word")
    return Made({"words": _pick(absent, draw, 1 + draw(3))}, answer)


def _letter_at_least(request: str, answer: str, draw: Draw) -> Made:
    low = answer.lower()
    found = [c for c in "abcdefghijklmnopqrstuvwxyz" if low.count(c) >= ROUND]
    if not found:
        raise NoFitError("too_short")
    letter = _pick(found, draw, 1)[0]
    return Made({"letter": letter, "n": low.count(letter) // ROUND * ROUND}, answer)


def _letter_fewer(request: str, answer: str, draw: Draw) -> Made:
    letter = "abcdefghijklmnopqrstuvwxyz"[draw(26)]
    return Made(
        {"letter": letter, "n": (answer.lower().count(letter) // ROUND + 1) * ROUND}, answer
    )


# ---- endings, case and punctuation ------------------------------------------------------------


def _end_phrase(request: str, answer: str, draw: Draw) -> Made:
    tail = answer.strip().split("\n")[-1].split(" ")
    k = 3 + draw(3)
    phrase = " ".join(tail[-k:])
    if len(tail) <= k or not _PHRASE.fullmatch(phrase) or not answer.strip().endswith(phrase):
        raise NoFitError("no_plain_ending")
    return Made({"phrase": phrase}, answer)


def _case(answer: str) -> None:
    if "`" in answer:  # changing the case of inline code changes the code
        raise NoFitError("code")
    if "http" in answer or not english(answer):
        raise NoFitError("not_plain_english")


def _lowercase(request: str, answer: str, draw: Draw) -> Made:
    _case(answer)
    low = answer.lower()
    return Made({}, low, None if low == answer else "lowercased")


def _uppercase(request: str, answer: str, draw: Draw) -> Made:
    _case(answer)
    up = answer.upper()
    return Made({}, up, None if up == answer else "uppercased")


def _capital_words_fewer(request: str, answer: str, draw: Draw) -> Made:
    if not ascii_letters(answer):
        raise NoFitError("not_ascii_letters")
    return Made({"n": capital_words_bound(answer) + 1 + draw(3)}, answer)


def _no_commas(request: str, answer: str, draw: Draw) -> Made:
    if "," in answer:
        raise NoFitError("has_comma")
    return Made({}, answer)


def _quotation(request: str, answer: str, draw: Draw) -> Made:
    return Made({}, f'"{answer}"', "wrapped in double quotation marks")


def _json(request: str, answer: str, draw: Draw) -> Made:
    text = json.dumps({"response": answer}, ensure_ascii=False)
    if draw(2):
        return Made({}, f"{FENCE}json\n{text}\n{FENCE}", "as JSON, fenced")
    return Made({}, text, "as JSON")


def _repeat_request(request: str, answer: str, draw: Draw) -> Made:
    return Made({"request": request}, f"{request}\n\n{answer}", "request repeated in front")


def _two_responses(request: str, answer: str, draw: Draw) -> Made:
    raise NoFitError("needs_new_content")


def _language(request: str, answer: str, draw: Draw) -> Made:
    if not english(answer):
        raise NoFitError("not_plain_english")
    return Made({"language": "English"}, answer)


# ---- the checkers -----------------------------------------------------------------------------


def _first_word_ok(v: dict[str, Any], text: str) -> bool:
    raw: list[str] = text.split("\n\n")
    i: int = v["i"]
    if "\n\n\n" in text.strip() or sum(bool(p.strip()) for p in raw) != v["n"]:
        return False
    para = raw[i - 1].strip() if i <= len(raw) else ""
    return bool(para) and first_word(para).lower() == v["word"].lower()


def _divided_ok(v: dict[str, Any], text: str) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", text)
    inner = parts[1:-1]
    return all(p.strip() for p in inner) and sum(bool(p.strip()) for p in parts) == v["n"]


def _sections_ok(v: dict[str, Any], text: str) -> bool:
    m = v["marker"]
    found = re.findall(rf"{m}\s?(\d+)", text)
    split = len(re.split(rf"\s?{m}\s?\d+\s?", text)) - 1
    return split == v["n"] and found == [str(k) for k in range(1, v["n"] + 1)]


def _bullets_ok(v: dict[str, Any], text: str) -> bool:
    lines = _bullet_lines(text)
    return len(lines) == v["n"] and all(re.match(r"\s*\* \S", x) for x in lines)


def _two_ok(v: dict[str, Any], text: str) -> bool:
    parts = text.split("******")
    if any(not p.strip() for p in parts[1:-1]):
        return False
    kept = [p.strip() for p in parts if p.strip()]
    return len(kept) == MIN_PARTS and kept[0] != kept[1]


def _json_ok(v: dict[str, Any], text: str) -> bool:
    body = text.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        body = body.removeprefix(prefix)
    try:
        json.loads(body.removesuffix("```").strip())
    except ValueError:
        return False
    return True


_CHECKS: dict[str, Callable[[dict[str, Any], str], bool]] = {
    "words_fewer": lambda v, t: engines_agree(t) and len(words(t)) < v["n"],
    "words_at_least": lambda v, t: engines_agree(t) and len(words(t)) >= v["n"],
    "sentences_fewer": lambda v, t: sentence_bounds(t)[1] < v["n"],
    "sentences_at_least": lambda v, t: sentence_bounds(t)[0] // 2 >= v["n"],
    "paragraphs_divided": _divided_ok,
    "paragraph_first_word": _first_word_ok,
    "bullets_exactly": _bullets_ok,
    "sections": _sections_ok,
    "keywords_include": lambda v, t: all(_count(w, t) for w in v["words"]),
    "keyword_at_least": lambda v, t: _count(v["word"], t) >= v["n"],
    "keyword_fewer": lambda v, t: _count(v["word"], t) < v["n"],
    "words_forbidden": lambda v, t: not any(_whole(w, t) for w in v["words"]),
    "letter_at_least": lambda v, t: t.lower().count(v["letter"]) >= v["n"],
    "letter_fewer": lambda v, t: t.lower().count(v["letter"]) < v["n"],
    "end_phrase": lambda v, t: t.strip().endswith(v["phrase"]),
    "quotation": lambda v, t: len(t.strip()) > 1 and t.strip()[0] == t.strip()[-1] == '"',
    "lowercase": lambda v, t: t.islower() and english(t),
    "uppercase": lambda v, t: t.isupper() and english(t),
    "capital_words_fewer": lambda v, t: ascii_letters(t) and capital_words_bound(t) < v["n"],
    "no_commas": lambda v, t: "," not in t,
    "json": _json_ok,
    "repeat_request": lambda v, t: t.strip().lower().startswith(v["request"].strip().lower()),
    "two_responses": _two_ok,
    "language": lambda v, t: v["language"] == "English" and english(t),
}

_MAKERS: dict[str, tuple[str, Callable[[str, str, Draw], Made]]] = {
    "words_fewer": ("n", _words_fewer),
    "words_at_least": ("n", _words_at_least),
    "sentences_fewer": ("n", _sentences_fewer),
    "sentences_at_least": ("n", _sentences_at_least),
    "paragraphs_divided": ("n", _paragraphs_divided),
    "paragraph_first_word": ("n i word", _paragraph_first_word),
    "bullets_exactly": ("n", _bullets_exactly),
    "sections": ("n marker", _sections),
    "keywords_include": ("words", _keywords_include),
    "keyword_at_least": ("word n", _keyword_at_least),
    "keyword_fewer": ("word n", _keyword_fewer),
    "words_forbidden": ("words", _words_forbidden),
    "letter_at_least": ("letter n", _letter_at_least),
    "letter_fewer": ("letter n", _letter_fewer),
    "end_phrase": ("phrase", _end_phrase),
    "quotation": ("", _quotation),
    "lowercase": ("", _lowercase),
    "uppercase": ("", _uppercase),
    "capital_words_fewer": ("n", _capital_words_fewer),
    "no_commas": ("", _no_commas),
    "json": ("", _json),
    "repeat_request": ("", _repeat_request),
    "two_responses": ("", _two_responses),
    "language": ("language", _language),
}

FORMS: dict[str, Form] = {
    name: Form(frozenset(keys.split()), maker, _CHECKS[name])
    for name, (keys, maker) in _MAKERS.items()
}


def make(form: str, request: str, answer: str, draw: Draw) -> Made:
    """The form's values for this answer and the final answer; raises `NoFitError` when none fits."""
    return FORMS[form].make(request, answer, draw)


def check(form: str, values: dict[str, Any], answer: str) -> bool:
    """The project's checker: whether `answer` meets the form with `values`."""
    return FORMS[form].check(values, answer)


def fill(sentence: str, values: dict[str, Any]) -> str:
    """The sentence with every placeholder filled; a list of words is joined by commas."""
    out = sentence
    for key, v in values.items():
        text = ", ".join(map(str, cast("list[object]", v))) if isinstance(v, list) else str(v)
        out = out.replace("{" + key + "}", text)
    return out
