"""The instruction rows: each form's values and checker, the sentences file, and the written split."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from akeratos.data import chat, decontam
from akeratos.errors import ConfigError
from akeratos.post import forms, instruct
from akeratos.post.data import documents, epochs_of, prompt_of

PROSE = (
    "The cat sat on the mat and it was very happy with the warm sun. Then the dog came in "
    "from the garden and lay down by the door. They slept there for the rest of the day."
)
TWO = "The garden was green in the spring sun.\n\nThe garden was quiet at night."
REQUEST = "Tell me a short story about a sleepy animal in a garden."


def first(k: int) -> int:
    del k
    return 0


def second(k: int) -> int:
    return 1 % k


def made(form: str, answer: str = PROSE, request: str = REQUEST) -> forms.Made:
    m = forms.make(form, request, answer, first)
    assert forms.check(form, m.values, m.answer)
    return m


def skipped(form: str, answer: str, request: str = REQUEST) -> str:
    with pytest.raises(forms.NoFitError) as e:
        forms.make(form, request, answer, first)
    return e.value.reason


# ---- each form: one row made and accepted, one dropped, and the edge --------------------------


def test_word_counts_are_runs_of_word_characters() -> None:
    n = len(forms.words(PROSE))
    assert made("words_fewer").values == {"n": (n // 10 + 1) * 10}
    assert made("words_at_least").values == {"n": n // 10 * 10}
    assert skipped("words_at_least", "Yes, sure.") == "too_short"
    assert not forms.check("words_fewer", {"n": n}, PROSE)  # exactly at the limit
    assert forms.check("words_at_least", {"n": n}, PROSE)
    assert forms.words("don't stop-now") == ["don", "t", "stop", "now"]


@pytest.mark.parametrize(
    ("text", "agree"),
    [
        ("plain ASCII, with_underscores", True),
        ("caf\u00e9", True),  # a precomposed accent: a letter to both
        ("cafe\u0301", False),  # a combining accent: a word character to `regex` only
        ("\u00bd cup", False),  # No: to Python's `re` only
        ("x\u00b2", False),  # a superscript digit, No
        ("ok \u2764\ufe0f", False),  # an emoji's variation selector, Mn
        ("a\u200db", False),  # the zero-width joiner
        ("a\u203fb", False),  # a Pc character other than `_`
        ("\u24b6", False),  # a circled letter, So
        ("\U000e0080", False),  # unassigned in Python's table, Cn
        ("Chapter \u2167", True),  # a Roman numeral, Nl: a word character to both
        ("\u6c34\u3092\u98f2\u3080", True),  # CJK
    ],
)
def test_word_counts_take_only_text_both_engines_read_alike(text: str, agree: bool) -> None:
    assert forms.engines_agree(text) is agree


def test_word_count_forms_refuse_what_the_engines_count_apart() -> None:
    answer = PROSE + " Add \u00bd cup."
    for form in ("words_fewer", "words_at_least"):
        assert skipped(form, answer) == "word_engines_differ"
        assert not forms.check(form, {"n": 1 if form == "words_at_least" else 1000}, answer)


def test_sentence_counts_keep_a_margin_either_way() -> None:
    assert forms.sentence_bounds(PROSE) == (3, 4)
    assert made("sentences_fewer").values == {"n": 5}
    assert made("sentences_at_least", PROSE + " " + PROSE).values == {"n": 3}
    assert skipped("sentences_fewer", "Run ```x = 1``` now.") == "code"
    assert skipped("sentences_at_least", "One. Two.") == "too_short"
    # An abbreviation may or may not end a sentence: both bounds allow for it.
    lo, hi = forms.sentence_bounds("Dr. Smith came home. He slept.")
    assert (lo, hi) == (2, 4)
    assert not forms.check("sentences_fewer", {"n": 3}, "Dr. Smith came home. He slept.")


def test_paragraphs_divided() -> None:
    m = made("paragraphs_divided", TWO)
    assert m.values == {"n": 2}
    assert m.answer.count("\n\n***\n\n") == 1
    assert m.change == "paragraph breaks as ***"
    assert m.answer.replace("\n\n***\n\n", "\n\n") == TWO  # no word changed
    assert skipped("paragraphs_divided", "A ***bold*** line.\n\nAnd more.") == "has_divider"
    assert skipped("paragraphs_divided", PROSE) == "paragraph_count"
    assert forms.check("paragraphs_divided", {"n": 2}, "***\nA\n***\nB\n***")  # ends may be empty
    assert not forms.check("paragraphs_divided", {"n": 2}, "A\n***\n***\nB")  # not the middle


def test_paragraph_first_word() -> None:
    m = made("paragraph_first_word", TWO)
    assert m.values == {"n": 2, "i": 1, "word": "The"}
    assert m.answer == TWO
    text = '"Hello," she said.\n\n**Bold** start.'
    assert forms.make("paragraph_first_word", REQUEST, text, first).values["word"] == "Hello"
    assert skipped("paragraph_first_word", "**A** b.\n\n## c") == "no_first_word"
    three = TWO.replace("\n\n", "\n\n\n")  # three line breaks: not "only two"
    assert skipped("paragraph_first_word", three) == "paragraph_count"
    assert not forms.check("paragraph_first_word", {"n": 2, "i": 1, "word": "the"}, three)
    assert forms.check("paragraph_first_word", {"n": 2, "i": 2, "word": "the"}, TWO)


def test_bullets_exactly() -> None:
    assert made("bullets_exactly", "Two:\n* one\n* two").values == {"n": 2}
    m = made("bullets_exactly", "Two:\n- one\n  - two")
    assert m.answer == "Two:\n* one\n  * two"
    assert m.change == "- bullets as *"
    assert skipped("bullets_exactly", "Intro\n\n---\n\nEnd") == "bullet_count"
    assert skipped("bullets_exactly", PROSE) == "bullet_count"
    assert forms.check("bullets_exactly", {"n": 1}, "* one\n**Bold** is not a bullet")
    assert not forms.check("bullets_exactly", {"n": 2}, "* one\n- two")  # asterisks only


def test_sections() -> None:
    m = made("sections", TWO)
    assert m.values == {"n": 2, "marker": "Section"}
    assert m.answer.startswith("Section 1\nThe garden")
    assert "\n\nSection 2\n" in m.answer
    assert skipped("sections", "See Section 2 first.\n\nThen go on.") == "has_marker"
    text = "Section 1\na\n\nSection 2\nb\n\nSection 3\nc"
    assert not forms.check("sections", {"n": 2, "marker": "Section"}, text)  # exactly n
    assert not forms.check("sections", {"n": 2, "marker": "Section"}, "Section 2\na\nSection 1\nb")


def test_keywords() -> None:
    m = made("keywords_include")
    assert m.values == {"words": ["happy"]}
    assert m.answer == PROSE
    assert skipped("keywords_include", "Yes, it is.") == "no_keyword"
    assert forms.check("keywords_include", {"words": ["energy"]}, "An energyless day.")  # substring
    m = made("keyword_at_least", TWO)
    assert m.values == {"word": "garden", "n": 2}
    assert skipped("keyword_at_least", PROSE) == "no_repeated_word"
    assert not forms.check("keyword_at_least", {"word": "garden", "n": 3}, TWO)
    m = made("keyword_fewer")
    assert m.values == {"word": "happy", "n": 2}
    assert not forms.check("keyword_fewer", {"word": "cat", "n": 2}, "A cat and a category.")


def test_forbidden_words_are_whole_words() -> None:
    m = made("words_forbidden")
    assert m.values == {"words": ["short"]}
    assert skipped("words_forbidden", PROSE, "The garden.") == "no_absent_word"
    assert forms.check("words_forbidden", {"words": ["cat"]}, "A category.")
    assert not forms.check("words_forbidden", {"words": ["cat"]}, "A Cat.")


def test_letters_are_counted_in_any_case() -> None:
    m = made("letter_at_least")
    assert m.values["letter"] == "a"
    assert m.values["n"] == PROSE.lower().count("a") // 5 * 5
    assert skipped("letter_at_least", "Hi.") == "too_short"
    m = made("letter_fewer")
    assert m.values == {"letter": "a", "n": (PROSE.count("a") // 5 + 1) * 5}
    assert forms.check("letter_at_least", {"letter": "e", "n": 3}, "Eee")
    assert not forms.check("letter_fewer", {"letter": "e", "n": 3}, "Eee")


def test_end_phrase_is_read_off_the_answer() -> None:
    m = made("end_phrase")
    assert m.values == {"phrase": "of the day."}
    assert m.answer == PROSE
    assert skipped("end_phrase", "All done:\n**finished**") == "no_plain_ending"
    assert forms.check("end_phrase", {"phrase": "of the day."}, PROSE + "\n")
    assert not forms.check("end_phrase", {"phrase": "Of The Day."}, PROSE)


def test_case_quotation_and_commas() -> None:
    low, up = made("lowercase"), made("uppercase")
    assert low.answer == PROSE.lower()
    assert low.change == "lowercased"
    assert up.answer == PROSE.upper()
    assert up.change == "uppercased"
    assert skipped("lowercase", "Der Hund schlaeft im Garten.") == "not_plain_english"
    assert skipped("uppercase", PROSE + "\n```\nx = 1\n```") == "code"
    assert not forms.check("lowercase", {}, "1 2 3 " * 10)  # no letter is not lowercase
    q = made("quotation")
    assert q.answer == f'"{PROSE}"'
    assert not forms.check("quotation", {}, '"')
    assert made("no_commas", TWO).answer == TWO
    assert skipped("no_commas", "Yes, sure.") == "has_comma"
    assert forms.check(
        "no_commas", {}, "Yes" + chr(0xFF0C) + " sure."
    )  # only the ASCII comma counts


def test_capital_words_are_bounded_above() -> None:
    m = made("capital_words_fewer", "I CAN'T go to NASA today.")
    assert m.values == {"n": forms.capital_words_bound("I CAN'T go to NASA today.") + 1}
    assert forms.capital_words_bound("I CAN'T go to NASA today.") == 5  # CA and N'T may split
    assert skipped("capital_words_fewer", "Caf" + chr(0xE9) + " time.") == "not_ascii_letters"
    # A Roman numeral and a circled letter are no letters, yet the benchmark reads them as capitals.
    for odd in (chr(0x2167), chr(0x24B6)):
        assert odd.isupper()
        assert not odd.isalpha()
        assert not forms.ascii_letters(f"Step {odd} of the plan.")
        assert skipped("capital_words_fewer", f"Step {odd} of the plan.") == "not_ascii_letters"
    assert not forms.check("capital_words_fewer", {"n": 5}, "I CAN'T go to NASA today.")


def test_json_and_the_repeated_request() -> None:
    m = made("json")
    assert json.loads(m.answer) == {"response": PROSE}
    assert m.change == "as JSON"
    fenced = forms.make("json", REQUEST, PROSE, second)
    assert fenced.answer.startswith("```json\n")
    assert forms.check("json", {}, fenced.answer)
    assert not forms.check("json", {}, "not JSON")
    r = made("repeat_request")
    assert r.answer == f"{REQUEST}\n\n{PROSE}"
    assert r.values == {"request": REQUEST}
    assert forms.check("repeat_request", {"request": REQUEST.upper()}, r.answer)  # any case
    assert not forms.check("repeat_request", {"request": REQUEST}, PROSE)


def test_two_responses_make_no_rows_and_language_is_english() -> None:
    assert skipped("two_responses", PROSE) == "needs_new_content"
    assert forms.check("two_responses", {}, "One answer.\n******\nAnother answer.")
    assert not forms.check("two_responses", {}, "Same.\n******\nSame.")
    assert not forms.check("two_responses", {}, "A\n******\n******\nB")
    assert made("language").values == {"language": "English"}
    assert skipped("language", "Le chat dort dans le jardin avec le chien.") == "not_plain_english"


def test_every_stop_punkt_could_cut_at_counts_toward_the_upper_bound() -> None:
    assert forms.sentence_bounds("Really?! Yes.")[1] == 4  # each stop counts
    assert (
        forms.sentence_bounds("He said \u201cno.\u201d Then left")[1] == 2
    )  # a curly quote follows
    assert forms.sentence_bounds("Stop.\u00bb Go")[1] == 2
    assert forms.sentence_bounds("Dr. Smith came home. He slept.")[0] == 2  # the lower bound holds


def test_contractions_the_word_splitter_cuts_raise_the_capital_bound() -> None:
    assert forms.capital_words_bound("I CANNOT stress this enough.") == 3
    assert forms.capital_words_bound("WHATCHA GONNA do") == 5
    assert forms.capital_words_bound("we wanna go") == 1
    assert forms.capital_words_bound("we wanna") == 0  # wanna is cut only before a space


def test_paragraph_text_keeps_its_own_whitespace() -> None:
    text = "Intro\n\n  - a\n  - b\n\n\n\nEnd"
    assert forms.paragraphs(text) == ["Intro", "  - a\n  - b", "End"]
    m = made("sections", text.replace("- ", "item "))
    assert "Section 2\n  item a\n  item b" in m.answer
    assert skipped("lowercase", PROSE + " Use `ls` here.") == "code"


def test_every_form_has_a_maker_and_a_checker() -> None:
    assert len(forms.FORMS) == 24
    assert forms.fill("Use {words} and {n}.", {"words": ["a", "b"], "n": 3}) == "Use a, b and 3."


# ---- the sentences file -----------------------------------------------------------------------


def test_the_copy_of_the_sentences_file_is_the_approved_one() -> None:
    digest = hashlib.sha256(instruct.SENTENCES.read_bytes()).hexdigest()
    assert digest == instruct.SENTENCES_SHA256
    assert digest.startswith("cb01f117")
    lines = instruct.sentences(instruct.SENTENCES)
    assert sum(len(x) for x in lines.values()) == 113
    assert len(lines) == 24
    assert all(not x.text.endswith(" ") for v in lines.values() for x in v)
    assert lines["sections"][1].text.count("{marker}") == 2


@pytest.mark.parametrize(
    "line",
    [
        "words_fewer | Fewer than {n} words, café.",  # not ASCII
        "word_fewer | Fewer than {n} words.",  # unknown id
        "words_fewer | Few words.",  # a placeholder missing
        "words_fewer | Fewer than {n} words about {word}.",  # a placeholder of another form
        "words_fewer   Fewer than {n} words.",  # no bar
        "quotation | Quote it {.",  # a stray brace
    ],
)
def test_a_bad_sentences_file_is_refused(tmp_path: Path, line: str) -> None:
    p = tmp_path / "s.txt"
    p.write_bytes(f"no_commas | No commas.  \n\n{line}\n".encode())
    with pytest.raises(ConfigError):
        instruct.sentences(p)


def test_blank_lines_and_trailing_spaces_are_dropped(tmp_path: Path) -> None:
    p = tmp_path / "s.txt"
    p.write_text("\nno_commas | No commas.  \n\nsections | {marker} 1, {marker} 2: {n} parts.\n")
    lines = instruct.sentences(p)
    assert [(x.number, x.text) for x in lines["no_commas"]] == [(2, "No commas.")]
    assert lines["sections"][0].number == 4


# ---- the tool ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tok(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A byte-level BPE tokenizer whose ids 0-16 are reserved, as the store's are."""
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    special = [f"<r{i}>" for i in range(17)]
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    t.train_from_iterator([PROSE, TWO, REQUEST] * 5, trainer)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    t.save(str(path))
    return path


ANSWERS = [PROSE, TWO, "Yes, it is.", "* one\n* two", PROSE.replace(",", "")]


def write_store(root: Path, tok_path: Path, n: int = 40, tok_sha: str | None = None) -> Path:
    """A store's training split of n conversations, a few of two exchanges, and its manifest."""
    tok = Tokenizer.from_file(str(tok_path))

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    rendered, recs = [], []
    for i in range(n):
        msgs = [{"role": "user", "content": f"{REQUEST} ({i})"}]
        msgs.append({"role": "assistant", "content": ANSWERS[i % len(ANSWERS)]})
        if i % 7 == 6:
            msgs = msgs + msgs
        r = chat.render(msgs, encode)
        rendered.append(r)
        recs.append({"id": f"src:{i}", "source": "src", "cut": False, "tokens": len(r.ids)})
    split = root / "train"
    split.mkdir(parents=True)
    lengths = [len(r.ids) for r in rendered]
    (split / "000000.bin").write_bytes(np.concatenate([r.ids for r in rendered]).astype("<u2"))
    (split / "000000.idx").write_bytes(np.concatenate([[0], np.cumsum(lengths)]).astype("<u8"))
    (split / "000000.mask").write_bytes(np.concatenate([r.mask for r in rendered]).tobytes())
    (split / "documents.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    manifest = {
        "dtype": "uint16",
        "eos": 0,
        "sep_position": "start",
        "vocab": tok.get_vocab_size(),
        "shards": ["000000.bin"],
        "tokens": [sum(lengths)],
        "documents": [n],
        "chat": {"format": chat.FORMAT, "mask": "uint8-target", "max_doc_tokens": 2048},
        "allow_reserved": [1, 2],
        "stats": {"documents": n, "tokens": sum(lengths)},
    }
    (split / "manifest.json").write_text(json.dumps(manifest))
    sha = tok_sha or hashlib.sha256(tok_path.read_bytes()).hexdigest()
    top = {"fingerprint": "f" * 64, "epochs": 1, "tokenizer": {"sha256": sha}}
    (root / "manifest.json").write_text(json.dumps(top | {"schema": decontam.SFT_STORE}))
    return split


def build(split: Path, tok: Path, out: Path, rows: int = 20, seed: int = 0, *more: str) -> int:
    argv = ["--data", str(split), "--tokenizer", str(tok), "--rows", str(rows), *more]
    return instruct.main([*argv, "--seed", str(seed), "--out", str(out)])


def files(path: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()
    }


def test_the_split_reads_back_with_the_rows_as_made(tok: Path, tmp_path: Path) -> None:
    split = write_store(tmp_path / "store", tok)
    assert build(split, tok, tmp_path / "out") == 0
    new = tmp_path / "out" / "train"
    m = json.loads((new / "manifest.json").read_text())
    recs = [json.loads(x) for x in (new / "documents.jsonl").read_text().splitlines()]
    docs = documents(new, m["vocab"])
    assert len(docs) == len(recs) == 40 + 20
    assert m["epochs"] == epochs_of(new) == 1
    assert (new / "000000.bin").read_bytes() == (split / "000000.bin").read_bytes()
    block = m["instruct"]
    assert (block["parent"], block["rows"], block["seed"]) == ("f" * 64, 20, 0)
    assert block["benchmark_check"].startswith("not run")
    gone = instruct.left_out(instruct.LEFT_OUT, instruct.sentences(instruct.SENTENCES))[0]
    assert block["left_out"] == sorted(gone) == [10, 21, 25, 87, 90, 94, 99, 120, 122, 126]
    assert block["sentences_in_use"] == 113 - 10
    assert block["forms"]["two_responses"] == {"fits": 0, "dropped": {"needs_new_content": 35}}
    assert sum(f.get("made", 0) for f in block["forms"].values()) == 20
    assert 0 < block["token_share"] < 1
    t = Tokenizer.from_file(str(tok))
    lines = instruct.sentences(instruct.SENTENCES)
    parents = set()
    for doc, rec in zip(docs[40:], recs[40:], strict=True):
        start, answer = prompt_of(doc)
        text = t.decode(answer.tolist())
        assert forms.check(rec["form"], rec["values"], text)
        assert rec["line"] not in gone
        sentence = next(x for x in lines[rec["form"]] if x.number == rec["line"])
        # The request is the parent's, then the sentence, and nothing else changed.
        place = {"same line": " ", "after a blank line": "\n\n"}[rec["place"]]
        request = f"{REQUEST} ({rec['parent'][4:]})"
        filled = forms.fill(sentence.text, rec["values"])
        assert t.decode(start.tolist()) == f"user\n{request}{place}{filled}assistant\n"
        assert (rec["change"] is None) == (text in ANSWERS)
        parents.add(rec["parent"])
    assert len(parents) == 20
    assert not any(int(p[4:]) % 7 == 6 for p in parents)


def test_the_same_inputs_give_the_same_bytes_and_another_seed_other_rows(
    tok: Path, tmp_path: Path
) -> None:
    split = write_store(tmp_path / "store", tok)
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        assert build(split, tok, tmp_path / name, seed=seed) == 0
    assert files(tmp_path / "a") == files(tmp_path / "b")
    docs = "train/documents.jsonl"
    assert files(tmp_path / "a")[docs] != files(tmp_path / "c")[docs]


def test_the_new_store_names_itself_to_the_scan(tok: Path, tmp_path: Path) -> None:
    split = write_store(tmp_path / "store", tok)
    assert build(split, tok, tmp_path / "out") == 0
    assert build(split, tok, tmp_path / "other", rows=19) == 0
    fp, sha = decontam.store_identity(tmp_path / "out")
    assert sha == hashlib.sha256(tok.read_bytes()).hexdigest()
    assert fp not in (None, "f" * 64, decontam.store_identity(tmp_path / "other")[0])
    top = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert top["parent"] == "f" * 64
    assert top["epochs"] == 1


def test_the_tool_refuses_what_it_cannot_make(tok: Path, tmp_path: Path) -> None:
    split = write_store(tmp_path / "store", tok)
    assert build(split, tok, tmp_path / "many", rows=10_000) == instruct.EXIT_CONFIG
    assert build(split, tok, tmp_path / "none", rows=0) == instruct.EXIT_CONFIG
    (tmp_path / "there").mkdir()
    assert build(split, tok, tmp_path / "there") == instruct.EXIT_CONFIG
    assert build(tmp_path / "store", tok, tmp_path / "x") == instruct.EXIT_DATA
    assert build(split, tok, tmp_path / "neg", seed=-1) == instruct.EXIT_CONFIG
    (split / "documents.jsonl").write_text(
        "".join(split.joinpath("documents.jsonl").read_text().splitlines(True)[:-1])
    )
    assert build(split, tok, tmp_path / "short") == instruct.EXIT_DATA


def test_a_form_with_every_line_left_out_makes_no_rows(tok: Path, tmp_path: Path) -> None:
    split = write_store(tmp_path / "store", tok)
    left = tmp_path / "left.json"
    gone = {str(n): "test" for n in range(108, 113)}  # every no_commas line
    left.write_text(json.dumps({"about": "", "left_out": gone, "kept": {}}))
    assert build(split, tok, tmp_path / "out", 20, 0, "--left-out", str(left)) == 0
    new = tmp_path / "out" / "train"
    block = json.loads((new / "manifest.json").read_text())["instruct"]
    assert block["forms"]["no_commas"] == {"fits": 0, "dropped": {}}
    assert block["sentences_in_use"] == 113 - 5
    recs = [json.loads(x) for x in (new / "documents.jsonl").read_text().splitlines()]
    made = [r["form"] for r in recs if "form" in r]
    assert len(made) == 20
    assert "no_commas" not in made


@pytest.mark.parametrize(
    "text",
    [
        '{"about": "", "left_out": {"6": "a blank line"}, "kept": {}}',
        '{"about": "", "left_out": {"114x": "no line"}, "kept": {}}',
        '{"about": "", "left_out": {"200": "past the end"}, "kept": {}}',
        '{"about": "", "left_out": {"1": "both"}, "kept": {"1": "both"}}',
        '{"about": "", "left_out": {"1": 1}, "kept": {}}',
        '{"about": "", "left_out": [1], "kept": {}}',
        '{"about": 1, "left_out": {}, "kept": {}}',
        '{"about": "", "left_out": {}}',
        "not JSON",
    ],
)
def test_a_bad_left_out_file_is_refused(tok: Path, tmp_path: Path, text: str) -> None:
    left = tmp_path / "left.json"
    left.write_text(text)
    with pytest.raises(ConfigError):
        instruct.left_out(left, instruct.sentences(instruct.SENTENCES))
    split = write_store(tmp_path / "store", tok)
    code = build(split, tok, tmp_path / "out", 20, 0, "--left-out", str(left))
    assert code == instruct.EXIT_CONFIG


def made_pairs(out: Path) -> list[tuple[str, str]]:
    recs = [json.loads(x) for x in (out / "train" / "documents.jsonl").read_text().splitlines()]
    return [(r["parent"], r["form"]) for r in recs if "form" in r]


def test_a_refused_row_is_left_out_and_counted(tok: Path, tmp_path: Path) -> None:
    split = write_store(tmp_path / "store", tok)
    assert build(split, tok, tmp_path / "a") == 0
    parent, form = made_pairs(tmp_path / "a")[0]
    listed = tmp_path / "refused.json"
    listed.write_text(json.dumps({"about": "", "refused": [{"parent": parent, "form": form}]}))
    assert build(split, tok, tmp_path / "b", 20, 0, "--refused", str(listed)) == 0
    made = made_pairs(tmp_path / "b")
    assert len(made) == 20
    assert (parent, form) not in made
    a, b = (json.loads((tmp_path / x / "manifest.json").read_text()) for x in "ab")
    assert a["instruct"]["refused"] == []
    assert b["instruct"]["refused"] == [[parent, form]]
    was, now = (m["instruct"]["forms"][form] for m in (a, b))
    assert now["fits"] == was["fits"] - 1
    assert now["dropped"]["benchmark_refused"] == 1
    assert a["fingerprint"] != b["fingerprint"]


@pytest.mark.parametrize(
    "text",
    [
        "not JSON",
        '{"refused": []}',
        '{"about": 1, "refused": []}',
        '{"about": "", "refused": {"src:0": "json"}}',
        '{"about": "", "refused": [{"parent": "src:0"}]}',
        '{"about": "", "refused": [{"parent": "src:0", "form": ["json"]}]}',
        '{"about": "", "refused": [{"parent": "src:0", "form": "no_such_form"}]}',
        '{"about": "", "refused": [{"parent": "src:999", "form": "json"}]}',
        # src:6 holds two exchanges, so it is no parent.
        '{"about": "", "refused": [{"parent": "src:6", "form": "json"}]}',
        '{"about": "", "refused": [{"parent": "src:0", "form": "json"}, '
        '{"parent": "src:0", "form": "json"}]}',
        # No row of two_responses is ever made, so the pair fits none.
        '{"about": "", "refused": [{"parent": "src:0", "form": "two_responses"}]}',
    ],
)
def test_a_bad_refused_file_is_refused(tok: Path, tmp_path: Path, text: str) -> None:
    split = write_store(tmp_path / "store", tok)
    listed = tmp_path / "refused.json"
    listed.write_text(text)
    code = build(split, tok, tmp_path / "out", 20, 0, "--refused", str(listed))
    assert code == instruct.EXIT_CONFIG
    assert not (tmp_path / "out").exists()


def test_a_tokenizer_other_than_the_stores_is_refused(tok: Path, tmp_path: Path) -> None:
    split = write_store(tmp_path / "store", tok, tok_sha="0" * 64)
    assert build(split, tok, tmp_path / "out") == instruct.EXIT_CONFIG


def fake_encode(text: str) -> list[int]:
    """One id per character, and two more for each capital; id 5 for a backslash."""
    return [5 if c == "\\" else 17 + ord(c) % 400 for c in text] + [17] * 2 * sum(
        c.isupper() for c in text
    )


def parent(answer: str, ids: tuple[int, ...] | None = None) -> instruct.Parent:
    record = {"id": "src:0", "source": "src"}
    got = tuple(fake_encode(answer)) if ids is None else ids
    return instruct.Parent(0, record, REQUEST, answer, got)


def reason(p: instruct.Parent, form: str) -> str:
    lines = instruct.sentences(instruct.SENTENCES)
    with pytest.raises(forms.NoFitError) as e:
        instruct.attempt(0, p, form, lines, fake_encode)
    return e.value.reason


def test_a_row_that_grows_too_long_is_dropped_not_a_crash() -> None:
    long = " ".join([PROSE.lower()] * 8)  # about 1,400 characters: fits as written
    lines = instruct.sentences(instruct.SENTENCES)
    r, _ = instruct.attempt(0, parent(long), "lowercase", lines, fake_encode)
    assert len(r.ids) <= instruct.MAX_TOKENS
    assert reason(parent(long), "uppercase") == "too_long"


def test_an_answer_that_does_not_re_encode_to_its_ids_is_dropped() -> None:
    assert reason(parent(PROSE, (17, 18)), "words_fewer") == "round_trip"


def test_a_reserved_id_in_a_row_is_a_counted_drop() -> None:
    assert reason(parent(PROSE + " a\\b"), "quotation") == "reserved_in_text"


def test_the_data_files_reach_the_wheel(wheels: dict[str, Path]) -> None:
    with zipfile.ZipFile(wheels["akeratos"]) as zf:
        names = set(zf.namelist())
    assert "akeratos/post/instruction-sentences.txt" in names
    assert "akeratos/post/ifeval-forms.json" in names
    assert "akeratos/post/instruction-sentences-left-out.json" in names
