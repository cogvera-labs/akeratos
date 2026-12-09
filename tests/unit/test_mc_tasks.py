"""The shared multiple-choice task module: rendering, set files, split, metrics.

The expected strings are written by hand from lm-eval v0.4.13's zero-shot templates (the YAMLs and
`hellaswag/utils.py`, `winogrande/preprocess_winogrande.py` at the tag; MMLU's subject YAMLs give each
subject's `description`, which `ConfigurableTask.fewshot_context` puts before the document), and the
expected metrics from its `process_results`, so a drift in `akeratos/eval/tasks.py` shows here.
The first five tasks' files are pinned by SHA-256: published decontamination records name them.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from akeratos.errors import DataMismatchError
from akeratos.eval import tasks
from akeratos.eval.tasks import TASKS, Item, aggregate, encode_pair, read_set, render, set_files

ROWS: dict[str, dict[str, Any]] = {
    "hellaswag": {
        "activity_label": "Removing ice from car",
        "ctx_a": "Then, the man writes over the snow covering the window of a car.",
        "ctx_b": "a woman wearing winter clothes smiles.",
        "endings": [
            " then, the man adds wax to the windshield.",
            "Wipe it off [title] Done [step] now.",
        ],
        "label": "1",
    },
    "arc_easy": {
        "question": "Which is a gas?",
        "choices": {"text": ["ice", "steam", "rock"], "label": ["A", "B", "C"]},
        "answerKey": "B",
    },
    "piqa": {"goal": "Open a jar", "sol1": "Twist the lid.", "sol2": "Freeze it.", "label": 0},
    "winogrande": {
        "sentence": "The cup fell off the table because the _ was wobbly.",
        "option1": "cup",
        "option2": "table",
        "answer": "2",
    },
    "lambada_openai": {"text": "he opened the door and saw his dog"},
    "arc_challenge": {
        "question": "Which is a metal?",
        "choices": {"text": ["wood", "glass", "iron", "salt"], "label": ["1", "2", "3", "4"]},
        "answerKey": "3",
    },
    "openbookqa": {
        "question_stem": "The sun is the source of",
        "choices": {"text": ["water", "light", "soil", "ice"], "label": ["A", "B", "C", "D"]},
        "answerKey": " B",  # lm-eval strips the key's left side
    },
    "social_iqa": {
        "context": "Kai gave Ash a gift.",
        "question": "How would Ash feel?",
        "answerA": "sad",
        "answerB": "thankful",
        "answerC": "bored",
        "label": "2",
    },
    "boolq": {"passage": "Ice is frozen water.", "question": "is ice frozen water", "label": 1},
    "commonsense_qa": {
        "question": " Where do fish live? ",
        "choices": {
            "label": ["A", "B", "C", "D", "E"],
            "text": ["tree", "sea", "desert", "sky", "road"],
        },
        "answerKey": "B",
    },
    "mmlu_continuation": {
        "question": " What is 2 + 2?\n",
        "subject": "high_school_mathematics",
        "choices": ["3", "4", "5", "22"],
        "answer": 1,
    },
}

WANT: dict[str, Item] = {
    "hellaswag": {
        "task": "hellaswag",
        "doc_id": "7",
        "requests": [
            {
                "context": "Removing ice from car: Then, the man writes over the snow covering the "
                "window of a car. A woman wearing winter clothes smiles.",
                "continuation": " then, the man adds wax to the windshield.",
            },
            {
                "context": "Removing ice from car: Then, the man writes over the snow covering the "
                "window of a car. A woman wearing winter clothes smiles.",
                "continuation": " Wipe it off. Done now.",
            },
        ],
        "gold": 1,
    },
    "arc_easy": {
        "task": "arc_easy",
        "doc_id": "7",
        "requests": [
            {"context": "Question: Which is a gas?\nAnswer:", "continuation": " ice"},
            {"context": "Question: Which is a gas?\nAnswer:", "continuation": " steam"},
            {"context": "Question: Which is a gas?\nAnswer:", "continuation": " rock"},
        ],
        "gold": 1,
    },
    "piqa": {
        "task": "piqa",
        "doc_id": "7",
        "requests": [
            {"context": "Question: Open a jar\nAnswer:", "continuation": " Twist the lid."},
            {"context": "Question: Open a jar\nAnswer:", "continuation": " Freeze it."},
        ],
        "gold": 0,
    },
    "winogrande": {
        "task": "winogrande",
        "doc_id": "7",
        "requests": [
            {
                "context": "The cup fell off the table because the cup",
                "continuation": " was wobbly.",
            },
            {
                "context": "The cup fell off the table because the table",
                "continuation": " was wobbly.",
            },
        ],
        "gold": 1,
    },
    "lambada_openai": {
        "task": "lambada_openai",
        "doc_id": "7",
        "requests": [{"context": "he opened the door and saw his", "continuation": " dog"}],
        "gold": 0,
    },
    "arc_challenge": {
        "task": "arc_challenge",
        "doc_id": "7",
        "requests": [
            {"context": "Question: Which is a metal?\nAnswer:", "continuation": " " + c}
            for c in ("wood", "glass", "iron", "salt")
        ],
        "gold": 2,
    },
    "openbookqa": {
        "task": "openbookqa",
        "doc_id": "7",
        "requests": [
            {"context": "The sun is the source of", "continuation": " " + c}
            for c in ("water", "light", "soil", "ice")
        ],
        "gold": 1,
    },
    "social_iqa": {
        "task": "social_iqa",
        "doc_id": "7",
        "requests": [
            {"context": "Q: Kai gave Ash a gift. How would Ash feel?\nA:", "continuation": " " + c}
            for c in ("sad", "thankful", "bored")
        ],
        "gold": 1,
    },
    "boolq": {
        "task": "boolq",
        "doc_id": "7",
        "requests": [
            {
                "context": "Ice is frozen water.\nQuestion: is ice frozen water?\nAnswer:",
                "continuation": " " + c,
            }
            for c in ("no", "yes")
        ],
        "gold": 1,
    },
    "commonsense_qa": {
        "task": "commonsense_qa",
        "doc_id": "7",
        "requests": [
            {
                "context": "Question: Where do fish live?\nA. tree\nB. sea\nC. desert\nD. sky\n"
                "E. road\nAnswer:",
                "continuation": " " + c,
            }
            for c in "ABCDE"
        ],
        "gold": 1,
    },
    "mmlu_continuation": {
        "task": "mmlu_continuation",
        "doc_id": "high_school_mathematics/7",
        "requests": [
            {
                "context": "The following are questions (with answers) about high school "
                "mathematics.\n\nQuestion: What is 2 + 2?\nAnswer:",
                "continuation": " " + c,
            }
            for c in ("3", "4", "5", "22")
        ],
        "gold": 1,
    },
}
# SHA-256 of each first task's file of the items `pinned` renders, made with the code from before
# the six tasks were added.
PINNED = {
    "hellaswag": "91079b9fbf738985308f6ddbaaa2772d9af8cb152fd2ceefffe56fb9ee85bf5b",
    "arc_easy": "d8dcc6890c52fc4bb8953e1bcc1f29ebc35cf73dc7fa7186c3e77b5629a470f2",
    "piqa": "496da6b103369ceeb89698d15ec4719f732efa1e34f319bc68f49951049b3e87",
    "winogrande": "98b5795c6fa553db51d5e0323b14e5d88c88cdb8147a948a590852a34edc720f",
    "lambada_openai": "686cca816dd8f0e9f88a210f40ddf7965ae22499aba9fcd0566570c0047ba5ba",
}
FIVE_SET_ID = "7e6b69bc5b3ce838"  # `pinned`'s five-task set, made with the same code


@pytest.mark.parametrize("task", sorted(ROWS))
def test_render_matches_lm_eval_templates(task: str) -> None:
    assert render(task, ROWS[task], 7) == WANT[task]


def pinned() -> dict[str, list[Item]]:
    """The first five tasks' items from `ROWS`, with variants that reach each template's edges."""
    rows: dict[str, list[dict[str, Any]]] = {t: [ROWS[t]] for t in PINNED}
    rows["hellaswag"].append(
        ROWS["hellaswag"] | {"ctx_b": "", "endings": ["  [header] x [step]", "y"]}
    )
    rows["arc_easy"].append(ROWS["arc_easy"] | {"question": "Où est-il?  "})
    rows["piqa"].append(ROWS["piqa"] | {"goal": "Boil  water\n", "label": "1"})
    rows["winogrande"].append(ROWS["winogrande"] | {"sentence": "A _ B.  ", "answer": "1"})
    rows["lambada_openai"].append({"text": "two  spaces end"})
    return {t: [render(t, r, i) for i, r in enumerate(rs)] for t, rs in rows.items()}


def test_the_first_five_tasks_render_their_published_bytes() -> None:
    items = pinned()
    for t, its in items.items():
        body = b"".join(tasks.item_line(i) for i in its)
        assert hashlib.sha256(body).hexdigest() == PINNED[t], t
    assert set_files(sources(), items, "test")[0] == FIVE_SET_ID
    eleven = items | {t: [render(t, ROWS[t], 0)] for t in TASKS if t not in PINNED}
    assert set_files(sources(), eleven, "test")[0] != FIVE_SET_ID


def test_the_task_table_is_the_base_suites_eleven() -> None:
    assert sorted(TASKS) == sorted(
        [
            *("arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"),
            *("arc_challenge", "openbookqa", "social_iqa", "boolq", "commonsense_qa"),
            "mmlu_continuation",
        ]
    )
    assert "sciq" not in TASKS  # CC-BY-NC: non-commercial data is out
    assert "mmlu" not in TASKS  # the letter form sits at chance for a base model this small
    assert TASKS["winogrande"].metrics() == ("acc",)
    assert TASKS["lambada_openai"].metrics() == ("acc", "perplexity")
    assert TASKS["hellaswag"].metrics() == ("acc", "acc_norm", "acc_bytes")
    assert {t: s.headline for t, s in TASKS.items()} == {  # each task's headline metric
        "arc_easy": "acc",
        "hellaswag": "acc_norm",
        "lambada_openai": "acc",
        "piqa": "acc",
        "winogrande": "acc",
        "arc_challenge": "acc_norm",
        "openbookqa": "acc_norm",
        "social_iqa": "acc",
        "boolq": "acc",
        "commonsense_qa": "acc",
        "mmlu_continuation": "acc",
    }
    assert len(tasks.MMLU_SUBJECTS) == 57
    for spec in TASKS.values():
        assert spec.headline in spec.metrics()
        for f in spec.files:
            re.compile(f)


@pytest.mark.parametrize(
    ("task", "change"),
    [
        ("hellaswag", {"endings": "not a list"}),
        ("hellaswag", {"label": "x"}),
        ("hellaswag", {"label": "4"}),
        ("arc_easy", {"answerKey": "D"}),
        ("arc_easy", {"choices": {"text": ["a"], "label": ["A", "B"]}}),
        ("piqa", {"sol2": None}),
        ("winogrande", {"sentence": "no blank here"}),
        ("winogrande", {"answer": "3"}),
        ("lambada_openai", {"text": "oneword"}),
        ("arc_challenge", {"answerKey": "5"}),
        ("openbookqa", {"answerKey": "E"}),
        ("social_iqa", {"label": "4"}),
        ("social_iqa", {"label": 2}),
        ("boolq", {"label": 2}),
        ("commonsense_qa", {"answerKey": "F"}),
        ("commonsense_qa", {"choices": {"label": ["A"], "text": ["only one"]}}),
        ("mmlu_continuation", {"subject": "all"}),
        ("mmlu_continuation", {"answer": 4}),
        ("mmlu_continuation", {"choices": "4"}),
    ],
)
def test_render_refuses_bad_rows(task: str, change: dict[str, Any]) -> None:
    with pytest.raises(DataMismatchError):
        render(task, ROWS[task] | change, 0)


def test_check_item_refuses_bad_shapes() -> None:
    good = WANT["arc_easy"]
    assert tasks.check_item(json.loads(json.dumps(good))) == good
    bad: list[object] = [
        good | {"task": "sciq"},
        good | {"gold": 3},
        good | {"gold": True},
        good | {"doc_id": 7},
        good | {"extra": 1},
        good | {"requests": [{"context": "q", "continuation": "no delimiter"}]},
        good | {"requests": [{"context": "", "continuation": " a"}]},
        WANT["lambada_openai"] | {"requests": WANT["lambada_openai"]["requests"] * 2},
        [good],
    ]
    for b in bad:
        with pytest.raises(DataMismatchError):
            tasks.check_item(b)


def words(s: str) -> list[int]:
    """A merge-sensitive toy encoder: each ' word' or run of spaces is one token."""
    return [sum(map(ord, w)) % 997 + 17 for w in re.findall(r" ?\S+| +", s)]


def test_encode_pair_moves_trailing_spaces_and_splits_the_whole() -> None:
    ids, n = encode_pair(words, "the cat ", "sat", prefix=[0])
    assert ids == [0, *words("the cat sat")]
    assert n == 1
    assert ids[-1] == words(" sat")[0]
    ids, n = encode_pair(words, "Answer:", " Twist the lid.")
    assert ids == words("Answer: Twist the lid.")
    assert n == 3
    ids, n = encode_pair(lambda s: [ord(c) for c in s], "ab", "cd", prefix=[])  # code points as ids
    assert (ids, n) == ([ord(c) for c in "abcd"], 2)


def test_encode_pair_cuts_from_the_left_and_keeps_the_continuation() -> None:
    ctx = " ".join(f"w{i}" for i in range(50))
    full, n = encode_pair(words, ctx, " end", prefix=[0])
    cut, m = encode_pair(words, ctx, " end", prefix=[0], max_len=10)
    assert m == n == 1
    assert cut == full[-11:]
    assert len(cut) == 11
    short, _ = encode_pair(words, "a", " b", prefix=[0], max_len=10)
    assert short == [0, *words("a b")]
    with pytest.raises(ValueError, match="exceeds"):
        encode_pair(words, "a", " b c d", max_len=2)
    with pytest.raises(ValueError, match="prefix"):
        encode_pair(words, "", " b")
    assert encode_pair(words, "", " b", prefix=[0]) == ([0, *words(" b")], 1)


def mc_item(conts: list[str], gold: int, task: str = "hellaswag") -> Item:
    return {
        "task": task,
        "doc_id": "0",
        "requests": [{"context": "q", "continuation": c} for c in conts],
        "gold": gold,
    }


def test_aggregate_follows_lm_eval_process_results() -> None:
    """acc on Σ log p; acc_norm on Σ log p / len(choice); acc_bytes on its UTF-8 bytes."""
    a = mc_item([" ab", " abcdefgh"], 1)  # norm flips the raw argmax to the long choice
    b = mc_item([" x", " y"], 0)  # a tie goes to the first choice
    c = mc_item([" é", " ee"], 0)  # 1 character but 2 bytes against 2 and 2
    res = [
        [(-2.0, False), (-3.0, False)],
        [(-1.0, True), (-1.0, True)],
        [(-1.5, False), (-2.0, False)],
    ]
    got = aggregate("hellaswag", [a, b, c], res)
    acc, norm, nbytes = np.array([0.0, 1, 1]), np.array([1.0, 1, 0]), np.array([1.0, 1, 1])
    assert got["n"] == 3
    assert got["headline"] == "acc_norm"
    for k, v in (("acc", acc), ("acc_norm", norm), ("acc_bytes", nbytes)):
        assert got[k] == pytest.approx(v.mean())
        sd = math.sqrt(sum((x - v.mean()) ** 2 for x in v) / (len(v) - 1))  # lm-eval mean_stderr
        assert got[k + "_stderr"] == pytest.approx(sd / math.sqrt(len(v)))
    w = aggregate(
        "winogrande", [mc_item([" x", " x"], 1, "winogrande")], [[(-2.0, False), (-1.0, False)]]
    )
    assert w["acc"] == 1.0
    assert "acc_norm" not in w
    assert math.isnan(w["acc_stderr"])


def test_aggregate_cloze_reports_greedy_acc_and_perplexity() -> None:
    items: list[Item] = [WANT["lambada_openai"]] * 3
    ll = [-1.0, -2.0, -4.0]
    got = aggregate("lambada_openai", items, [[(x, x > -1.5)] for x in ll])
    assert got["acc"] == pytest.approx(1 / 3)
    ppl = math.exp(-np.mean(ll))  # lm-eval's perplexity aggregation
    assert got["perplexity"] == pytest.approx(ppl)
    assert got["perplexity_stderr"] == pytest.approx(ppl * np.std(ll, ddof=1) / math.sqrt(3))
    with pytest.raises(ValueError, match="0 results"):
        aggregate("lambada_openai", items, [])


def sources() -> dict[str, dict[str, object]]:
    return {
        t: {
            "repo": s.repo,
            "revision": "ab" * 20,
            "config": s.config,
            "split": s.split,
            "source": {"path": "x.parquet", "size": 1, "sha256": "00" * 32},
            "licence_tag": s.licence,
            "licence_override": False,
        }
        for t, s in TASKS.items()
    }


def write(root: Path, files: dict[str, bytes]) -> None:
    root.mkdir(parents=True)
    for name, body in files.items():
        (root / name).write_bytes(body)


def test_a_set_round_trips_and_its_id_is_its_inputs(tmp_path: Path) -> None:
    items = {t: [WANT[t], WANT[t] | {"doc_id": "8"}] for t in TASKS}
    set_id, files = set_files(sources(), items, "test")
    again, _ = set_files(sources(), items, "another commit")
    assert again == set_id
    assert re.fullmatch(r"[0-9a-f]{16}", set_id)
    write(tmp_path / set_id, files)
    m, got = read_set(tmp_path / set_id)
    assert got == items
    assert m["set_id"] == set_id
    sums = (tmp_path / set_id / "SHA256SUMS").read_text().splitlines()
    for line in sums:
        h, name = line.split("  ")
        assert hashlib.sha256((tmp_path / set_id / name).read_bytes()).hexdigest() == h
    _, some = read_set(tmp_path / set_id, ["piqa"])
    assert list(some) == ["piqa"]
    changed = sources()
    changed["piqa"]["revision"] = "cd" * 20
    assert set_files(changed, items, "test")[0] != set_id


def test_an_item_holding_a_unicode_line_separator_reads_back_whole(tmp_path: Path) -> None:
    """`str.splitlines` breaks at U+0085, U+2028 and U+2029, which JSON leaves unescaped in a
    string; one MMLU question holds U+0085."""
    odd: Item = {
        "task": "piqa",
        "doc_id": "8",
        "requests": [
            {
                "context": "Question: help to create\x85 a jar\u2028\nAnswer:",
                "continuation": " a\u2029b",
            },
            {"context": "Question: help to create\x85 a jar\u2028\nAnswer:", "continuation": " c"},
        ],
        "gold": 1,
    }
    items = {"piqa": [WANT["piqa"], odd]}
    set_id, files = set_files(sources(), items, "test")
    assert files["piqa.jsonl"].count(b"\n") == 2
    write(tmp_path / set_id, files)
    assert read_set(tmp_path / set_id)[1] == items


def test_read_set_refuses_a_changed_set(tmp_path: Path) -> None:
    items = {"piqa": [WANT["piqa"], WANT["piqa"] | {"doc_id": "8"}]}
    _, files = set_files(sources(), items, "test")
    cases: dict[str, dict[str, bytes]] = {
        "tampered": files | {"piqa.jsonl": files["piqa.jsonl"].replace(b"Freeze", b"Boil")},
        "missing": {k: v for k, v in files.items() if k != "piqa.jsonl"},
        "schema": files
        | {"manifest.json": files["manifest.json"].replace(b"mc-set/v1", b"mc-set/v0")},
    }
    dup_items = {"piqa": [WANT["piqa"], WANT["piqa"]]}
    cases["repeated"] = set_files(sources(), dup_items, "test")[1]
    for name, fs in cases.items():
        write(tmp_path / name, fs)
        with pytest.raises(DataMismatchError):
            read_set(tmp_path / name)
    write(tmp_path / "ok", files)
    with pytest.raises(DataMismatchError, match="no manifest row"):
        read_set(tmp_path / "ok", ["hellaswag"])


def test_decontam_files_drop_their_doc_ids_and_refuse_another_set(tmp_path: Path) -> None:
    items: dict[str, list[Item]] = {"piqa": [{**WANT["piqa"], "doc_id": str(i)} for i in range(3)]}
    set_id, files = set_files(sources(), items, "test")
    write(tmp_path / set_id, files)
    m, got = read_set(tmp_path / set_id)
    sha, tok, fp = hashlib.sha256(files["piqa.jsonl"]).hexdigest(), "ab" * 32, "9545f2d205efd574"
    report = {"complete": True, "tokenizer_sha256": tok, "store": {"fingerprint": fp}}

    def decontam(name: str, **over: object) -> Path:
        d: dict[str, object] = {"schema": tasks.DECONTAM_SCHEMA, "task_sha256": sha, "drop": ["1"]}
        (tmp_path / name).mkdir()
        (tmp_path / name / "piqa.decontam.json").write_text(
            json.dumps(d | {"report": report} | over)
        )
        return tmp_path / name

    ok = decontam("ok")
    (ok / "sft.decontam.json").write_text("not read")  # the SFT drop list shares the directory
    kept, rec = tasks.read_decontam(ok, m, got, tok, fp)
    assert [i["doc_id"] for i in kept["piqa"]] == ["0", "2"]
    body = (tmp_path / "ok" / "piqa.decontam.json").read_bytes()
    want = {"sha256": hashlib.sha256(body).hexdigest(), "dropped": 1, "kept": 2}
    assert rec == {"dir": str(tmp_path / "ok"), "piqa": want}
    bad: dict[str, tuple[dict[str, object], str]] = {
        "stale": ({"task_sha256": "0" * 64}, "task_sha256"),
        "schema": ({"schema": "metalforge.eval-decontam/v0"}, "schema"),
        "unknown": ({"drop": ["9"]}, "not in piqa"),
        "repeated": ({"drop": ["1", "1"]}, "repeats"),
        "not-strings": ({"drop": [1]}, "not a list of strings"),
        "sample": ({"report": report | {"complete": False}}, "complete"),
        "no-report": ({"report": None}, "report"),
        "tokenizer": ({"report": report | {"tokenizer_sha256": "cd" * 32}}, "tokenizer"),
        "store": ({"report": report | {"store": {"fingerprint": "0" * 16}}}, "store"),
    }
    for name, (over, why) in bad.items():
        with pytest.raises(DataMismatchError, match=why):
            tasks.read_decontam(decontam(name, **over), m, got, tok, fp)
    with pytest.raises(DataMismatchError, match="not readable"):
        tasks.read_decontam(tmp_path / "none", m, got, tok, fp)


def test_several_decontam_folders_drop_their_union(tmp_path: Path) -> None:
    """The store's folder first, then one per other training set; each scan is checked."""
    items: dict[str, list[Item]] = {"piqa": [{**WANT["piqa"], "doc_id": str(i)} for i in range(4)]}
    set_id, files = set_files(sources(), items, "test")
    write(tmp_path / set_id, files)
    m, got = read_set(tmp_path / set_id)
    sha, tok, fp = hashlib.sha256(files["piqa.jsonl"]).hexdigest(), "ab" * 32, "9545f2d205efd574"

    def folder(name: str, drop: list[str], store: str | None, **over: object) -> Path:
        report = {"complete": True, "tokenizer_sha256": tok, "store": {"fingerprint": store}}
        d = {"schema": tasks.DECONTAM_SCHEMA, "task_sha256": sha, "drop": drop, "report": report}
        (tmp_path / name).mkdir()
        (tmp_path / name / "piqa.decontam.json").write_text(json.dumps(d | over))
        return tmp_path / name

    store, mix = folder("store", ["1"], fp), folder("mix", ["1", "3"], "c0ffee")
    one, one_rec = tasks.read_decontam([store], m, got, tok, fp)
    assert (one, one_rec) == tasks.read_decontam(store, m, got, tok, fp)  # one folder: as before
    kept, rec = tasks.read_decontam([store, mix], m, got, tok, fp)
    assert [i["doc_id"] for i in kept["piqa"]] == ["0", "2"]
    assert rec["dirs"] == [str(store), str(mix)]
    assert rec["piqa"] == {"dropped": 2, "kept": 2}
    folders: Any = rec["folders"]
    assert [f["store"] for f in folders] == [fp, "c0ffee"]
    assert [f["piqa"]["dropped"] for f in folders] == [1, 2]
    assert folders[0] == one_rec | {"store": fp}
    report = {"complete": True, "tokenizer_sha256": tok, "store": {"fingerprint": "c0ffee"}}
    bad = [
        (folder("stale", [], "c0ffee", task_sha256="0" * 64), "task_sha256"),
        (folder("sample", [], "c0ffee", report=report | {"complete": False}), "complete"),
        (folder("tok", [], "c0ffee", report=report | {"tokenizer_sha256": "cd" * 32}), "tokenizer"),
        (folder("none", ["0"], None), "name no store"),
    ]
    for other, why in bad:
        with pytest.raises(DataMismatchError, match=why):
            tasks.read_decontam([store, other], m, got, tok, fp)
    with pytest.raises(DataMismatchError, match="store"):  # the store's own scan comes first
        tasks.read_decontam([mix, store], m, got, tok, fp)
    with pytest.raises(DataMismatchError, match="twice"):
        tasks.read_decontam([store, store], m, got, tok, fp)
