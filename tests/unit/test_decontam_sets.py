"""The scan of every set a model trained on: the base store, a mix component and the chat store.

Items are tokenised once, for the base store. A component or the chat store is scanned with them
when its own files record the same tokenizer, and its records name its own fingerprint, so the
scorer takes its folder after the store's. Run on a word-level fixture tokenizer, never SmolLM2's.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from akeratos.data import decontam
from akeratos.data.decontam import read_items
from akeratos.errors import DataMismatchError
from akeratos.eval import tasks
from akeratos.eval.tasks import TASKS, read_set, render, set_files
from tests.unit.test_decontam import (
    FP,
    SCRIPT,
    SHA,
    V,
    fixture_tokenizer,
    header,
    rand_doc,
    write_items,
    write_train,
)
from tests.unit.test_mc_tasks import ROWS, sources

CFP = "c" * 64  # a component's fingerprint
TEXT = {  # the field of each task's row that holds its main text
    "hellaswag": "ctx_a",
    "arc_easy": "question",
    "arc_challenge": "question",
    "piqa": "goal",
    "winogrande": "sentence",
    "lambada_openai": "text",
    "openbookqa": "question_stem",
    "social_iqa": "context",
    "boolq": "passage",
    "commonsense_qa": "question",
    "mmlu_continuation": "question",
}


def set_store_files(store: Path, fingerprint: str, tokenizer: str | None, **inputs: str) -> Path:
    """`fingerprint.json` as a data store or a mix component writes it."""
    ins = inputs | ({"tokenizer_sha256": tokenizer} if tokenizer else {})
    (store / "fingerprint.json").write_text(json.dumps({"fingerprint": fingerprint, "inputs": ins}))
    return store


def component(root: Path, docs: list[np.ndarray], tokenizer: str = SHA) -> Path:
    """A mix component: a store split, and a fingerprint naming the base store and its tokenizer."""
    store = write_train(root, [docs])
    return set_store_files(store, CFP, tokenizer, store_fingerprint=FP)


def scan(store: Path, items: list[Path], out: Path) -> int:
    return decontam.main(["--store", str(store), "--items", *map(str, items), "--out", str(out)])


def test_a_component_is_scanned_and_its_record_names_it(tmp_path: Path) -> None:
    item = rand_doc(1, 20)
    comp = component(
        tmp_path / "stories", [rand_doc(2, 30), np.concatenate([rand_doc(3, 4), item])]
    )
    evals = [
        {"id": "0", "segments": [item.tolist()]},
        {"id": "1", "segments": [rand_doc(4, 20).tolist()]},
    ]
    a = write_items(tmp_path / "piqa.items.jsonl", header(items=2), evals)
    assert scan(comp, [a], tmp_path / "out") == 0
    rec = json.loads((tmp_path / "out/piqa.decontam.json").read_text())
    assert rec["drop"] == ["0"]
    assert rec["report"]["store"]["fingerprint"] == CFP
    assert rec["report"]["tokenizer_sha256"] == SHA


def test_a_component_tokenised_otherwise_is_refused(tmp_path: Path) -> None:
    comp = component(tmp_path / "stories", [rand_doc(2, 30)], tokenizer="b" * 64)
    a = write_items(tmp_path / "piqa.items.jsonl", header(), [{"id": "0", "segments": []}])
    assert scan(comp, [a], tmp_path / "out") == decontam.EXIT_DATA
    with pytest.raises(DataMismatchError, match="tokenised with tokenizer"):
        read_items(a, V, CFP, "b" * 64)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("tokenizer", ["b" * 64, None])
def test_items_for_the_base_store_are_refused_by_another_base_store(
    tmp_path: Path, tokenizer: str | None
) -> None:
    """Another store with another tokenizer, or one that records none, refuses them as before."""
    store = set_store_files(
        write_train(tmp_path / "other", [[rand_doc(2, 30)]]), "0" * 64, tokenizer
    )
    a = write_items(tmp_path / "piqa.items.jsonl", header(), [{"id": "0", "segments": []}])
    assert scan(store, [a], tmp_path / "out") == decontam.EXIT_DATA
    with pytest.raises(DataMismatchError, match="tokenis"):
        read_items(a, V, "0" * 64, tokenizer)


def chat_store(root: Path, docs: list[np.ndarray], tokenizer: str = SHA) -> Path:
    """A chat store: a split whose documents hold the markers 1 and 2, and only `manifest.json`."""
    store = write_train(root, [docs])
    (store / "fingerprint.json").unlink()
    m = {"schema": decontam.SFT_STORE, "fingerprint": "d" * 64, "tokenizer": {"sha256": tokenizer}}
    (store / "manifest.json").write_text(json.dumps(m))
    return store


def test_the_chat_store_is_scanned_and_a_marker_breaks_an_ngram(tmp_path: Path) -> None:
    """Item 0 sits inside a message; item 1's 13-grams occur only across a marker."""
    inside, across = rand_doc(1, 20), rand_doc(2, 20)
    turn = [1, *rand_doc(3, 2), *inside, 2, 1, *rand_doc(4, 2), *across[:10], 2, *across[10:]]
    store = chat_store(tmp_path / "chat", [rand_doc(5, 30), np.array(turn, "<u2")])
    evals = [{"id": "0", "segments": [inside.tolist()]}, {"id": "1", "segments": [across.tolist()]}]
    a = write_items(tmp_path / "piqa.items.jsonl", header(items=2), evals)
    assert scan(store, [a], tmp_path / "out") == 0
    rec = json.loads((tmp_path / "out/piqa.decontam.json").read_text())
    assert rec["drop"] == ["0"]
    assert rec["report"]["store"]["fingerprint"] == "d" * 64
    other = chat_store(tmp_path / "chat2", [rand_doc(5, 30)], tokenizer="b" * 64)
    assert scan(other, [a], tmp_path / "out2") == decontam.EXIT_DATA


def long_row(task: str, k: int) -> dict[str, Any]:
    """`ROWS[task]` with its main text made of twelve words of its own."""
    words = [f"{task[:2]}{k}x{i}" for i in range(12)]
    if task == "winogrande":
        words.insert(6, "_")
    return ROWS[task] | {TEXT[task]: " ".join(words)}


def eleven_task_set(root: Path) -> Path:
    items = {t: [render(t, long_row(t, k), k) for k in range(2)] for t in TASKS}
    set_id, files = set_files(sources(), items, "test")
    (root / set_id).mkdir(parents=True)
    for name, body in files.items():
        (root / set_id / name).write_bytes(body)
    return root / set_id


def segment_words(items_file: Path, vocab: dict[str, int]) -> list[str]:
    """The words of the first item's one segment."""
    words = {i: w for w, i in vocab.items()}
    (seg,) = json.loads(items_file.read_text().split("\n")[1])["segments"]
    return [words[i] for i in seg]


def test_eleven_tasks_from_items_to_the_scorers_union(tmp_path: Path) -> None:
    """Items for the eleven tasks; a scan of the base store and of a component; the scorer drops
    the union of both and records both stores."""
    evals = eleven_task_set(tmp_path / "evals")
    manifest, items = read_set(evals)
    texts = [
        r["context"] + r["continuation"]
        for its in items.values()
        for i in its
        for r in i["requests"]
    ]
    base = tmp_path / "base"
    base.mkdir()
    vocab = fixture_tokenizer(base, sorted({w for t in texts for w in t.split()}))
    assert len(vocab) < V
    tok = hashlib.sha256((base / "tokenizer/tokenizer.json").read_bytes()).hexdigest()
    cmd = [sys.executable, "-I", "-B", str(SCRIPT.resolve()), "--store", str(base), "--tasks"]
    cmd += [str(evals / f"{t}.jsonl") for t in TASKS]
    (base / "fingerprint.json").write_text(json.dumps({"fingerprint": FP}))  # read by the script
    done = subprocess.run(
        [*cmd, "--out", str(tmp_path / "items")],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    files = {t: tmp_path / "items" / f"{t}.items.jsonl" for t in TASKS}
    gold = {t: [read_items(f, V, FP).segments[k][0] for k in range(2)] for t, f in files.items()}
    # The script's rule, gold context plus continuation; MMLU's from its question on:
    for t in TASKS:
        req = items[t][0]["requests"][items[t][0]["gold"]]
        whole = (req["context"] + req["continuation"]).split()
        want = whole[whole.index("Question:") :] if t == "mmlu_continuation" else whole
        assert segment_words(files[t], vocab) == want
    assert segment_words(files["boolq"], vocab)[:2] == ["bo0x0", "bo0x1"]  # the passage
    assert segment_words(files["social_iqa"], vocab)[:2] == ["Q:", "so0x0"]  # the context
    write_train(base, [[rand_doc(1, 30), gold["boolq"][0]]])
    set_store_files(base, FP, tok)
    comp = component(
        tmp_path / "comp", [gold["boolq"][1], rand_doc(2, 9), gold["mmlu_continuation"][0]], tok
    )
    assert scan(base, list(files.values()), tmp_path / "base-out") == 0
    assert scan(comp, list(files.values()), tmp_path / "comp-out") == 0
    dirs = [tmp_path / "base-out", tmp_path / "comp-out"]
    kept, rec = tasks.read_decontam(dirs, manifest, items, tok, FP)
    assert [i["doc_id"] for i in kept["boolq"]] == []
    assert [i["doc_id"] for i in kept["mmlu_continuation"]] == ["high_school_mathematics/1"]
    assert all(len(kept[t]) == 2 for t in TASKS if t not in ("boolq", "mmlu_continuation"))
    folders: Any = rec["folders"]
    assert [f["store"] for f in folders] == [FP, CFP]
    assert rec["boolq"] == {"dropped": 2, "kept": 0}
    with pytest.raises(DataMismatchError, match="store"):  # the component's scan cannot come first
        tasks.read_decontam(dirs[::-1], manifest, items, tok, FP)


def test_an_mmlu_subject_line_drops_no_other_item(tmp_path: Path) -> None:
    """A page holding one MMLU prompt drops that item, not the others of its subject."""
    line = "The following are questions (with answers) about " + " ".join(f"s{i}" for i in range(9))
    rows = [
        {
            "task": "mmlu_continuation",
            "doc_id": f"s/{k}",
            "requests": [{"context": f"{line}.\n\nQuestion: {q}\nAnswer:", "continuation": " a"}],
            "gold": 0,
        }
        for k, q in enumerate([" ".join(f"{c}{i}" for i in range(14)) for c in "qr"])
    ]
    assert len(line.split()) >= 13
    task = tmp_path / "mmlu_continuation.jsonl"
    task.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    store = tmp_path / "store"
    store.mkdir()
    text = rows[0]["requests"][0]["context"] + " a"
    vocab = fixture_tokenizer(
        store, sorted({w for r in rows for w in r["requests"][0]["context"].split()} | {"a"})
    )
    page = np.array([vocab[w] for w in text.split()], "<u2")
    write_train(store, [[rand_doc(1, 30), page]])
    cmd = [sys.executable, "-I", "-B", str(SCRIPT.resolve()), "--store", str(store)]
    cmd += ["--tasks", str(task), "--out", str(tmp_path / "items")]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    assert done.returncode == 0, done.stderr
    assert scan(store, [tmp_path / "items/mmlu_continuation.items.jsonl"], tmp_path / "out") == 0
    assert json.loads((tmp_path / "out/mmlu_continuation.decontam.json").read_text())["drop"] == [
        "s/0"
    ]


def test_a_store_that_records_no_identity_is_refused(tmp_path: Path) -> None:
    store = write_train(tmp_path / "bare", [[rand_doc(2, 30)]])
    (store / "fingerprint.json").unlink()
    a = write_items(tmp_path / "piqa.items.jsonl", header(), [{"id": "0", "segments": []}])
    assert scan(store, [a], tmp_path / "out") == decontam.EXIT_DATA
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("manifest.json", json.dumps({"schema": decontam.SFT_STORE, "fingerprint": "d" * 64})),
        ("fingerprint.json", "{not json"),
        ("fingerprint.json", "[]"),
    ],
)
def test_unreadable_identity_files_exit_22(tmp_path: Path, name: str, body: str) -> None:
    store = write_train(tmp_path / "bad", [[rand_doc(2, 30)]])
    (store / "fingerprint.json").unlink()
    (store / name).write_text(body)
    a = write_items(tmp_path / "piqa.items.jsonl", header(), [{"id": "0", "segments": []}])
    assert scan(store, [a], tmp_path / "out") == decontam.EXIT_DATA
    with pytest.raises(DataMismatchError, match="bad: no readable"):
        decontam.store_identity(store)
