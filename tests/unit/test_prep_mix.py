"""The mid-training mix's preparation script, against a fake Hub.

`scripts/data/prepare_mix.py` runs in a fresh `python -I -B` process through
`prep_evals_entry.py`, as it runs on the Mac, over crafted JSON-lines and Parquet files and a
tokenizer trained on a few lines that stands in for SmolLM2's. Its pure parts (the licence
classes, the renderers, the chunking, the arithmetic) are also loaded here and called directly.
Nothing here reaches the network.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from akeratos.data.decontam import Scan, store_meta
from akeratos.data.store import Split
from tests.support.byfile import ROOT, load

SCRIPT = ROOT / "scripts" / "data" / "prepare_mix.py"
ENTRY = Path(__file__).with_name("prep_evals_entry.py")
mix = load("scripts/data/prepare_mix.py", "prepare_mix")
PINS: dict[str, tuple[str, str, Any]] = mix.PINS
REV = {p: hashlib.sha256(p.encode()).hexdigest()[:40] for p in PINS}
LIVE = {p: hashlib.sha256((p + "live").encode()).hexdigest()[:40] for p in PINS}
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", *[f"<r{i}>" for i in range(3, 17)]]
WORDS = [
    "the",
    "cat",
    "sat",
    "on",
    "a",
    "mat",
    "and",
    "the",
    "dog",
    "ran",
    "far",
    "away",
    "from",
    "home",
    "in",
    "the",
    "rain",
]
CONSTANTS = {"ARITH_TOKENS": 3000, "BATCH_ROWS": 64}
Change = Callable[[dict[str, Any]], None]
CC_BY = "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"


def prose(seed: int, paragraphs: int, words: int = 60) -> str:
    out = []
    for p in range(paragraphs):
        ws = [WORDS[(seed * 7 + p * 3 + i * i) % len(WORDS)] for i in range(words)]
        out.append(" ".join(ws).capitalize() + ".")
    return "\n\n".join(out)


BOOK = (
    "The Project Gutenberg eBook of A Tale\n\n*** START OF THE PROJECT GUTENBERG EBOOK A TALE ***\n"
    + prose(1, 120)
    + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK A TALE ***\nLicence text here.\n"
)


def pile_row(i: int, text: str, licence: str | None, language: str = "en") -> dict[str, Any]:
    md: dict[str, Any] = {"license": licence, "title": f"t{i}", "url": f"u{i}", "provenance": "p"}
    md |= {"language": language}
    return {"id": str(i), "text": text, "source": "s", "added": "2025", "metadata": md}


PILE: dict[str, dict[str, list[dict[str, Any]]]] = {
    "gutenberg": {
        "project_gutenberg-dolma-0000.json.gz": [
            pile_row(1, BOOK, "Public Domain"),
            pile_row(2, prose(2, 3), "Public Domain", language="fr"),
            pile_row(3, prose(3, 4), "Copyrighted"),
            pile_row(4, "A short tale.", "Public Domain"),
        ],
        "project_gutenberg-dolma-0001.json.gz": [pile_row(5, "Never read.", "Public Domain")],
    },
    "libretexts": {
        "libretexts-0000.json.gz": [
            pile_row(10, prose(10, 30), CC_BY),
            pile_row(16, "A lone surrogate \ud800 here.", CC_BY),
            pile_row(
                11,
                prose(11, 2),
                "Creative Commons - Attribution - ShareAlike - "
                "https://creativecommons.org/licenses/by-sa/4.0/",
            ),
            pile_row(12, prose(12, 2), "GNU Free Documentation License"),
            pile_row(
                13,
                prose(13, 2),
                "Creative Commons - Attribution - NonCommercial - "
                "https://creativecommons.org/licenses/by-nc/4.0/",
            ),
            pile_row(14, prose(14, 2), None),
            pile_row(15, prose(15, 2), "Public Domain"),
        ]
    },
    "pressbooks": {
        "pressbooks-0000.json.gz": [
            pile_row(20, prose(20, 2), "CC0 - https://creativecommons.org/publicdomain/zero/1.0/"),
            pile_row(
                21,
                prose(21, 2),
                "Creative Commons - Attribution - NoDerivatives - "
                "https://creativecommons.org/licenses/by-nd/4.0/",
            ),
        ]
    },
    "oercommons": {"oercommons-0000.json.gz": [pile_row(30, prose(30, 2), "Public Domain")]},
}
AQUA = [
    {
        "question": "A bag costs $2. How much do 3 bags cost?",
        "options": ["A)5", "B)6", "C)7"],
        "rationale": "3 * 2 = 6\nAnswer is B.",
        "correct": "B",
    },
    {"question": "q2?", "options": ["A)1"], "rationale": "w", "correct": "D"},
    {"question": "q3?", "options": ["A)1"], "rationale": "", "correct": "A"},
]
QASC = [
    {
        "id": "q1",
        "question": "What do cats sit on?",
        "choices": {"text": ["mats", "rain"], "label": ["A", "B"]},
        "answerKey": "A",
        "fact1": "cats sit on mats",
        "fact2": "Mats are flat.",
        "combinedfact": "c",
        "formatted_question": "f",
    }
]
COSMOS = [
    {
        "id": "c1",
        "context": "The dog ran home in the rain.",
        "question": "Why was the dog wet?",
        "answer0": "It swam.",
        "answer1": "It was raining.",
        "answer2": "None of the above.",
        "answer3": "It was hot.",
        "label": 1,
    },
    {
        "id": "c2",
        "context": "x",
        "question": "y?",
        "answer0": "a",
        "answer1": "b",
        "answer2": "c",
        "answer3": "d",
        "label": -1,
    },
    {
        "id": "c3",
        "context": "x",
        "question": "y?",
        "answer0": "a",
        "answer1": "b",
        "answer2": "  None of the above choices .",
        "answer3": "d",
        "label": 2,
    },
]
PARQUET = {
    "aqua_rat": ("raw/train-00000-of-00001.parquet", AQUA),
    "qasc": ("data/train-00000-of-00001.parquet", QASC),
    "cosmos_qa-parquet": ("default/train/0000.parquet", COSMOS),
}


def fixture_tokenizer() -> bytes:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(
        [" ".join(WORDS), "Question: Answer: 1234567890 + - * / ="] * 4, trainer
    )
    return tok.to_str().encode()


TOKENIZER = fixture_tokenizer()


def make_store(tmp: Path) -> Path:
    """A store's root as far as the script reads it: its manifest, fingerprint and tokenizer."""
    st = tmp / "store"
    (st / "tokenizer").mkdir(parents=True)
    (st / "tokenizer" / "tokenizer.json").write_bytes(TOKENIZER)
    sha = hashlib.sha256(TOKENIZER).hexdigest()
    files = [{"path": "tokenizer.json", "sha256": sha}]
    (st / "manifest.json").write_text(
        json.dumps({"tokenizer": {"files": files, "merge_prefix": None}})
    )
    vocab = Tokenizer.from_str(TOKENIZER.decode()).get_vocab_size(with_added_tokens=True)
    (st / "fingerprint.json").write_text(json.dumps({"fingerprint": "ab" * 32, "vocab": vocab}))
    return st


def entry(path: str, data: bytes, lfs: bool = True) -> dict[str, Any]:
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
    return {
        "type": "file",
        "path": path,
        "size": len(data),
        "blob_id": blob,
        "lfs": {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} if lfs else None,
        "xet_hash": None,
        "security": {"safe": True, "status": "safe", "av_scan": None, "pickle_import_scan": None},
    }


def pin_files(src: Path, pin: str) -> dict[str, bytes]:
    """The files the fake Hub serves for one pin."""
    out: dict[str, bytes] = {".gitattributes": b"*.gz filter=lfs\n"}
    if pin in mix.LICENCE:
        lic = mix.LICENCE[pin]
        out["README.md"] = (f"---\nlicense: {lic}\n---\n" if lic else "---\n---\n").encode()
    if pin == "cosmos_qa":
        out["cosmos_qa.py"] = b"raise SystemExit('never run')\n"
    for name, rows in PILE.get(pin, {}).items():
        out[name] = gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode(), mtime=0)
    if pin in PARQUET:
        name, rows = PARQUET[pin]
        f = src / pin / "rows.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        Dataset.from_list(rows).to_parquet(str(f))  # datasets is declared; pyarrow is not
        out[name] = f.read_bytes()
    if pin == "aqua_rat":
        out["raw/test-00000-of-00001.parquet"] = out["raw/train-00000-of-00001.parquet"]
    return out


def make_world(tmp: Path, constants: dict[str, Any] | None = None, /, **change: Change) -> Path:
    """A fake Hub holding every pin's repository; each `change` alters one pin's entry. QASC's
    licence tag comes as a list, the form the Hub's API returns."""
    src = tmp / "hub"
    repos: dict[str, Any] = {}
    for pin, (repo, branch, _) in PINS.items():
        files = pin_files(src, pin)
        local = {}
        for name, data in files.items():
            f = src / pin / "files" / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
            local[name] = str(f)
        tree = [
            entry(n, d, lfs=not n.endswith((".md", ".py", ".gitattributes")))
            for n, d in files.items()
        ]
        lic: Any = [mix.LICENCE[pin]] if pin == "qasc" else mix.LICENCE.get(pin)
        info = {"gated": False, "private": False, "disabled": False, "license": lic}
        r = repos.setdefault(repo, {"info": {}, "tree": tree, "trees": {}, "files": {}})
        r["info"] |= {REV[pin]: info | {"sha": REV[pin]}, branch: info | {"sha": LIVE[pin]}}
        r["trees"][REV[pin]] = r["trees"][LIVE[pin]] = tree
        r["files"] |= local
        r.setdefault("pins", []).append(pin)
    for pin, fn in change.items():
        repo = repos[PINS[pin][0]]
        fn({"info": repo["info"], "tree": repo["trees"][REV[pin]], "rev": REV[pin]})
    world = tmp / "world.json"
    world.write_text(
        json.dumps(
            {
                "repos": repos,
                "log": str(tmp / "hub.log"),
                "constants": CONSTANTS | (constants or {}),
            }
        )
    )
    return world


def run(world: Path, *args: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-I", "-B", str(ENTRY), str(SCRIPT), str(world), *args]
    env = {
        k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    }
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False, env=env)


def pins(rev: dict[str, str] | None = None) -> list[str]:
    return ["--confirm-pins", *(f"{p}={r}" for p, r in sorted((rev or REV).items()))]


def downloaded(tmp: Path) -> list[str]:
    log = tmp / "hub.log"
    calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    return [c[3] for c in calls if c[0] == "download"]


def components(out: Path) -> dict[str, Path]:
    return {p.name.rsplit("-", 1)[0]: p for p in sorted(out.iterdir()) if p.name != "raw"}


def tree_of(out: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(out)): p.read_bytes()
        for p in sorted(out.rglob("*"))
        if p.is_file() and "raw" not in p.relative_to(out).parts
    }


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, str]:
    """One clean fetch and prepare, shared by the tests that only read the result."""
    tmp = tmp_path_factory.mktemp("mix")
    world, out, store = make_world(tmp), tmp / "mix", make_store(tmp)
    r = run(world, "fetch", "--out", str(out), *pins())
    assert r.returncode == 0, r.stderr
    r = run(world, "prepare", "--out", str(out), "--store", str(store), *pins())
    assert r.returncode == 0, r.stderr
    return tmp, out, store, r.stdout


def test_check_prints_every_pin_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "mix"
    r = run(make_world(tmp_path), "check", "--out", str(out))
    assert r.returncode == 0, r.stderr
    for pin in PINS:
        assert f"--confirm-pins {pin}={LIVE[pin]}" in r.stdout
    assert "project_gutenberg-dolma-0000.json.gz" in r.stdout
    assert "project_gutenberg-dolma-0001.json.gz" not in r.stdout
    assert "never fetched): ['cosmos_qa.py']" in r.stdout
    assert not out.exists()
    assert downloaded(tmp_path) == []


def test_a_clean_run_writes_four_splits_that_split_opens(
    prepared: tuple[Path, Path, Path, str],
) -> None:
    tmp, out, store, stdout = prepared
    got = components(out)
    assert sorted(got) == sorted(mix.COMPONENTS)
    vocab = json.loads((store / "fingerprint.json").read_text())["vocab"]
    for comp, d in got.items():
        split = Split(d / "train", vocab=vocab)
        m = json.loads((d / "manifest.json").read_text())
        assert split.tokens == m["totals"]["tokens"] > 0
        assert len(split.doc_start) == m["totals"]["documents"]
        assert int(split.lengths.max()) <= mix.MAX_DOC_TOKENS + 1
        assert re.search(rf"^{comp}: [0-9,]+ documents, [0-9,]+ tokens \(", stdout, re.M)
    assert "project_gutenberg-dolma-0001.json.gz" not in downloaded(tmp)
    assert "cosmos_qa.py" not in downloaded(tmp)
    assert run(make_world(tmp / "again"), "verify", "--out", str(out)).returncode == 0


def test_each_component_names_its_store_for_the_decontamination_scan(
    prepared: tuple[Path, Path, Path, str],
) -> None:
    _, out, _, _ = prepared
    for d in components(out).values():
        fp = json.loads((d / "fingerprint.json").read_text())["fingerprint"]
        assert d.name.endswith("-" + fp[:16])
        assert "fingerprint.json" in (d / "SHA256SUMS").read_text()
        split = Split(d / "train")
        empty = np.zeros(0, np.int64)
        meta = store_meta(d, split, Scan(empty, empty, empty, len(split.shards)))
        assert meta["fingerprint"] == fp
        assert meta["documents"] == len(split.doc_start)


def test_the_manifest_counts_rows_kept_and_dropped_by_licence(
    prepared: tuple[Path, Path, Path, str],
) -> None:
    _, out, _, _ = prepared
    c = components(out)
    books = json.loads((c["stories"] / "manifest.json").read_text())["sources"]["gutenberg"]
    assert (books["rows_read"], books["rows_kept"]) == (4, 2)
    assert books["drops"] == {"language": 1, "licence:unknown": 1}
    assert [f["path"] for f in books["files"]] == ["project_gutenberg-dolma-0000.json.gz"]
    assert books["revision"] == REV["gutenberg"]
    assert books["licence_tag"] is None
    text = json.loads((c["textbooks"] / "manifest.json").read_text())["sources"]
    assert text["libretexts"]["drops"] == {
        "encoding": 1,
        "licence:share-alike": 1,
        "licence:gfdl": 1,
        "licence:non-commercial": 1,
        "licence:missing": 1,
    }
    assert text["libretexts"]["rows_kept"] == 2
    assert text["pressbooks"]["drops"] == {"licence:no-derivatives": 1}
    assert text["oercommons"]["rows_kept"] == 1
    maths = json.loads((c["maths"] / "manifest.json").read_text())["sources"]
    assert maths["aqua_rat"]["drops"] == {"no_answer": 1, "empty": 1}
    assert maths["arithmetic"]["tokens"] >= CONSTANTS["ARITH_TOKENS"]
    qs = json.loads((c["questions"] / "manifest.json").read_text())["sources"]
    assert qs["cosmos_qa"]["drops"] == {"no_answer": 2}
    assert qs["qasc"]["licence_tag"] == ["cc-by-4.0"]
    assert qs["cosmos_qa"]["revision"] == REV["cosmos_qa-parquet"]
    assert qs["cosmos_qa"]["card_revision"] == REV["cosmos_qa"]
    assert qs["cosmos_qa"]["licence_tag"] == "cc-by-4.0"


def test_the_book_is_stored_without_its_header_and_footer_in_order(
    prepared: tuple[Path, Path, Path, str],
) -> None:
    _, out, store, _ = prepared
    tok = Tokenizer.from_str((store / "tokenizer" / "tokenizer.json").read_text())
    split = Split(components(out)["stories"] / "train")
    docs = [split.read(i, 10**6)[1:].tolist() for i in range(len(split.doc_start))]
    text = "".join(tok.decode(d) for d in docs)
    assert len(docs) > 2
    assert "START OF" not in text
    assert "END OF" not in text
    assert text.startswith(prose(1, 120)[:200])
    assert text.endswith("A short tale.")


def test_prepare_gives_the_same_bytes_from_the_same_inputs(
    prepared: tuple[Path, Path, Path, str],
) -> None:
    tmp, out, store, _ = prepared
    second = tmp / "second"
    shutil.copytree(out / "raw", second / "raw")
    r = run(make_world(tmp / "w2"), "prepare", "--out", str(second), "--store", str(store), *pins())
    assert r.returncode == 0, r.stderr
    assert tree_of(second) == tree_of(out)
    again = run(
        make_world(tmp / "w3"), "prepare", "--out", str(second), "--store", str(store), *pins()
    )
    assert again.returncode == 0
    assert again.stdout.count("already complete") == 4


def test_verify_catches_a_changed_byte(prepared: tuple[Path, Path, Path, str]) -> None:
    tmp, out, _, _ = prepared
    copy = tmp / "changed"
    shutil.copytree(out, copy, ignore=shutil.ignore_patterns("raw"))
    world = make_world(tmp / "w4")
    assert run(world, "verify", "--out", str(copy)).returncode == 0
    shard = components(copy)["questions"] / "train" / "000000.bin"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 1
    shard.write_bytes(bytes(data))
    r = run(world, "verify", "--out", str(copy))
    assert r.returncode == 1
    assert "000000.bin: bytes differ" in r.stderr


def test_verify_catches_a_changed_fingerprint(prepared: tuple[Path, Path, Path, str]) -> None:
    tmp, out, _, _ = prepared
    copy = tmp / "changed-fingerprint"
    shutil.copytree(out, copy, ignore=shutil.ignore_patterns("raw"))
    d = components(copy)["maths"]
    fpj = json.loads((d / "fingerprint.json").read_text())
    fpj["inputs"]["rules"]["arith_seed"] += 1
    (d / "fingerprint.json").write_text(json.dumps(fpj))
    sums = d / "SHA256SUMS"
    digest = hashlib.sha256((d / "fingerprint.json").read_bytes()).hexdigest()
    sums.write_text(
        "".join(
            f"{digest}  fingerprint.json\n" if line.endswith("  fingerprint.json") else line + "\n"
            for line in sums.read_text().splitlines()
        )
    )
    r = run(make_world(tmp / "w5"), "verify", "--out", str(copy))
    assert r.returncode == 1
    assert "fingerprint.json, manifest.json and the folder's name disagree" in r.stderr


def test_a_changed_script_rebuilds_rather_than_reuses(
    prepared: tuple[Path, Path, Path, str],
) -> None:
    tmp, out, store, _ = prepared
    root = tmp / "rebuilt"
    shutil.copytree(out, root)
    world = make_world(tmp / "w6", {"SCRIPT_SHA256": "0" * 64})
    r = run(world, "prepare", "--out", str(root), "--store", str(store), *pins())
    assert r.returncode == 0, r.stderr
    assert "already complete" not in r.stdout
    assert len(components(root)) == len(components(out))
    assert len([p for p in root.iterdir() if p.name != "raw"]) == 2 * len(mix.COMPONENTS)


def test_a_changed_raw_file_stops_prepare(tmp_path: Path) -> None:
    world, out, store = make_world(tmp_path), tmp_path / "mix", make_store(tmp_path)
    assert run(world, "fetch", "--out", str(out), *pins()).returncode == 0
    raw = out / "raw" / "mix-qasc" / REV["qasc"] / "data" / "train-00000-of-00001.parquet"
    raw.chmod(0o644)
    raw.write_bytes(raw.read_bytes() + b"\0")
    r = run(world, "prepare", "--out", str(out), "--store", str(store), *pins())
    assert r.returncode == 65
    assert "hash-mismatch" in r.stderr


def licence(tag: str | None) -> Change:
    def fn(repo: dict[str, Any]) -> None:
        for v in repo["info"].values():
            v["license"] = tag

    return fn


def gated(repo: dict[str, Any]) -> None:
    repo["info"][repo["rev"]]["gated"] = "auto"


def extra_file(repo: dict[str, Any]) -> None:
    repo["tree"].append(entry("loader.py", b"import os\n", lfs=False))


def wrong_size(repo: dict[str, Any]) -> None:
    e = next(e for e in repo["tree"] if e["path"].endswith(".parquet"))
    e["size"] += 1
    e["lfs"]["size"] += 1


def wrong_hash(repo: dict[str, Any]) -> None:
    e = next(e for e in repo["tree"] if e["path"].endswith(".parquet"))
    e["lfs"]["sha256"] = "0" * 64


@pytest.mark.parametrize(
    ("pin", "change", "code", "reason"),
    [
        ("aqua_rat", licence("mit"), 77, "licence"),
        ("libretexts", licence("cc-by-sa-4.0"), 77, "licence"),
        ("qasc", gated, 77, "gated"),
        ("qasc", extra_file, 65, "off-allowlist"),
        ("aqua_rat", wrong_size, 65, "size-mismatch"),
        ("cosmos_qa-parquet", wrong_hash, 65, "hash-mismatch"),
    ],
)
def test_fetch_refuses_what_the_rule_does_not_allow(
    tmp_path: Path, pin: str, change: Change, code: int, reason: str
) -> None:
    world = make_world(tmp_path, **{pin: change})
    r = run(world, "fetch", "--out", str(tmp_path / "mix"), *pins())
    assert r.returncode == code, r.stderr
    assert f"stopped: {reason}" in r.stderr
    if reason in ("licence", "gated", "off-allowlist"):
        assert downloaded(tmp_path) == []


def test_fetch_refuses_missing_and_unresolved_pins(tmp_path: Path) -> None:
    world, out = make_world(tmp_path), str(tmp_path / "mix")
    some = ["--confirm-pins", f"qasc={REV['qasc']}"]
    assert run(world, "fetch", "--out", out, *some).returncode == 78
    assert run(world, "fetch", "--out", out, *pins(REV | {"qasc": "f" * 40})).returncode == 78
    assert run(world, "fetch", "--out", out, *pins(REV | {"qasc": "abc"})).returncode == 78
    store = str(make_store(tmp_path))
    assert run(world, "prepare", "--out", out, "--store", store, *pins()).returncode == 73
    assert downloaded(tmp_path) == []


def test_an_accepted_licence_is_recorded(tmp_path: Path) -> None:
    world, out = make_world(tmp_path, qasc=licence("mit")), tmp_path / "mix"
    accept = ["--accept-licence", "qasc=mit"]
    assert run(world, "fetch", "--out", str(out), *pins(), *accept).returncode == 0
    rec = json.loads((out / "raw" / "mix-qasc" / REV["qasc"] / "fetch.json").read_text())
    assert (rec["licence_tag"], rec["licence_override"]) == ("mit", "mit")


def test_the_output_root_must_not_be_a_data_store_root(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    assert run(world, "check", "--out", str(ROOT / "mix-here")).returncode == 73
    store_root = tmp_path / "mf-data"
    (store_root / ("ab" * 8)).mkdir(parents=True)
    assert run(world, "check", "--out", str(store_root)).returncode == 73


@pytest.mark.parametrize(
    ("text", "cls"),
    [
        (CC_BY, "cc-by"),
        ("Creative Commons - Attribution - https://creativecommons.org/licenses/by/3.0/", "cc-by"),
        ("Public Domain", "public-domain"),
        ("CC0 - https://creativecommons.org/publicdomain/zero/1.0/", "cc0"),
        (
            "Creative Commons - Attribution ShareAlike - https://creativecommons.org/licenses/by-sa/4.0/",
            "share-alike",
        ),
        ("CC BY-NC 4.0", "non-commercial"),
        ("CC BY-ND", "no-derivatives"),
        ("GNU Free Documentation License", "gfdl"),
        ("All rights reserved", "unknown"),
        ("CC BY SA 4.0", "share-alike"),
        ("CC BY NC 4.0", "non-commercial"),
        ("CC BY NC-SA 4.0", "share-alike"),
        ("Free with attribution", "unknown"),
        ("", "missing"),
        (None, "missing"),
    ],
)
def test_a_licence_string_falls_in_one_class(text: str | None, cls: str) -> None:
    assert mix.licence_class(text) == cls


def test_the_gutenberg_header_and_footer_are_cut() -> None:
    assert mix.strip_gutenberg(BOOK).strip() == prose(1, 120)
    assert mix.strip_gutenberg("no markers here") == "no markers here"


def test_each_renderer_writes_its_exact_string() -> None:
    assert mix.render_aqua(AQUA[0]) == (
        "Question: A bag costs $2. How much do 3 bags cost?\nAnswer: 3 * 2 = 6\n#### 6",
        None,
    )
    assert mix.render_qasc(QASC[0]) == (
        "Cats sit on mats. Mats are flat.\nQuestion: What do cats sit on?\nAnswer: mats",
        None,
    )
    assert mix.render_cosmos(COSMOS[0]) == (
        "The dog ran home in the rain.\nQuestion: Why was the dog wet?\nAnswer: It was raining.",
        None,
    )
    assert mix.render_cosmos(COSMOS[1]) == (None, "no_answer")
    assert mix.render_cosmos(COSMOS[2]) == (None, "no_answer")


def aqua(rationale: str) -> dict[str, Any]:
    return AQUA[0] | {"rationale": rationale}


@pytest.mark.parametrize("last", ["The answer is E.", "ANSWER:B", "Ans. (D)", "Correct option: A"])
def test_an_option_letter_line_is_cut_from_aquas_working(last: str) -> None:
    text, why = mix.render_aqua(aqua(f"3 * 2 = 6\n{last}"))
    assert why is None
    assert text.endswith("Answer: 3 * 2 = 6\n#### 6")


def test_aqua_rows_left_naming_an_option_or_empty_are_dropped() -> None:
    assert mix.render_aqua(aqua("so option C fits\n3 * 2 = 6")) == (None, "option_letter")
    assert mix.render_aqua(aqua("Answer is B")) == (None, "empty")


class FakeTok:
    """One id per byte, every id one byte long."""

    vocab = 400

    def encode(self, texts: list[str]) -> list[Any]:
        return [np.full(len(t.encode()), 100, np.int64) for t in texts]

    def token_bytes(self) -> Any:
        return np.ones(self.vocab, np.uint16)


class Docs:
    def __init__(self) -> None:
        self.docs: list[int] = []

    def add(self, ids: Any) -> None:
        self.docs.append(len(ids))


def test_a_one_paragraph_page_is_cut_and_a_long_question_dropped() -> None:
    w = Docs()
    stats = {"libretexts": mix.new_stats(), "qasc": mix.new_stats()}
    enc = mix.Encoder(FakeTok(), w, stats)
    page, question = "a" * 2500, "q" * 2500
    enc.put("libretexts", page, mix.paragraphs(page), True)
    enc.put("qasc", question, [question], False)
    enc.flush()
    assert w.docs == [2000, 500]
    assert stats["qasc"]["documents_dropped"]["too_long"] == 1


class LossyTok(FakeTok):
    """`FakeTok`, but U+0016 encodes to nothing, as a character outside a tokenizer's alphabet does."""

    def encode(self, texts: list[str]) -> list[Any]:
        return [np.full(len(t.replace("\x16", "").encode()), 100, np.int64) for t in texts]


def test_a_text_the_tokenizer_cannot_hold_is_dropped_whole_and_counted() -> None:
    w = Docs()
    stats = {"gutenberg": mix.new_stats()}
    enc = mix.Encoder(LossyTok(), w, stats)
    clean, marked = "a" * 300 + "\n\n" + "b" * 300, "c" * 300 + "\n\n" + "d\x16" * 150
    for book in (clean, marked, clean):
        enc.put("gutenberg", book, mix.paragraphs(book), True)
    enc.flush()
    assert w.docs == [602, 602]
    s = stats["gutenberg"]
    assert (s["rows_kept"], s["drops"], s["documents"]) == (2, {"unencodable": 1}, 2)


def test_the_readers_refuse_a_field_they_do_not_know(tmp_path: Path) -> None:
    gz = tmp_path / "rows.json.gz"
    row = pile_row(1, "text", CC_BY) | {"extra": 1}
    gz.write_bytes(gzip.compress((json.dumps(row) + "\n").encode()))
    with pytest.raises(mix.Stop, match="schema"):
        list(mix.read_pile(str(gz), "rows.json.gz"))
    pq = tmp_path / "rows.parquet"
    Dataset.from_list([AQUA[0] | {"extra": "x"}]).to_parquet(str(pq))
    with pytest.raises(mix.Stop, match="schema"):
        mix.read_parquet(str(pq), "rows.parquet", "aqua")


def test_chunking_keeps_order_and_bounds() -> None:
    rng = np.random.default_rng(0)
    sizes = [*rng.integers(1, 1900, 80).tolist(), 4500, 3, 1999, 40]
    pieces = [list(range(i * 10_000, i * 10_000 + n)) for i, n in enumerate(sizes)]
    docs, dropped = mix.chunk(pieces)
    flat = [t for p in pieces for t in p]
    assert all(mix.MIN_PIECE_TOKENS <= len(d) <= mix.MAX_DOC_TOKENS for d in docs)
    assert [t for d in docs for t in d] == flat[: len(flat) - dropped]
    assert dropped < mix.MIN_PIECE_TOKENS
    assert mix.chunk([[1] * 2000, [2] * 30]) == ([[1] * 2000], 30)
    assert mix.chunk([[1] * 10]) == ([[1] * 10], 0)  # a whole short text stays
    assert mix.chunk([[1] * 10, [2] * 1995]) == ([[1] * 10 + [2] * 1990], 5)


def answer_of(q: str) -> str:
    """The answer to a generated problem, computed apart from the generator."""
    if m := re.fullmatch(r"(\d+) ÷ (\d+)", q):
        a, b = int(m[1]), int(m[2])
        return f"{a // b} r {a % b}"
    if m := re.fullmatch(r"(\d+)% \N{MULTIPLICATION SIGN} (\d+)", q):
        v = Fraction(int(m[1]) * int(m[2]), 100)
        return str(v.numerator) if v.denominator == 1 else f"{float(v):.2f}".rstrip("0")
    if m := re.fullmatch(r"(\d+)/(\d+) ([-+\N{MULTIPLICATION SIGN}]) (\d+)/(\d+)", q):
        x, y = Fraction(int(m[1]), int(m[2])), Fraction(int(m[4]), int(m[5]))
        v = {"+": x + y, "-": x - y, "\N{MULTIPLICATION SIGN}": x * y}[m[3]]
        return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    m = re.fullmatch(r"(\d+) ([-+\N{MULTIPLICATION SIGN}]) (\d+)", q)
    assert m, q
    a, b = int(m[1]), int(m[3])
    return str({"+": a + b, "-": a - b, "\N{MULTIPLICATION SIGN}": a * b}[m[2]])


def test_the_arithmetic_is_seeded_right_and_wordless() -> None:
    def first(seed: int, n: int) -> list[tuple[str, list[str], str]]:
        gen = mix.arithmetic(seed)
        return [next(gen) for _ in range(n)]

    problems = first(7, 3000)
    assert problems == first(7, 3000)
    assert problems != first(8, 3000)
    kinds = set()
    for q, lines, a in problems:
        assert a == answer_of(q), (q, a)
        assert lines[0].startswith(q + " = ")
        assert lines[0].endswith(" = " + a)
        text = mix.worked(q, lines, a)
        assert re.fullmatch(
            r"Question: [0-9 +\-\N{MULTIPLICATION SIGN}÷/%=.()r\n]+\nAnswer: [0-9 +\-\N{MULTIPLICATION SIGN}÷/%=.()r\n]+\n#### [0-9 /.r]+",
            text,
        )
        kinds.add(re.sub(r"\d+", "N", q))
    assert len(kinds) >= 6


def test_the_arithmetic_rows_read_as_the_examples() -> None:
    assert mix.addition(347, 589)[1] == [
        "589 + 347 = 589 + 300 + 40 + 7 = 889 + 40 + 7 = 929 + 7 = 936"
    ]
    assert mix.multiplication(47, 23)[1] == [
        "47 \N{MULTIPLICATION SIGN} 23 = 47 \N{MULTIPLICATION SIGN} 20 + 47 \N{MULTIPLICATION SIGN} 3 = 940 + 141 = 1081"
    ]
    assert mix.division(17, 5)[1:] == (
        ["17 ÷ 5 = 3 r 2", "5 \N{MULTIPLICATION SIGN} 3 + 2 = 17"],
        "3 r 2",
    )
    assert mix.subtraction(936, 589)[2] == "347"
    assert mix.worked("347 + 589", ["347 + 589 = 936"], "936") == (
        "Question: 347 + 589\nAnswer: 347 + 589 = 936\n#### 936"
    )
