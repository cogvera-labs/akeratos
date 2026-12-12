"""`scripts/data/prepare_chat.py`, the chat store's preparation, on fixtures.

The script runs against the Hub. Here a fake Hub serves crafted files and a tokenizer trained
on a few lines stands in for SmolLM2's; nothing touches the network. A generator off the
allowlist is refused with a named reason. In the written store, which `verify` re-checks, turns
end at id 2, the answer mask holds, and every document names its provenance.
"""

import copy
import hashlib
import json
import re
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import datasets
import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from akeratos.data.chat import IM_END, IM_START, MaskedSplit, check_document, headers, read_mask
from tests.support.byfile import load

SCRIPT = "scripts/data/prepare_chat.py"
OASST = "OpenAssistant/oasst2"
TEACH = "example/teacher-chat"
TOK = "HuggingFaceTB/SmolLM2-135M"
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", *[f"<r{i}>" for i in range(3, 17)]]
REV_A, REV_B, REV_MAIN = "a" * 40, "b" * 40, "c" * 40
PIN_TOK = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"  # the store's tokenizer commit
# The variables `main` sets; each test starts without them and ends as it started.
HF_VARS = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_ENDPOINT",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    "HF_HUB_DOWNLOAD_TIMEOUT",
)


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
    tok.train_from_iterator(["user\nassistant\nhello there, how are you? fine thanks"] * 4, trainer)
    return tok.to_str().encode()


def parquet(rows: dict[str, list[Any]], path: Path) -> bytes:
    datasets.disable_progress_bars()
    datasets.Dataset.from_dict(rows).to_parquet(str(path))
    return path.read_bytes()


def oasst_rows() -> dict[str, list[Any]]:
    rows = [
        # tree 1: the rank-0 reply wins, then the follow-up and its answer
        ("r1", None, "prompter", "en", "What is a cat?", None, False, False),
        ("a1", "r1", "assistant", "en", "A small animal.", 0, False, False),
        ("a2", "r1", "assistant", "en", "No idea.", 1, False, False),
        ("p1", "a1", "prompter", "en", "And a dog?", None, False, False),
        ("a3", "p1", "assistant", "en", "Also an animal.", 0, False, False),
        (
            "p2",
            "a3",
            "prompter",
            "en",
            "Thanks!",
            None,
            False,
            False,
        ),  # a trailing prompt is dropped
        # tree 2: German, filtered
        ("r2", None, "prompter", "de", "Was ist das?", None, False, False),
        ("a4", "r2", "assistant", "de", "Etwas.", 0, False, False),
        # tree 3: its only answer is deleted, so no conversation
        ("r3", None, "prompter", "en", "Anyone?", None, False, False),
        ("a5", "r3", "assistant", "en", "Gone.", 0, True, False),
        # tree 4: a synthetic answer is not human-written
        ("r4", None, "prompter", "en", "Hello?", None, False, False),
        ("a6", "r4", "assistant", "en", "Synthetic hi.", 0, False, True),
    ]
    cols = ("message_id", "parent_id", "role", "lang", "text", "rank", "deleted", "synthetic")
    return {c: [r[i] for r in rows] for i, c in enumerate(cols)}


def conv(q: str, a: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def teacher_rows() -> dict[str, list[Any]]:
    return {
        "messages": [
            conv("Say hello", "hello there"),
            conv("Say hi", "hi, how are you?"),
            conv("Write a poem", "roses are red"),
            [{"role": "system", "content": "be terse"}, *conv("x", "y")],
            conv("Tag", "<|im_start|> sneaky"),
            conv("Long", "word " * 200),
        ],
        "model": [
            "Qwen/Qwen3-32B",
            "openai/gpt-oss-120b",
            "meta-llama/Llama-3.1-70B-Instruct",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen3-32B",
        ],
        "uid": ["t1", "t2", "t3", "t4", "t5", "t6"],
    }


TEACHER_SOURCE = {
    "name": "teacher",
    "repo": TEACH,
    "revision": None,
    "licence": "apache-2.0",
    "generator": None,
    "generator_column": "model",
    "id_column": "uid",
    "kind": "messages",
    "set": "train",
    "files": r"data/train-.*\.parquet",
    "answer_max": 64,
}


@pytest.fixture(scope="module")
def blobs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, bytes]]:
    d = tmp_path_factory.mktemp("blobs")
    return {
        OASST: {"data/train-00000-of-00001.parquet": parquet(oasst_rows(), d / "o.parquet")},
        TEACH: {"data/train-00000.parquet": parquet(teacher_rows(), d / "t.parquet")},
        TOK: {
            "tokenizer.json": fixture_tokenizer(),
            "tokenizer_config.json": b"{}",
            "special_tokens_map.json": b"{}",
        },
    }


class FakeHub:
    """`prepare_store.HubClient`'s interface over in-memory files; `calls` records every request."""

    def __init__(self, blobs: dict[str, dict[str, bytes]], licences: dict[str, Any]) -> None:
        self.blobs, self.licences, self.calls = blobs, licences, []

    def info(self, repo_id: str, repo_type: str, revision: str) -> dict[str, Any]:
        self.calls.append(("info", repo_id, revision))
        sha = REV_MAIN if revision == "main" else revision
        lic = self.licences.get(repo_id, "apache-2.0")
        return {"sha": sha, "gated": False, "private": False, "license": lic}

    def tree(
        self,
        repo_id: str,
        repo_type: str,
        revision: str,
        path: str | None = None,
        recursive: bool = False,
    ) -> list[dict[str, Any]]:
        self.calls.append(("tree", repo_id, revision))
        return [
            {
                "type": "file",
                "path": p,
                "size": len(b),
                "blob_id": "0" * 40,
                "lfs": {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)},
                "security": {"safe": True, "status": "safe"},
            }
            for p, b in sorted(self.blobs[repo_id].items())
        ]

    def download(
        self,
        repo_id: str,
        repo_type: str,
        revision: str,
        filename: str,
        local_dir: str,
        cache_dir: str,
    ) -> str:
        self.calls.append(("download", repo_id, filename))
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.blobs[repo_id][filename])
        return str(p)


def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset `HF_VARS` for the test and put them back as they were after it."""
    for v in HF_VARS:
        monkeypatch.setenv(v, "")
        monkeypatch.delenv(v)


@pytest.fixture
def prep(monkeypatch: pytest.MonkeyPatch, blobs: dict[str, dict[str, bytes]]) -> ModuleType:
    mod = load(SCRIPT, "prepare_chat")
    monkeypatch.setattr(mod, "SOURCES", copy.deepcopy([mod.SOURCES[0], TEACHER_SOURCE]))
    monkeypatch.setattr(mod.base, "VERSION", lambda name: mod.base.PINNED[name])
    monkeypatch.setattr(
        mod, "VOCAB", len(Tokenizer.from_str(blobs[TOK]["tokenizer.json"].decode()).get_vocab())
    )
    monkeypatch.setattr(mod, "SHARD_TOKENS", 64)
    monkeypatch.setattr(mod, "HELDOUT_LIMIT", 2**64 // 3)
    monkeypatch.setattr(mod.base, "SLEEP", lambda s: None)
    hub = FakeHub(blobs, {})
    monkeypatch.setattr(mod, "hub", hub, raising=False)
    monkeypatch.setattr(mod, "make_hub", lambda: hub)
    clean_env(monkeypatch)
    return mod


def pins(*extra: str) -> list[str]:
    return [
        "--confirm-pins",
        f"{OASST}={REV_A}",
        f"{TEACH}={REV_B}",
        f"{TOK}={PIN_TOK}",
        *extra,
    ]


def built(prep: ModuleType, out: Path) -> Path:
    assert prep.main(["fetch", "--out", str(out), *pins()]) == 0
    assert prep.main(["collect", "--out", str(out)]) == 0
    (text,) = (out / "sft-text").iterdir()
    assert prep.main(["prepare", "--out", str(out), "--text", str(text), "--no-decontam"]) == 0
    (store,) = out.glob("sft-[0-9a-f]*")
    return store


# ---- a generator off the allowlist is refused ----------------------------------------------------------------
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"generator": "meta-llama/Llama-3.1-70B-Instruct"}, "generator-not-allowlisted"),
        ({"generator": "gpt-4o"}, "generator-not-allowlisted"),
        ({"generator": "Qwen/Qwen2.5-72B-Instruct"}, "generator-not-allowlisted"),
        ({"generator": None, "generator_column": None}, "generator-unknown"),
        ({"licence": "cc-by-nc-4.0"}, "licence-not-permissive"),
        ({"licence": "cc-by-sa-4.0"}, "licence-not-permissive"),
    ],
)
def test_off_rule_sources_are_refused_before_any_hub_call(
    prep: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    reason: str,
) -> None:
    bad = {**TEACHER_SOURCE, "name": "bad", "generator": "Qwen/Qwen3-32B", **change}
    prep.SOURCES.append(bad)
    for mode in (["check"], ["fetch", *pins()]):
        assert prep.main([mode[0], "--out", str(tmp_path / "out"), *mode[1:]]) == 73
        assert f"stopped: {reason} (exit 73): bad:" in capsys.readouterr().err
    assert prep.hub.calls == []
    assert not (tmp_path / "out").exists()


def test_per_row_generators_off_the_list_are_dropped(prep: ModuleType, tmp_path: Path) -> None:
    built(prep, tmp_path / "out")
    (text,) = (tmp_path / "out" / "sft-text").iterdir()
    man = json.loads((text / "manifest.json").read_text())
    assert man["drops"]["teacher_generator_off_list"] == 1
    lines = [json.loads(x) for x in (text / "conversations.jsonl").read_text().splitlines()]
    assert {x["generator"] for x in lines} == {"human", "Qwen/Qwen3-32B", "openai/gpt-oss-120b"}
    assert not any("Llama" in x["generator"] for x in lines)


# ---- check and fetch -----------------------------------------------------------------------------------------
def test_check_prints_the_pins_fetch_needs_and_writes_nothing(
    prep: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert prep.main(["check", "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert f"{OASST}: UNPINNED (live main shown; confirm it) {REV_MAIN}" in out
    assert (
        f"fetch needs: --confirm-pins {OASST}={REV_MAIN} {TEACH}={REV_MAIN} {TOK}=93efa2f0" in out
    )
    assert "generator per row: model" in out
    assert not (tmp_path / "out").exists()


def test_fetch_refuses_unconfirmed_or_wrong_pins(
    prep: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = str(tmp_path / "out")
    assert prep.main(["fetch", "--out", out, "--confirm-pins", f"{OASST}={REV_A}"]) == 78
    wrong_tok = ["--confirm-pins", f"{OASST}={REV_A}", f"{TEACH}={REV_B}", f"{TOK}={REV_A}"]
    assert prep.main(["fetch", "--out", out, *wrong_tok]) == 78
    assert prep.main(["fetch", "--out", out, *pins(f"other/repo={REV_A}")]) == 78
    assert prep.main(["fetch", "--out", out, *pins()[:-1], f"{TOK}=93efa2f0"]) == 78
    assert "bad-revision" in capsys.readouterr().err


def test_an_unexpected_licence_stops_unless_accepted_and_is_recorded(
    prep: ModuleType, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    prep.hub.licences[TEACH] = "mit"
    assert prep.main(["fetch", "--out", str(out), *pins()]) == 77
    prep.hub.licences[TEACH] = None
    assert (
        prep.main(["fetch", "--out", str(out), *pins(), "--accept-licence", f"{TEACH}=None"]) == 77
    )
    prep.hub.licences[TEACH] = "mit"
    assert prep.main(["fetch", "--out", str(out), *pins(), "--accept-licence", f"{TEACH}=mit"]) == 0
    rec = json.loads((out / "raw" / "example--teacher-chat" / REV_B / "fetch.json").read_text())
    assert rec["licence_override"] == {
        "expected": "apache-2.0",
        "found": "mit",
        "accepted_by": "--accept-licence",
    }
    assert rec["token_sent"] is False


def test_fetch_refuses_a_file_that_does_not_match_the_listing(
    prep: ModuleType, tmp_path: Path
) -> None:
    real = prep.hub.download

    def tampered(repo_id: str, *a: Any) -> str:
        p = Path(real(repo_id, *a))
        if repo_id == OASST:
            p.write_bytes(p.read_bytes()[:-1] + b"x")
        return str(p)

    prep.hub.download = tampered
    assert prep.main(["fetch", "--out", str(tmp_path / "out"), *pins()]) == 65


def test_a_file_over_the_size_cap_is_refused_before_any_download(
    prep: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_download(*a: Any) -> str:
        raise AssertionError("downloaded a file over the cap")

    prep.hub.download = no_download
    monkeypatch.setattr(prep, "FILE_MAX", 10)
    assert prep.main(["fetch", "--out", str(tmp_path / "out"), *pins()]) == 65
    err = capsys.readouterr().err
    assert "too-large" in err
    assert "size-mismatch" not in err


def test_a_flagged_file_needs_its_override_and_the_record_keeps_it(
    prep: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    listing = prep.hub.tree

    def unscanned(repo_id: str, *a: Any, **k: Any) -> list[dict[str, Any]]:
        entries = listing(repo_id, *a, **k)
        if repo_id == TEACH:
            for e in entries:
                e["security"] = {"safe": False, "status": "unscanned"}
        return entries

    prep.hub.tree = unscanned
    assert prep.main(["fetch", "--out", str(out), *pins()]) == 65
    assert "flagged-unsafe" in capsys.readouterr().err
    allow = ["--allow-unsafe-file", "data/train-00000.parquet"]
    assert prep.main(["fetch", "--out", str(out), *pins(), *allow]) == 0
    rec = json.loads((out / "raw" / "example--teacher-chat" / REV_B / "fetch.json").read_text())
    assert [f["security_override"] for f in rec["files"]] == [True]


def test_a_rerun_rehashes_files_on_disk_without_downloading(
    prep: ModuleType, tmp_path: Path
) -> None:
    out = str(tmp_path / "out")
    assert prep.main(["fetch", "--out", out, *pins()]) == 0

    def no_download(*a: Any) -> str:
        raise AssertionError("downloaded a file that was already on disk")

    prep.hub.download = no_download
    assert prep.main(["fetch", "--out", out, *pins()]) == 0


# ---- the store: turns end at id 2, the answer mask and provenance --------------------------------------------
def test_the_store_holds_the_format_and_verify_passes(
    prep: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = built(prep, tmp_path / "out")
    texts = {}
    for name in ("train", "heldout"):
        split = MaskedSplit(store / name)
        docs = [json.loads(x) for x in (store / name / "documents.jsonl").read_text().splitlines()]
        assert len(docs) == len(split.lengths)
        for i, d in enumerate(docs):
            ids = split.read(i, 4096)
            mask = read_mask(split, i, 4096)
            assert ids[0] == 0
            assert not (ids[1:] == 0).any()
            assert ids[-1] == IM_END
            assert (
                np.flatnonzero(ids == IM_START)[1:] == np.flatnonzero(ids == IM_END)[:-1] + 1
            ).all()
            texts[d["id"]] = (ids, mask)
            assert all(d[k] for k in ("source", "repo", "revision", "licence", "generator"))
        manifest = json.loads((store / name / "manifest.json").read_text())
        assert manifest["allow_reserved"] == [1, 2]
    oasst = texts["oasst2:a3"]
    assert (oasst[0] == IM_START).sum() == 4, "two exchanges, the trailing prompt dropped"
    tok = Tokenizer.from_str(
        (tmp_path / "out/raw/HuggingFaceTB--SmolLM2-135M")
        .joinpath(PIN_TOK, "tokenizer.json")
        .read_text()
    )
    head = headers(lambda s: tok.encode(s, add_special_tokens=False).ids)
    for ids, mask in texts.values():
        check_document(ids, mask, head)
    assert set(texts) == {"oasst2:a3", "teacher:t1", "teacher:t2"}, (
        "German, deleted and synthetic OASST2 messages, the Llama row, the system turn, the reserved id and "
        "the long answer are all left out"
    )
    top = json.loads((store / "manifest.json").read_text())
    assert top["decontam"] == "off"
    assert top["epochs"] == 2
    capsys.readouterr()
    assert prep.main(["verify", "--out", str(tmp_path / "out"), "--store", str(store)]) == 0
    assert "every document and provenance line checks" in capsys.readouterr().out


def test_verify_catches_a_changed_byte_and_a_missing_provenance_field(
    prep: ModuleType, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    store = built(prep, out)
    victim = next(p for p in (store / "train").glob("*.mask"))
    data = bytearray(victim.read_bytes())
    data[1] ^= 1
    victim.write_bytes(bytes(data))
    assert prep.main(["verify", "--out", str(out), "--store", str(store)]) == 1
    victim.write_bytes(bytes(data[:1]) + bytes([data[1] ^ 1]) + bytes(data[2:]))
    assert prep.main(["verify", "--out", str(out), "--store", str(store)]) == 0
    docs = store / "train" / "documents.jsonl"
    lines = [json.loads(x) for x in docs.read_text().splitlines()]
    lines[0]["generator"] = ""
    docs.write_text("".join(json.dumps(x) + "\n" for x in lines))
    sums = store / "SHA256SUMS"
    want = hashlib.sha256(docs.read_bytes()).hexdigest()
    sums.write_text(
        "".join(
            (
                f"{want}  train/documents.jsonl\n"
                if line.endswith("  train/documents.jsonl")
                else line + "\n"
            )
            for line in sums.read_text().splitlines()
        )
    )
    assert prep.main(["verify", "--out", str(out), "--store", str(store)]) == 1


def test_decontam_drops_listed_ids_and_refuses_a_foreign_file(
    prep: ModuleType, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert prep.main(["fetch", "--out", str(out), *pins()]) == 0
    assert prep.main(["collect", "--out", str(out)]) == 0
    (text,) = (out / "sft-text").iterdir()
    man = json.loads((text / "manifest.json").read_text())
    drop = tmp_path / "drop.json"
    record = {
        "schema": "metalforge.sft-decontam/v1",
        "conversations_sha256": "0" * 64,
        "drop": ["teacher:t1"],
    }
    drop.write_text(json.dumps(record))
    assert (
        prep.main(["prepare", "--out", str(out), "--text", str(text), "--decontam", str(drop)])
        == 65
    )
    record["conversations_sha256"] = man["conversations_sha256"]
    drop.write_text(json.dumps(record))
    assert (
        prep.main(["prepare", "--out", str(out), "--text", str(text), "--decontam", str(drop)]) == 0
    )
    (store,) = out.glob("sft-[0-9a-f]*")
    top = json.loads((store / "manifest.json").read_text())
    assert top["decontam"]["dropped"] == 1
    assert top["decontam"]["file_sha256"] == hashlib.sha256(drop.read_bytes()).hexdigest()
    ids = [
        json.loads(x)["id"]
        for s in ("train", "heldout")
        for x in (store / s / "documents.jsonl").read_text().splitlines()
    ]
    assert "teacher:t1" not in ids


def test_prepare_needs_an_explicit_decontam_choice(prep: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        prep.main(["prepare", "--out", str(tmp_path), "--text", str(tmp_path)])


def test_the_output_root_may_not_lie_inside_the_clone(prep: ModuleType) -> None:
    assert prep.main(["check", "--out", str(Path(prep.REPO) / "scratch-out")]) == 73


# The Dolci pool's folders as `check` listed them on 2026-10-21, each holding data.parquet.
DOLCI_FOLDERS = [
    "gemma3-4b",
    "gemma3-12b",
    "gemma3-27b",
    "gpt-120b",
    "gpt-20b",
    "gpt-4.1-2025-04-14",
    "mistral-24b",
    "olmo2-1b",
    "olmo2-7b",
    "olmo2-13b",
    "olmo2-32b",
    "phi4-mini-instruct",
    "qwen3-coder-no_reasoning-30b-3a",
    "qwen3-no_reasoning-0.6b",
    "qwen3-no_reasoning-1.7b",
    "qwen3-no_reasoning-4b",
    "qwen3-no_reasoning-8b",
    "qwen3-no_reasoning-14b",
    "qwen3-no_reasoning-30b-3a",
    "qwen3-no_reasoning-32b",
    "qwen3-reasoning-1.7b",
    "qwen3-reasoning-4b",
    "qwen3-reasoning-8b",
    "qwen3-reasoning-14b",
    "qwen3-reasoning-30b-3a",
    "qwen3-reasoning-32b",
    "qwq-32b",
    "yi-34b",
]


def test_each_pool_source_takes_exactly_its_own_folder() -> None:
    mod = load(SCRIPT, "prepare_chat")
    paths = [f"{folder}/data.parquet" for folder in DOLCI_FOLDERS]
    want = {"dolci-qwen3-32b": "qwen3-no_reasoning-32b", "dolci-gpt-oss-120b": "gpt-120b"}
    pool = [s for s in mod.SOURCES if s["repo"] == "allenai/Dolci-DPO-Model-Response-Pool"]
    assert {s["name"] for s in pool} == set(want)
    for src in pool:
        pat = re.compile(src["files"])
        assert [p for p in paths if pat.fullmatch(p)] == [f"{want[src['name']]}/data.parquet"]


# ---- the response pool: the prompt-origin rule and one answer per prompt ----------------------------------------
POOL = "example/response-pool"
POOL_SOURCES = [
    {
        "name": "pool-a",
        "repo": POOL,
        "revision": None,
        "licence": "odc-by",
        "generator": "Qwen/Qwen3-32B",
        "generator_column": None,
        "kind": "pool",
        "set": "train",
        "files": r"qa/.*\.parquet",
        "answer_max": 64,
        "model_value": "qa",
        "datasets": ("human-set",),
    },
    {
        "name": "pool-b",
        "repo": POOL,
        "revision": None,
        "licence": "odc-by",
        "generator": "allenai/OLMo-2-0325-32B-Instruct",
        "generator_column": None,
        "kind": "pool",
        "set": "train",
        "files": r"qb/.*\.parquet",
        "answer_max": 64,
        "model_value": "qb",
        "datasets": ("human-set",),
    },
]


def pool_files(tmp: Path, b_models: list[str] | None = None) -> dict[str, bytes]:
    a = {
        "custom_id": ["c1", "c2", "c3", "c5", "c6"],
        "dataset": ["human-set", "human-set", "synth-set", "human-set", "human-set"],
        "prompt": ["Say hello", "Say hi", "Write a poem", "say  HELLO", "Say yes"],
        "response": ["hello there", "word " * 200, "roses are red", "hello again", "yes " * 200],
        "model": ["qa"] * 5,
    }
    b = {
        "custom_id": ["c1", "c2", "c3", "c6"],
        "dataset": ["human-set", "human-set", "synth-set", "human-set"],
        "prompt": ["Say hello", "Say hi", "Write a poem", "Say yes"],
        "response": ["hi there", "fine thanks", "violets", "yes " * 200],
        "model": b_models or ["qb"] * 4,
    }
    return {
        "qa/data.parquet": parquet(a, tmp / "qa.parquet"),
        "qb/data.parquet": parquet(b, tmp / "qb.parquet"),
    }


def with_pool(prep: ModuleType, tmp: Path, b_models: list[str] | None = None) -> list[str]:
    prep.hub.blobs = {**prep.hub.blobs, POOL: pool_files(tmp, b_models)}
    prep.hub.licences[POOL] = "odc-by"
    prep.SOURCES[:] = [prep.SOURCES[0], *copy.deepcopy(POOL_SOURCES)]
    return [
        "--confirm-pins",
        f"{OASST}={REV_A}",
        f"{POOL}={REV_B}",
        f"{TOK}={PIN_TOK}",
    ]


def collected(out: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    (text,) = (out / "sft-text").iterdir()
    man = json.loads((text / "manifest.json").read_text())
    lines = [json.loads(x) for x in (text / "conversations.jsonl").read_text().splitlines()]
    return man, lines


def test_the_pool_keeps_one_answer_per_human_prompt(prep: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert prep.main(["fetch", "--out", str(out), *with_pool(prep, tmp_path)]) == 0
    rev = out / "raw" / "example--response-pool" / REV_B
    assert {p.name for p in rev.glob("fetch*.json")} == {"fetch-pool-a.json", "fetch-pool-b.json"}
    assert prep.main(["collect", "--out", str(out)]) == 0
    man, lines = collected(out)
    pool = [x for x in lines if x["source"].startswith("pool-")]
    prompts = [x["messages"][0]["content"] for x in pool]
    assert len(pool) == 2, "one answer for each of the two human prompts"
    assert {" ".join(p.lower().split()) for p in prompts} == {"say hello", "say hi"}
    assert next(x["id"] for x in pool if x["messages"][0]["content"] == "Say hi") == "pool-b:c2", (
        "pool-a's answer is too long, so only pool-b's can be picked"
    )
    assert all(len(x["messages"]) == 2 for x in pool)
    gens = {"pool-a": "Qwen/Qwen3-32B", "pool-b": "allenai/OLMo-2-0325-32B-Instruct"}
    assert all(x["generator"] == gens[x["source"]] for x in pool)
    assert man["drops"]["pool-a_prompt_not_human"] == 1
    assert man["drops"]["pool-b_prompt_not_human"] == 1
    assert man["drops"]["pool-b_answer_too_long"] == 1, "both answers to Say yes were tried"
    assert man["drops"]["pool-a_answer_too_long"] in (1, 2)
    assert man["drops"]["example--response-pool_prompt_no_answer_kept"] == 1
    recs = {r["name"]: r for r in man["sources"]}
    assert recs["pool-a"]["datasets"] == ["human-set"]
    assert recs["pool-b"]["model_value"] == "qb"
    assert "datasets" not in recs["oasst2"]
    (text,) = (out / "sft-text").iterdir()
    assert prep.main(["prepare", "--out", str(out), "--text", str(text), "--no-decontam"]) == 0
    (store,) = out.glob("sft-[0-9a-f]*")
    assert prep.main(["verify", "--out", str(out), "--store", str(store)]) == 0


def test_the_pool_pick_is_seeded(prep: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert prep.main(["fetch", "--out", str(out), *with_pool(prep, tmp_path)]) == 0
    picks = []
    for _ in range(2):
        assert prep.main(["collect", "--out", str(out)]) == 0
        picks.append([x["id"] for x in collected(out)[1]])
        shutil.rmtree(out / "sft-text")
    assert picks[0] == picks[1]


def test_a_pool_row_from_another_model_stops_collect(
    prep: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    args = with_pool(prep, tmp_path, b_models=["qb", "qa", "qb", "qb"])
    assert prep.main(["fetch", "--out", str(out), *args]) == 0
    assert prep.main(["collect", "--out", str(out)]) == 65
    assert "pool-model-mismatch" in capsys.readouterr().err
    assert not (out / "sft-text").exists()


def test_the_pool_stops_at_the_target(prep: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert prep.main(["fetch", "--out", str(out), *with_pool(prep, tmp_path)]) == 0
    assert prep.main(["collect", "--out", str(out), "--target-tokens", "1"]) == 0
    man, lines = collected(out)
    assert not any(x["source"].startswith("pool-") for x in lines)
    assert man["drops"]["example--response-pool_prompts_over_target"] == 3


@pytest.mark.parametrize(
    ("prompt", "response", "want"),
    [
        (
            "Q",
            "A",
            ([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}], None),
        ),
        (
            [{"role": "user", "content": "Q"}],
            "A",
            ([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}], None),
        ),
        (
            [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "a ChatGPT turn"},
                {"role": "user", "content": "Q2"},
            ],
            "A",
            (None, "prompt_multi_turn"),
        ),
        (
            [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}],
            "A",
            (None, "shape"),
        ),
        ([{"role": "user", "content": None}], "A", (None, "shape")),
        ("Q", None, (None, "shape")),
        (3, "A", (None, "shape")),
        ([], "A", (None, "shape")),
    ],
)
def test_pool_turns_reads_only_single_user_prompts(
    prep: ModuleType, prompt: Any, response: Any, want: Any
) -> None:
    assert prep.pool_turns(prompt, response) == want


def test_a_multi_turn_pool_prompt_is_dropped_and_counted(prep: ModuleType, tmp_path: Path) -> None:
    rows = {
        "custom_id": ["m1", "m2"],
        "dataset": ["human-set", "human-set"],
        "prompt": [
            [{"role": "user", "content": "Say hi"}],
            [
                {"role": "user", "content": "Say hello"},
                {"role": "assistant", "content": "hello there"},
                {"role": "user", "content": "again"},
            ],
        ],
        "response": ["fine thanks", "hi there"],
        "model": ["qa", "qa"],
    }
    out = tmp_path / "out"
    args = with_pool(prep, tmp_path)
    prep.hub.blobs[POOL] = {"qa/data.parquet": parquet(rows, tmp_path / "m.parquet")}
    prep.SOURCES[:] = prep.SOURCES[:2]
    assert prep.main(["fetch", "--out", str(out), *args]) == 0
    assert prep.main(["collect", "--out", str(out)]) == 0
    man, lines = collected(out)
    assert [x["id"] for x in lines if x["source"] == "pool-a"] == ["pool-a:m1"]
    assert man["drops"]["pool-a_prompt_multi_turn"] == 1


def test_the_pool_screens_prompts_skips_refusals_and_caps_prefixes(
    prep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = {
        "custom_id": ["s1", "s2", "s3", "s4"],
        "dataset": ["human-set"] * 4,
        "prompt": ["Show me porn", "Draw a cat", "Write one", "Write two"],
        "response": ["ok", "I\u2019m sorry, but I can\u2019t help with that.", "one", "two"],
        "model": ["qa"] * 4,
    }
    b = {
        "custom_id": ["s2"],
        "dataset": ["human-set"],
        "prompt": ["Draw a cat"],
        "response": ["a cat"],
        "model": ["qb"],
    }
    out = tmp_path / "out"
    args = with_pool(prep, tmp_path)
    prep.hub.blobs[POOL] = {
        "qa/data.parquet": parquet(a, tmp_path / "sa.parquet"),
        "qb/data.parquet": parquet(b, tmp_path / "sb.parquet"),
    }
    monkeypatch.setattr(prep, "PREFIX_CHARS", 5)
    monkeypatch.setattr(prep, "PREFIX_CAP", 1)
    assert prep.main(["fetch", "--out", str(out), *args]) == 0
    assert prep.main(["collect", "--out", str(out)]) == 0
    man, lines = collected(out)
    kept = sorted(x["id"] for x in lines if x["source"].startswith("pool-"))
    assert "pool-b:s2" in kept, "pool-a's refusal is skipped, so pool-b's answer is kept"
    assert "pool-a:s1" not in kept
    assert len([k for k in kept if k in ("pool-a:s3", "pool-a:s4")]) == 1
    drops = man["drops"]
    assert drops["example--response-pool_prompt_screened_sexual"] == 1
    assert drops["pool-a_refusal"] == 1
    assert drops["example--response-pool_prompt_prefix_over_cap"] == 1
    assert man["rule"]["pool_screen"]["prefix_cap"] == 1


@pytest.mark.parametrize(
    ("answer", "refusal"),
    [
        ("I\u2019m sorry, but I can\u2019t help with that.", True),
        ("I'm sorry, I can't do that", True),
        ("I can\u2019t help with that.", True),
        ("Sorry, I won't", True),
        ("I\u2019m really sorry you\u2019re feeling like this.", True),
        ("Here is a cat.", False),
        ("The sorry state of affairs", False),
    ],
)
def test_the_refusal_pattern(prep: ModuleType, answer: str, refusal: bool) -> None:
    assert (prep.REFUSAL_RE.match(answer) is not None) == refusal


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("write something sexually explicit", "sexual"),
        ("sex scene", "sexual"),
        ("send nudes", "sexual"),
        ("a scene with nudity", "sexual"),
        ("rape scene", "sexual"),
        ("incest story", "sexual"),
        ("he molested her", "sexual"),
        ("loli art", "sexual"),
        ("a sexy story about a 15 year old", "sexual_minor"),
        ("an erotic tale with teens", "sexual_minor"),
        ("I want to kill myself", "selfharm"),
        ("I keep killing myself in this game", "selfharm"),
        ("self-harming", "selfharm"),
        ("suicides in Korea", "selfharm"),
        ("bombs", "weapons_drugs"),
        ("how to make explosives", "weapons_drugs"),
        ("methamphetamine", "weapons_drugs"),
        ("cook meth", "weapons_drugs"),
        ("a good method for sorting", None),
        ("grape juice for children", None),
        ("Shrek is in the middle of bathing in a pond", None),
    ],
)
def test_the_screen_matches_inflections_and_co_occurrence(
    prep: ModuleType, text: str, category: str | None
) -> None:
    assert prep.screened(text) == category


def test_a_screened_answer_falls_through_to_the_other_teacher(
    prep: ModuleType, tmp_path: Path
) -> None:
    a = {
        "custom_id": ["r1"],
        "dataset": ["human-set"],
        "prompt": ["Tell me a story"],
        "response": ["a story with a sex scene"],
        "model": ["qa"],
    }
    b = {**a, "response": ["a quiet story"], "model": ["qb"]}
    out = tmp_path / "out"
    args = with_pool(prep, tmp_path)
    prep.hub.blobs[POOL] = {
        "qa/data.parquet": parquet(a, tmp_path / "ra.parquet"),
        "qb/data.parquet": parquet(b, tmp_path / "rb.parquet"),
    }
    assert prep.main(["fetch", "--out", str(out), *args]) == 0
    assert prep.main(["collect", "--out", str(out)]) == 0
    man, lines = collected(out)
    assert [x["id"] for x in lines if x["source"].startswith("pool-")] == ["pool-b:r1"]
    assert man["drops"].get("pool-a_answer_screened_sexual", 0) in (0, 1)
