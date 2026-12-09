"""The harness's fetch script (`scripts/data/prepare_harness.py`) against a fake Hub.

The script runs in a fresh `python -I -B` process through `prep_harness_entry.py`, as it runs on
the Mac. The served files are plain bytes under the Hub's names: fetch and verify only hash them.
The `make` mode needs `datasets` and is proved by `tests/hardware/harness_data.py`. Nothing here
reaches the network.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "data" / "prepare_harness.py"
ENTRY = Path(__file__).with_name("prep_harness_entry.py")
URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/"
    "4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip"
)
SPLITS3 = ("train", "validation", "test")
# Each set's repository, licence tag and files, as research/harness-fetch.md lists them.
REPOS: dict[str, tuple[str, str | None, list[str]]] = {
    "piqa": ("baber/piqa", None, [f"piqa_{s}.parquet" for s in SPLITS3]),
    "ai2_arc": (
        "allenai/ai2_arc",
        "cc-by-sa-4.0",
        [f"{c}/{s}-00000-of-00001.parquet" for c in ("ARC-Easy", "ARC-Challenge") for s in SPLITS3],
    ),
    "winogrande": (
        "allenai/winogrande",
        None,
        [f"winogrande_xl/{s}-00000-of-00001.parquet" for s in SPLITS3],
    ),
    "lambada_openai": ("EleutherAI/lambada_openai", "mit", ["default/test/default.parquet"]),
    "instruction_following_eval": (
        "wis-k/instruction-following-eval",
        "apache-2.0",
        ["input_data.jsonl"],
    ),
    "ifeval": ("google/IFEval", "apache-2.0", ["ifeval_input_data.jsonl"]),
    "gsm8k": (
        "openai/gsm8k",
        "mit",
        [f"main/{s}-00000-of-00001.parquet" for s in ("train", "test")],
    ),
}
REV = {n: hashlib.sha256(n.encode()).hexdigest()[:40] for n in REPOS}
MAIN = {n: hashlib.sha256((n + "main").encode()).hexdigest()[:40] for n in REPOS}
ACCEPT = ["--accept-licence", "piqa=none", "--accept-licence", "winogrande=none"]
ACCEPT += ["--accept-licence", "punkt_tab=none", "--allow-unsafe-file", "piqa_train.parquet"]
PUNKT_FILES = {
    "punkt_tab/README": b"Punkt tables\n",
    "punkt_tab/english/collocations.tab": b"a\tb\n",
}
Change = Callable[[dict[str, Any]], None]


def git_blob(data: bytes) -> str:
    """git's blob id, which the Hub lists for a file outside LFS (not a security hash)."""
    head = b"blob " + str(len(data)).encode() + b"\0"
    return hashlib.sha1(head + data, usedforsecurity=False).hexdigest()


def entry(path: str, data: bytes) -> dict[str, Any]:
    lfs = path.endswith(".parquet")
    return {
        "type": "file",
        "path": path,
        "size": len(data),
        "blob_id": git_blob(data),
        "lfs": {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} if lfs else None,
        "xet_hash": None,
        "security": {"safe": not path.endswith("_train.parquet"), "status": "queued"},
    }


def zip_bytes(files: dict[str, bytes], link: str | None = None, twice: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns on the duplicate name `twice` asks for
        for name, body in files.items():
            z.writestr(name, body)
        if twice is not None:
            z.writestr(twice, b"again")
        if link is not None:
            info = zipfile.ZipInfo(link)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, "../../outside")
    return buf.getvalue()


def make_world(
    tmp: Path, zipped: bytes | None = None, change: dict[str, Change] | None = None
) -> Path:
    """A fake Hub with every set's files, and the punkt_tab zip at its URL."""
    src = tmp / "hub"
    repos: dict[str, Any] = {}
    for n, (repo, licence, files) in REPOS.items():
        tree, served = [], {}
        names = files if n == "piqa" else [*files, "README.md"]  # baber/piqa has no card
        for path in names:
            f = src / n / path
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(f"{repo}:{path}\n".encode())
            tree.append(entry(path, f.read_bytes()))
            served[path] = str(f)
        info = {"gated": False, "private": False, "disabled": False, "license": licence}
        repos[repo] = {
            "info": {REV[n]: info | {"sha": REV[n]}, "main": info | {"sha": MAIN[n]}},
            "tree": tree,
            "files": served,
        }
        if change and n in change:
            change[n](repos[repo])
    data = zip_bytes(PUNKT_FILES) if zipped is None else zipped
    (tmp / "punkt_tab.zip").write_bytes(data)
    total = sum(len(b) for b in PUNKT_FILES.values())
    constants = {
        "PUNKT_SIZE": len(data),
        "PUNKT_SHA256": hashlib.sha256(data).hexdigest(),
        "PUNKT_UNZIPPED": total,
    }
    world = tmp / "world.json"
    doc = {"repos": repos, "log": str(tmp / "hub.log"), "urls": {URL: str(tmp / "punkt_tab.zip")}}
    world.write_text(json.dumps(doc | {"constants": constants}))
    return world


def run(world: Path, *args: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-I", "-B", str(ENTRY), str(SCRIPT), str(world), *args]
    # check and fetch refuse a set HF_HUB_OFFLINE; the fakes never open a socket
    env = {
        k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    }
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False, env=env)


def pins(world: Path, **change: str) -> list[str]:
    sha = json.loads(world.read_text())["constants"]["PUNKT_SHA256"]
    values = REV | {"punkt_tab": sha} | change
    return ["--confirm-pins", *(f"{n}={v}" for n, v in values.items())]


def downloads(tmp: Path) -> int:
    log = tmp / "hub.log"
    return log.read_text().count('"download"') if log.exists() else 0


def test_check_prints_each_live_main_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "harness"
    r = run(make_world(tmp_path), "check", "--out", str(out))
    assert r.returncode == 77, r.stderr  # three sets have no tag until accepted
    for n, (_, _, files) in REPOS.items():
        assert f"--confirm-pins {n}={MAIN[n]}" in r.stdout
        assert all(f in r.stdout for f in files)
    assert r.stdout.count("LICENCE MISMATCH") == 2
    assert "FLAGGED 'queued'" in r.stdout
    assert run(make_world(tmp_path), "check", "--out", str(out), *ACCEPT[:6]).returncode == 0
    assert not out.exists()
    assert downloads(tmp_path) == 0


def test_fetch_writes_every_file_and_its_record(tmp_path: Path) -> None:
    world, out = make_world(tmp_path), tmp_path / "harness"
    r = run(world, "fetch", "--out", str(out), *pins(world), *ACCEPT)
    assert r.returncode == 0, r.stderr
    for n, (repo, _, files) in REPOS.items():
        rec = json.loads((out / "raw" / n / REV[n] / "fetch.json").read_text())
        assert (rec["repo_id"], rec["revision"], rec["token_sent"]) == (repo, REV[n], False)
        got = sorted(f["path"] for f in rec["files"])
        assert got == sorted(files if n == "piqa" else [*files, "README.md"])
        for f in rec["files"]:
            body = (out / "raw" / n / REV[n] / f["path"]).read_bytes()
            assert hashlib.sha256(body).hexdigest() == f["sha256"]
    rec = json.loads((out / "raw" / "ai2_arc" / REV["ai2_arc"] / "fetch.json").read_text())
    assert rec["configs"]["ARC-Easy"]["test"] == ["ARC-Easy/test-00000-of-00001.parquet"]
    piqa = json.loads((out / "raw" / "piqa" / REV["piqa"] / "fetch.json").read_text())
    assert piqa["licence_override"] == "none"
    assert piqa["configs"]["None"]["validation"] == ["piqa_validation.parquet"]
    assert [f["security_override"] for f in piqa["files"]] == [True, False, False]
    for name, body in PUNKT_FILES.items():
        assert (out / "nltk_data" / "tokenizers" / name).read_bytes() == body
    read = [json.loads(x) for x in (tmp_path / "hub.log").read_text().splitlines()]
    assert [c[2] for c in read if c[0] == "url"] == [str(out / "raw" / ".xet-cache")]
    r = run(world, "verify", "--out", str(out))
    assert r.returncode == 0, r.stdout
    assert "piqa: not made" in r.stdout
    assert run(world, "fetch", "--out", str(out), "--sets", "gsm8k", *pins(world)).returncode == 78
    only = ["--sets", "gsm8k", "--confirm-pins", f"gsm8k={REV['gsm8k']}"]
    assert run(world, "fetch", "--out", str(out), *only).returncode == 0


def first_file(field: str, value: Any) -> Change:
    def change(repo: dict[str, Any]) -> None:
        if field == "lfs":
            repo["tree"][0]["lfs"]["sha256"] = value
        else:
            repo["tree"][0][field] = value

    return change


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("gsm8k", first_file("size", 5)),
        ("gsm8k", first_file("lfs", "0" * 64)),
        ("ifeval", first_file("blob_id", "0" * 40)),
    ],
    ids=["size", "sha256", "blob-sha1"],
)
def test_a_wrong_size_or_hash_stops_the_fetch(tmp_path: Path, name: str, change: Change) -> None:
    world = make_world(tmp_path, change={name: change})
    r = run(world, "fetch", "--out", str(tmp_path / "harness"), *pins(world), *ACCEPT)
    assert r.returncode == 65, r.stderr
    assert "mismatch" in r.stderr
    assert not (tmp_path / "harness" / "raw" / name / REV[name] / "fetch.json").exists()


def test_a_pin_must_be_confirmed_and_known_to_the_hub(tmp_path: Path) -> None:
    world, out = make_world(tmp_path), str(tmp_path / "harness")
    some = ["--confirm-pins", f"piqa={REV['piqa']}"]
    assert run(world, "fetch", "--out", out, *some, *ACCEPT).returncode == 78
    r = run(world, "fetch", "--out", out, *pins(world, piqa=MAIN["piqa"]), *ACCEPT)
    assert r.returncode == 78
    assert "missing" in r.stderr  # the Hub does not know that commit
    assert run(world, "fetch", "--out", out, *pins(world, piqa="abc"), *ACCEPT).returncode == 78
    assert (
        run(world, "fetch", "--out", out, *pins(world, punkt_tab="0" * 64), *ACCEPT).returncode
        == 78
    )
    assert downloads(tmp_path) == 0


def test_a_licence_is_refused_until_accepted(tmp_path: Path) -> None:
    world, out = make_world(tmp_path), str(tmp_path / "harness")
    no_piqa = ACCEPT[2:]
    assert run(world, "fetch", "--out", out, *pins(world), *no_piqa).returncode == 77
    no_punkt = ACCEPT[:4] + ACCEPT[6:]
    assert run(world, "fetch", "--out", out, *pins(world), *no_punkt).returncode == 77
    assert downloads(tmp_path) == 0

    def nc(repo: dict[str, Any]) -> None:
        for v in repo["info"].values():
            v["license"] = "cc-by-nc-4.0"

    world = make_world(tmp_path / "nc", change={"gsm8k": nc})
    accept = [*ACCEPT, "--accept-licence", "gsm8k=cc-by-nc-4.0"]
    assert run(world, "fetch", "--out", out, *pins(world), *accept).returncode == 77
    world = make_world(tmp_path / "ok")
    assert run(world, "fetch", "--out", out, *pins(world), *ACCEPT).returncode == 0


def test_a_flagged_file_needs_its_override(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    r = run(world, "fetch", "--out", str(tmp_path / "harness"), *pins(world), *ACCEPT[:6])
    assert r.returncode == 65
    assert "piqa_train.parquet" in r.stderr
    assert downloads(tmp_path) == 0


BAD_ZIPS = {
    "absolute": zip_bytes(PUNKT_FILES | {"/punkt_tab/x": b"x"}),
    "dot-dot": zip_bytes(PUNKT_FILES | {"punkt_tab/../x": b"x"}),
    "outside": zip_bytes(PUNKT_FILES | {"other/x": b"x"}),
    "link": zip_bytes(PUNKT_FILES, link="punkt_tab/link"),
    "too-big": zip_bytes(PUNKT_FILES | {"punkt_tab/extra": b"x" * 64}),
    "twice": zip_bytes({"punkt_tab/README": b"a"}, twice="punkt_tab/README"),
    "case-twin": zip_bytes({"punkt_tab/README": b"a", "punkt_tab/readme": b"b"}),
}


@pytest.mark.parametrize("kind", sorted(BAD_ZIPS))
def test_a_bad_zip_entry_is_refused(tmp_path: Path, kind: str) -> None:
    world, out = make_world(tmp_path, zipped=BAD_ZIPS[kind]), tmp_path / "harness"
    only = ["--sets", "punkt_tab", "--accept-licence", "punkt_tab=none"]
    sha = json.loads(world.read_text())["constants"]["PUNKT_SHA256"]
    r = run(world, "fetch", "--out", str(out), *only, "--confirm-pins", f"punkt_tab={sha}")
    assert r.returncode == 65, r.stderr
    assert "punkt_tab.zip" in r.stderr
    assert not (out / "nltk_data" / "tokenizers" / "punkt_tab").exists()
    assert not (tmp_path / "outside").exists()


def fake_made(out: Path) -> Path:
    """A made.json and prepared folder as `make` writes them, without `datasets`."""
    cache = out / "hf" / "datasets"
    d = Path("openai___gsm8k", "main", "0.0.0", REV["gsm8k"])
    (cache / d).mkdir(parents=True)
    files = []
    for name, body in (("gsm8k-test.arrow", b"arrow"), ("dataset_info.json", b"{}")):
        (cache / d / name).write_bytes(body)
        files.append(
            {"path": str(d / name), "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        )
    made = {
        "set": "gsm8k",
        "repo_id": "openai/gsm8k",
        "revision": REV["gsm8k"],
        "config": "main",
        "dir": str(d),
        "files": files,
        "splits": {"test": ["main/test-00000-of-00001.parquet"]},
    }
    doc = {"made": {"gsm8k/main": made}}
    (out / "hf" / "made.json").write_text(json.dumps(doc))
    return cache / d


def test_verify_catches_a_changed_byte_a_missing_file_and_a_second_commit(tmp_path: Path) -> None:
    world, out = make_world(tmp_path), tmp_path / "harness"
    assert run(world, "fetch", "--out", str(out), *pins(world), *ACCEPT).returncode == 0
    prepared = fake_made(out)
    r = run(world, "verify", "--out", str(out))
    assert r.returncode == 0, r.stdout
    assert f"gsm8k: openai/gsm8k @ {REV['gsm8k']} (main)" in r.stdout
    assert f"reads {out}/hf/datasets/{prepared.relative_to(out / 'hf' / 'datasets')}" in r.stdout
    raw = out / "raw" / "ifeval" / REV["ifeval"] / "ifeval_input_data.jsonl"
    raw.chmod(0o644)
    raw.write_bytes(b"X" + raw.read_bytes()[1:])
    r = run(world, "verify", "--out", str(out))
    assert r.returncode == 1
    assert "ifeval_input_data.jsonl: differs" in r.stdout
    raw.unlink()
    assert "ifeval_input_data.jsonl: missing" in run(world, "verify", "--out", str(out)).stdout
    world = make_world(tmp_path / "again")
    assert run(world, "fetch", "--out", str(out), *pins(world), *ACCEPT).returncode == 0
    assert run(world, "verify", "--out", str(out)).returncode == 0
    (prepared / "dataset_info.json").unlink()
    assert "dataset_info.json: missing" in run(world, "verify", "--out", str(out)).stdout
    (prepared / "dataset_info.json").write_bytes(b"{}")
    (prepared.parent / ("f" * 40)).mkdir()
    r = run(world, "verify", "--out", str(out))
    assert r.returncode == 1
    assert "a prepared folder no record names" in r.stdout
    (prepared.parent / ("f" * 40)).rmdir()
    (out / "nltk_data" / "tokenizers" / "punkt_tab" / "extra").write_bytes(b"x")
    assert "not in the record" in run(world, "verify", "--out", str(out)).stdout


def test_make_refuses_another_datasets_and_the_root_is_its_own(tmp_path: Path) -> None:
    world = make_world(tmp_path)
    doc = json.loads(world.read_text())
    doc["constants"]["DATASETS"] = "0.0.1"
    world.write_text(json.dumps(doc))
    r = run(world, "make", "--out", str(tmp_path / "harness"))
    assert r.returncode == 78
    assert "datasets" in r.stderr
    assert run(world, "check", "--out", str(ROOT / "harness-here")).returncode == 73
    evals = tmp_path / "mf-evals"
    (evals / "0123456789abcdef").mkdir(parents=True)
    assert run(world, "check", "--out", str(evals)).returncode == 73


def test_a_commit_the_hub_resolves_elsewhere_is_refused(tmp_path: Path) -> None:
    def moved(repo: dict[str, Any]) -> None:
        repo["info"][REV["gsm8k"]]["sha"] = MAIN["gsm8k"]  # asked for one commit, answered another

    world = make_world(tmp_path, change={"gsm8k": moved})
    r = run(world, "fetch", "--out", str(tmp_path / "harness"), *pins(world), *ACCEPT)
    assert r.returncode == 78
    assert f"pin-mismatch (exit 78): openai/gsm8k: the Hub resolves {REV['gsm8k']}" in r.stderr
    assert downloads(tmp_path) == 0


def test_verify_refuses_what_a_stopped_make_leaves(tmp_path: Path) -> None:
    world, out = make_world(tmp_path), tmp_path / "harness"
    assert run(world, "fetch", "--out", str(out), *pins(world), *ACCEPT).returncode == 0
    built = out / "hf" / "datasets" / "baber___piqa" / "default" / "0.0.0" / REV["piqa"]
    built.mkdir(parents=True)
    (built / "piqa-test.arrow").write_bytes(b"arrow")
    r = run(world, "verify", "--out", str(out))
    assert r.returncode == 1  # no made.json, and a prepared folder
    assert f"{built}: a prepared folder no record names" in r.stdout
    (out / "hf" / ".making").write_text("now")
    (out / "hf" / "datasets.old").mkdir()
    r = run(world, "verify", "--out", str(out))
    assert "hf/.making: a make started and did not finish" in r.stdout
    assert "datasets.old: left by a make that stopped" in r.stdout
    r = run(world, "make", "--out", str(out))
    assert r.returncode == 73
    assert "old-cache" in r.stderr
