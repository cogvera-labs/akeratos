"""The answer-loss reader: the fine-tune's own number, its halves, its refusals and its record."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from akeratos import export
from akeratos.errors import DataMismatchError
from akeratos.post import answers
from akeratos.post.data import Doc, documents
from tests.unit.test_post_sft import (  # the fine-tune's fixtures: a tiny base, a store
    STEP_TOKENS,
    B,
    S,
    V,
    base,
    base_run,
    run_sft,
    sft_args,
    store,
    tf32_set,
)

__all__ = ["base", "tf32_set"]  # fixtures, used by name


def finetuned(base: Path, tmp_path: Path, n: int = 8) -> tuple[Path, Path]:
    data, held = store(tmp_path / "train"), store(tmp_path / "heldout", n=n, seed=1)
    argv = sft_args(base, data, tmp_path / "sft", 2 * STEP_TOKENS, "--rate", "0.1")
    assert run_sft([*argv, "--heldout", str(held), "--compute-dtype", "float32"]) == 0
    return tmp_path / "sft", held


def read(ckpt: Path, held: Path, half: str, out: Path) -> dict:
    argv = ["--ckpt", str(ckpt), "--heldout", str(held), "--half", half, "--out", str(out)]
    assert answers.main([*argv, "--rows", str(B), "--seq-len", str(S)]) == 0
    return json.loads(out.read_text())


def test_the_reader_gives_the_fine_tunes_number_and_the_halves_combine(
    base: Path, tmp_path: Path
) -> None:
    """Both sides are float32: the fine-tune ran at float32, and so does the reader."""
    run, held = finetuned(base, tmp_path)
    want = json.loads((run / "assistant_loss.json").read_text())
    c = export.checkpoint(run)
    whole = answers.score(c, "raw", documents(held, V), S, B, "float32")
    assert whole["assistant_loss"] == pytest.approx(want["assistant_loss"], rel=1e-6)
    even = read(run, held, "even", tmp_path / "even.json")
    odd = read(run, held, "odd", tmp_path / "odd.json")
    # Each half's mean weighted by its scored-token count is the whole split's mean.
    assert even["tokens"] + odd["tokens"] == whole["tokens"]
    mixed = even["assistant_loss"] * even["tokens"] + odd["assistant_loss"] * odd["tokens"]
    assert mixed / whole["tokens"] == pytest.approx(whole["assistant_loss"], rel=1e-5)
    assert even["assistant_loss"] != odd["assistant_loss"]


def test_the_record_is_what_the_analysis_reads(base: Path, tmp_path: Path) -> None:
    run, held = finetuned(base, tmp_path)
    rec = read(run, held, "odd", tmp_path / "odd.json")
    want = json.loads((run / "assistant_loss.json").read_text())
    assert set(want) <= set(rec)  # the fine-tune's form, and more
    assert rec["rate_factor"] == want["rate_factor"] == 0.1
    assert rec["step"] == want["step"] == export.checkpoint(run).step
    assert (rec["half"], rec["conversations"]) == ("odd", 4)
    assert rec["ckpt"] == str(export.checkpoint(run).path.resolve())
    assert Path(rec["ckpt"]).is_absolute()
    assert (rec["weights"], rec["compute_dtype"], rec["seq_len"]) == ("raw", "float32", S)
    assert rec["tokens"] > 0
    assert {"store", "documents_sha256", "heldout"} <= set(rec)


def test_a_base_never_fine_tuned_is_read_with_ids_1_and_2_unmasked(
    base: Path, tmp_path: Path
) -> None:
    held = store(tmp_path / "heldout", n=4, seed=1)
    rec = read(base, held, "even", tmp_path / "base.json")
    assert rec["rate_factor"] is None
    assert rec["conversations"] == 2
    c = export.checkpoint(base)
    assert 2 in c.state["config"]["model"]["masked_ids"]  # the base masks id 2 ...
    docs = documents(held, V)[0::2]
    answer_ends = sum(int(d.ids[1:][d.mask > 0][-1] == 2) for d in docs)
    targets = sum(int(d.mask.sum()) for d in docs)
    assert answer_ends == 2
    assert rec["tokens"] == targets  # each answer's id 2 is scored


def documents_like(n: int) -> list[Doc]:
    return [Doc(np.zeros(2, np.int32), np.zeros(1, np.float32)) for _ in range(n)]


@pytest.mark.parametrize("n", [0, 3])
def test_an_odd_or_empty_split_is_refused(n: int) -> None:
    with pytest.raises(DataMismatchError):
        answers.half_of(documents_like(n), "even")


def test_a_directory_that_is_not_a_chat_split_is_refused(base: Path, tmp_path: Path) -> None:
    held = store(tmp_path / "heldout", n=4, seed=1)
    m = json.loads((held / "manifest.json").read_text())
    del m["chat"]
    (held / "manifest.json").write_text(json.dumps(m))
    for split in (held, tmp_path / "empty"):
        split.mkdir(exist_ok=True)
        argv = ["--ckpt", str(base), "--heldout", str(split), "--half", "even"]
        assert answers.main([*argv, "--out", str(tmp_path / "x.json")]) == answers.EXIT_DATA
    assert not (tmp_path / "x.json").exists()


def test_a_half_other_than_even_or_odd_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as e:
        answers.main(["--ckpt", "c", "--heldout", "h", "--half", "all", "--out", "o"])
    assert e.value.code == 2


def test_a_model_without_document_masks_is_refused(tmp_path: Path) -> None:
    causal = base_run(tmp_path / "causal", 3, "mask.packing=causal")
    held = store(tmp_path / "heldout", n=4, seed=1)
    argv = ["--ckpt", str(causal), "--heldout", str(held), "--half", "even"]
    assert answers.main([*argv, "--out", str(tmp_path / "x.json")]) == answers.EXIT_CONFIG
