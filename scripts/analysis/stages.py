#!/usr/bin/env python3
"""The training stages' readouts for Billet and its twin.

The analysis plan is `docs/research/stages/analysis-plan.md` (`PLAN` below). This file computes
that plan's readouts by its rules, and the plan records this file's SHA-256. Once a score of a
real fork has been read, this file changes only by a dated amendment to the plan.

    python -I scripts/analysis/stages.py --inputs INPUTS.json --set SET --split STORE/heldout
        --out report.json

INPUTS.json names each arm's records at each stage it was scored at:

    {"billet": {"P": {"heldout": "P/heldout.json", "mc": "P/mc11.json",
                      "samples": "P/mc11-samples.jsonl"},
                "M": {...}, "C": {"heldout": "...", "answer_loss": "C/assistant_loss.json"},
                "W": {...}},
     "twin": {...}}

The stages are P, the plain decay's final checkpoint; M, the mid-training fork's; C, the chat
fine-tune's; W, the blend. C is fine-tuned from M; where the plan's price rule makes P the base
instead, INPUTS.json says so with "chat base": "P". A readout whose records are not given is
reported as not run. A failed check refuses the run (exit 2) before anything is written. It needs
NumPy and the standard library, and it takes its statistics (the bar, the bands, McNemar's exact
test, Holm's correction, the paired bootstrap and its seed) from `analysis.py` beside it, the
frozen script of Billet's own analysis plan (M1), so they are that plan's.

Inputs, each checked before use:
- heldout: `python -m akeratos.eval.heldout --compute-dtype float32 --mask base --records DIR
  --out heldout.json` on --split, the held-out split of M1's store: its 7,314 documents. float32,
  seq_len 2,048, read with the base's mask, Billet's with the table on and the twin's off; the
  records' hashes, counts and sums are checked as M1's were, the first record against the split's
  own layout and every other against the first. P and M are at step 24,415, the last of both; at
  C and at W the two arms are at one step, and an arm's W is at its C's step. A record holds the raw weights' scores and, where the
  run kept an EMA, the averaged weights' (a fine-tune keeps none): a difference is given for
  each set both of its records hold.
- mc and samples: `python -m akeratos.eval.mc --mask base --decontam DIR ... --compute-dtype
  float32 --samples FILE --out mc11.json` over --set, which must be the plan's set by its
  manifest's SHA-256 (`SET_MANIFEST`: the eleven tasks, their items and headline measures).
  float32, seq_len 2,048, no --limit, one tokenizer, every task of the set, the steps as above.
  Every record leaves out the same drop lists, of the same six scans (the store's, the four mix
  components' and the chat store's), and kept the same items: the lists are compared file for
  file by their hashes, so the scan folders' paths and order may differ between records. Each
  task's accuracy from the samples, by the manifest's headline measure, must equal its record's. A model with the table
  is also scored with the table off: that block and its rows are not read.
- answer_loss: a record in the form of the fine-tune's `assistant_loss.json` that also names the
  checkpoint it scored (`"ckpt"`, as a held-out record does) and the conversations: `"half":
  "odd"` and `"conversations": 357`, the half of the chat store's 714 held-out conversations
  that the fine-tuning rate was not chosen on. The fine-tune's own file names neither and scores
  all 714: it is refused.
- What each record is of: every held-out and task record names its checkpoint, and the
  checkpoint's run folder says what it is: `blend.json` a blend (W), `fork.json` a fork (M), a
  `post` block in `run.json` a fine-tune (C), none of them a plain run (P); `run.json` or
  `blend.json` says whether the model has the table. A checkpoint given as another stage or
  arm, or given twice, is refused. Both arms' forks must be of one mix and schedule, each with
  the plan's validation split held out of its pool (`VALID`); both fine-tunes of one recipe,
  each from its arm's chat base, raw weights; both blends of one α, each of its arm's chat base
  and its C. The report names every checkpoint with that record. The script cannot tell the
  last mix's fork from an earlier one's: the report shows the mix. Records name checkpoints by
  absolute paths, and P is scored in its run folder, not from an export, which has no run.json.

Readouts, by the plan's sections (raw weights unless EMA is named):
- Primary: Δ_M = bpb(Billet) − bpb(twin) at M, read against M1's δ by M1's bands. EMA: the same
  with the averaged weights. The same difference at P, C and W is described and carries no band.
- Mid-training's price: bpb(M) − bpb(P) in each arm, and whether it is over δ on the raw weights.
- The chat stage: bpb(C) and bpb(W) minus bpb of the chat base in each arm, Billet's cost minus
  the twin's, and each answer loss: described.
- Tasks: every scored stage's headline accuracy; McNemar's exact two-sided test on each task,
  Holm-corrected across the set's tasks, for Billet against the twin at M and for M against P in
  each arm. Only those tests claim a difference.
- Intervals: 95% percentile intervals of 10,000 paired bootstrap resamples of documents or
  items. They measure evaluation noise only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np


def _frozen() -> ModuleType:
    """`analysis.py` beside this file, loaded from its path: M1's script, never edited."""
    path = Path(__file__).with_name("analysis.py")
    spec = importlib.util.spec_from_file_location("m1_analysis", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path}: not found")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclasses look their module up by name
    spec.loader.exec_module(mod)
    return mod


m1 = _frozen()

PLAN = "docs/research/stages/analysis-plan.md"
ARMS = {"billet": ("on", "table"), "twin": ("off", "off")}  # a record's `table`, a sample's `term`
STAGES = ("P", "M", "C", "W")
KINDS = {"heldout", "mc", "samples", "answer_loss"}
CHAT_BASE = "chat base"  # an optional key of INPUTS.json: the stage C was fine-tuned from, M or P
SCANS = 6  # the sets a model of the stages read: the store, four mix components, the chat store
# manifest.json of set 2b88132636d0bafe: the eleven tasks, their items and headline measures
SET_MANIFEST = "c531d8b3e03169701e67fc17846afdf6c44c62e95988b9b73ae185184645f775"
# valid.json's documents_sha256 for the validation split: the 7,314 documents every fork holds out
VALID = "00590e46b1fd22c8ca3e36c50f7a6b85fb6d04abbd6aa7a0113ad38f139524a3"
ANSWERS = {"half": "odd", "conversations": 357}  # the held-out conversations an answer loss is of
NO_EMA = "not run: a record holds no averaged weights"
PRICE_RULE = (
    "an arm misses when its price is more than δ on the raw weights; what follows is the plan's "
    "section 'When mid-training misses its bar'"
)
Refused = m1.Refused


def _records(path: Path, rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """A held-out record's documents.npy and targets.npy, their hashes and fields checked."""
    try:
        d, sums = Path(rec["records"]["dir"]), dict(rec["records"]["sha256"])
    except (KeyError, TypeError, ValueError):
        raise Refused(f"{path}: no records block (score with --records)") from None
    tries = (d, path.parent / d, path.parent / d.name)  # as recorded, or beside a moved record
    d = next((c for c in tries if (c / "documents.npy").is_file()), d)
    for f in ("documents.npy", "targets.npy"):
        if not (d / f).is_file() or m1.sha256(d / f) != sums.get(f):
            raise Refused(f"{d / f}: missing, or its SHA-256 differs from {path}'s")
    docs, tg = m1._npy(d / "documents.npy"), m1._npy(d / "targets.npy")
    lack = {"targets", "bytes"} - set(docs.dtype.names or ())
    lack |= {"document", "window"} - set(tg.dtype.names or ())
    if lack:
        raise Refused(f"{d}: the records lack {sorted(lack)}")
    return docs, tg


def read_heldout(path: Path, table: str) -> m1.Scored:
    """A held-out record read with the base's mask and its records files, checked as M1's were."""
    rec = m1._json(path)
    want = {"dtype": m1.FLOAT32, "table": table, "mask": "base", "seq_len": m1.SEQ_LEN}
    if any(rec.get(k) != v for k, v in want.items()):
        raise Refused(f"{path}: want {want}")
    docs, tg = _records(path, rec)
    counts = (len(docs), len(tg), int(docs["bytes"].sum()))
    if (rec.get("docs"), rec.get("targets"), rec.get("bytes")) != counts:
        raise Refused(f"{path}: its counts differ from its records'")
    if counts != (m1.EXPECT["docs"], m1.EXPECT["targets"], m1.EXPECT["bytes"]):
        raise Refused(f"{path}: not the {m1.EXPECT['docs']:,} held-out documents M1 names")
    scored = m1.Scored(path, rec, docs, tg)
    if "raw" not in weight_sets(scored):
        raise Refused(f"{path}: no raw-weights scores")
    for s in weight_sets(scored):
        per_doc = np.bincount(tg["document"], weights=tg[s].astype(np.float64), minlength=len(docs))
        bpb = float(docs[s].sum() / (m1.LN2 * docs["bytes"].sum()))
        if not np.allclose(per_doc, docs[s], rtol=0.0, atol=1e-9):
            raise Refused(f"{path}: the {s} targets' nats do not sum to their documents'")
        if abs(bpb - rec[s].get("bpb", np.nan)) > 1e-10:
            raise Refused(f"{path}: the {s} documents give bpb {bpb}, not the record's")
    return scored


def weight_sets(*records: m1.Scored) -> tuple[str, ...]:
    """The sets of weights (raw, ema) every one of the records scored: a fine-tune keeps no EMA."""

    def has(r: m1.Scored, s: str) -> bool:
        names = (r.documents.dtype.names or (), r.targets.dtype.names or ())
        return isinstance(r.rec.get(s), dict) and all(s in n for n in names)

    return tuple(s for s in ("raw", "ema") if all(has(r, s) for r in records))


def same_text(a: m1.Scored, b: m1.Scored) -> None:
    """Two records score the same documents, targets and windows."""
    same = all(np.array_equal(a.documents[f], b.documents[f]) for f in ("targets", "bytes"))
    same &= all(np.array_equal(a.targets[f], b.targets[f]) for f in ("document", "window"))
    if not same:
        raise Refused(f"{a.path} and {b.path} score different documents or targets")


def difference(a: m1.Scored, b: m1.Scored, names: tuple[str, str], stream: int) -> dict[str, Any]:
    """bpb(a) − bpb(b) for each set of weights both records scored, each with its interval."""
    y = a.documents["bytes"].astype(np.float64)
    out: dict[str, Any] = {}
    for j, s in enumerate(weight_sets(a, b)):
        x, z = a.documents[s].astype(np.float64), b.documents[s].astype(np.float64)
        reps = m1.resample_sums(np.column_stack([x - z, y]), m1.rng("documents", 2 * stream + j))
        out[s] = {
            names[0]: float(x.sum() / (m1.LN2 * y.sum())),
            names[1]: float(z.sum() / (m1.LN2 * y.sum())),
            "delta": float((x - z).sum() / (m1.LN2 * y.sum())),
            "delta ci95": m1.interval(reps[:, 0] / (m1.LN2 * reps[:, 1])),
            "interval": m1.noise("documents"),
        }
    return out


def of_differences(
    a: tuple[m1.Scored, m1.Scored], b: tuple[m1.Scored, m1.Scored], stream: int
) -> dict[str, Any]:
    """(bpb(a0) − bpb(a1)) − (bpb(b0) − bpb(b1)), raw weights, with its interval."""
    y = a[0].documents["bytes"].astype(np.float64)
    nats = [s.documents["raw"].astype(np.float64) for s in (*a, *b)]
    x = (nats[0] - nats[1]) - (nats[2] - nats[3])
    reps = m1.resample_sums(np.column_stack([x, y]), m1.rng("documents", 2 * stream))
    return {
        "delta": float(x.sum() / (m1.LN2 * y.sum())),
        "delta ci95": m1.interval(reps[:, 0] / (m1.LN2 * reps[:, 1])),
        "interval": m1.noise("documents"),
    }


Held = dict[str, dict[str, m1.Scored]]  # {arm: {stage: record}}


def table_effect(h: Held, edge: float) -> dict[str, Any]:
    """Billet minus the twin at each stage both were scored at: M is the primary readout."""
    out: dict[str, Any] = {"primary": m1.NOT_RUN, "ema": m1.NOT_RUN, "table at each stage": {}}
    for i, stage in enumerate(STAGES):
        if stage not in h["billet"] or stage not in h["twin"]:
            continue
        b, t = h["billet"][stage], h["twin"][stage]
        if b.rec.get("step") != t.rec.get("step"):
            raise Refused(f"{b.path} and {t.path} are of different steps")
        d = difference(b, t, ("billet", "twin"), i)
        if stage != "M":
            out["table at each stage"][stage] = d | {"status": "described, not tested"}
            continue
        for v in d.values():
            v |= {"band": m1.band(v["delta"], edge), "status": "read against δ by M1's bands"}
        claimed = abs(d["raw"]["delta"]) < m1.EQUIVALENCE
        out["primary"] = d["raw"] | {"equivalence": {"edge": m1.EQUIVALENCE, "claimed": claimed}}
        out["ema"] = d.get("ema", NO_EMA)
    return out


def price(h: Held, edge: float) -> dict[str, Any] | str:
    """Mid-training's price in each arm: bpb(M) − bpb(P), and whether it is over δ."""
    out: dict[str, Any] = {}
    for i, arm in enumerate(ARMS):
        if "M" in h[arm] and "P" in h[arm]:
            out[arm] = difference(h[arm]["M"], h[arm]["P"], ("M", "P"), 10 + i)
            out[arm]["raw"]["over δ"] = out[arm]["raw"]["delta"] > edge
    return out | {"rule": PRICE_RULE, "read on": "the raw weights"} if out else m1.NOT_RUN


def chat_cost(h: Held, base: str) -> dict[str, Any] | str:
    """What the chat stage costs the held-out text in each arm, and Billet's cost minus the twin's.

    `base` is the stage C was fine-tuned from: M, or P when mid-training missed its bar twice.
    """
    out: dict[str, Any] = {}
    for j, stage in enumerate(("C", "W")):
        name, both = f"{stage} minus {base}", []
        for i, arm in enumerate(ARMS):
            if base in h[arm] and stage in h[arm]:
                both.append((h[arm][stage], h[arm][base]))
                out.setdefault(arm, {})[name] = difference(*both[-1], (stage, base), 20 + 2 * i + j)
        if len(both) == len(ARMS):
            out.setdefault("billet minus twin", {})[name] = of_differences(both[0], both[1], 30 + j)
    return out | {"status": "described, not tested"} if out else m1.NOT_RUN


def held_out(h: Held, edge: float, base: str) -> dict[str, Any]:
    """The primary readout, the table's difference at each stage, the price and the chat cost."""
    final = m1.EXPECT["steps"]
    for arm in ARMS:
        for stage in ("P", "M"):
            if stage in h[arm] and h[arm][stage].rec.get("step") != final:
                raise Refused(f"{h[arm][stage].path}: not step {final:,}, the last of P and of M")
        if {"C", "W"} <= set(h[arm]) and h[arm]["W"].rec.get("step") != h[arm]["C"].rec.get("step"):
            raise Refused(f"{h[arm]['W'].path}: a blend is at its fine-tune's step")
    return table_effect(h, edge) | {"price": price(h, edge), "chat cost": chat_cost(h, base)}


# ---------------------------------------------------------------- tasks


def read_set(root: Path) -> tuple[Any, dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    """The plan's set: its id, every task's items by doc_id, and every task's headline measure.

    The manifest is the plan's by its SHA-256, and each task file is the manifest's by its own.
    """
    m = m1._json(root / "manifest.json")
    if m1.sha256(root / "manifest.json") != SET_MANIFEST:
        raise Refused(f"{root}: not the plan's task set: its manifest's SHA-256 is another")
    items: dict[str, dict[str, dict[str, Any]]] = {}
    for task, row in sorted((m.get("tasks") or {}).items()):
        path = root / f"{task}.jsonl"
        if not path.is_file() or m1.sha256(path) != row.get("sha256"):
            raise Refused(f"{path}: missing, or its SHA-256 differs from the manifest's")
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]
        items[task] = {it["doc_id"]: it for it in lines}
        if len(items[task]) != row.get("n"):
            raise Refused(
                f"{path}: {len(items[task])} distinct items, the manifest's n {row.get('n')}"
            )
    return m.get("set_id"), items, {t: row.get("headline") for t, row in m["tasks"].items()}


def read_mc(path: Path, table: str, set_id: Any) -> dict[str, Any]:
    """An mc record the plan can use: float32, the base's mask, every kept item, this set."""
    rec = m1._json(path)
    want = {
        "dtype": m1.FLOAT32,
        "table": table,
        "mask": "base",
        "seq_len": m1.SEQ_LEN,
        "limit": None,
        "set_id": set_id,
    }
    if any(rec.get(k) != v for k, v in want.items()) or not rec.get("tokenizer_sha256"):
        raise Refused(f"{path}: want {want} and a tokenizer_sha256")
    return rec


def read_samples(path: Path, term: str) -> dict[tuple[str, str], dict[str, Any]]:
    """The raw-weights rows of an mc --samples file for `term`, by (task, doc_id)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        row = json.loads(line) if line else {}
        if row.get("weights") == "raw" and row.get("term") == term:
            key = (row["task"], row["doc_id"])
            if key in out:
                raise Refused(f"{path}: {key} appears twice")
            out[key] = row
    return out


def right(task: str, headline: str, item: dict[str, Any], row: dict[str, Any]) -> bool:
    """Whether one scored item is right by its task's headline measure."""
    reqs, gold = item["requests"], item["gold"]
    ll = np.asarray(row["ll"], dtype=np.float64)
    if len(ll) != len(reqs) or len(row["greedy"]) != len(reqs) or not np.isfinite(ll).all():
        raise Refused(f"{task} item {item['doc_id']}: its samples do not fit its requests")
    if task == "lambada_openai":
        return bool(row["greedy"][0])
    if headline == "acc_norm":
        ll = ll / np.array([float(len(r["continuation"][len(m1.DELIM) :])) for r in reqs])
    return int(np.argmax(ll)) == gold


class Tasks:
    """One arm's scored stage: its record, and each task's kept items with whether each is right."""

    def __init__(
        self,
        mc: Path,
        samples: Path,
        arm: str,
        set_id: Any,
        items: dict[str, Any],
        heads: dict[str, Any],
    ) -> None:
        self.path, self.rec = mc, read_mc(mc, ARMS[arm][0], set_id)
        rows = read_samples(samples, ARMS[arm][1])
        decontam = self.rec.get("decontam") or {}
        self.scans = [f.get("store") for f in decontam.get("folders") or []]
        self.ids: dict[str, list[str]] = {}
        self.right: dict[str, np.ndarray] = {}
        # A model with the table is also scored with the table off: that block is not a task.
        scored = {t: v for t, v in (self.rec.get("raw") or {}).items() if t != "table_off"}
        if set(scored) != set(items):
            raise Refused(f"{mc}: scores {sorted(scored)}, not the set's {len(items)} tasks")
        for task, row in sorted(scored.items()):
            if row.get("headline") not in ("acc", "acc_norm") or row["headline"] != heads[task]:
                raise Refused(f"{mc}: {task}'s headline is not the set's, {heads[task]!r}")
            ids = [d for d in items[task] if (task, d) in rows]
            if len(ids) != row.get("n") or len(ids) != (decontam.get(task) or {}).get("kept"):
                raise Refused(f"{samples}: {task}'s rows are not the record's kept items")
            r = np.array(
                [right(task, row["headline"], items[task][d], rows[(task, d)]) for d in ids],
                dtype=np.float64,
            )
            if abs(float(r.mean()) - row[row["headline"]]) > 1e-12:
                raise Refused(f"{samples}: {task}'s accuracy differs from its record's")
            self.ids[task], self.right[task] = ids, r

    def accuracy(self) -> dict[str, float]:
        """Each task's headline accuracy."""
        return {t: float(r.mean()) for t, r in self.right.items()}


def family(a: Tasks, b: Tasks, names: tuple[str, str], stream: int) -> dict[str, Any]:
    """McNemar's exact test on each task for a against b, Holm-corrected across the tasks."""
    if a.rec["tokenizer_sha256"] != b.rec["tokenizer_sha256"] or a.ids != b.ids:
        raise Refused(f"{a.path} and {b.path} differ in tokenizer or in the items they scored")
    tasks: dict[str, Any] = {}
    for i, task in enumerate(sorted(a.ids)):
        ca, cb = a.right[task], b.right[task]
        n, only_a, only_b = (
            len(ca),
            int(((ca == 1) & (cb == 0)).sum()),
            int(((ca == 0) & (cb == 1)).sum()),
        )
        reps = m1.resample_sums((ca - cb)[:, None], m1.rng("items", 100 * stream + i))
        tasks[task] = {
            "items": n,
            "headline": a.rec["raw"][task]["headline"],
            names[0]: float(ca.mean()),
            names[1]: float(cb.mean()),
            "delta": float((ca - cb).mean()),
            "delta ci95": m1.interval(reps[:, 0] / n),
            f"right for {names[0]} only": only_a,
            f"right for {names[1]} only": only_b,
            "p": m1.mcnemar(only_a, only_b),
            "interval": m1.noise("zero-shot items"),
        }
    adjusted = m1.holm({t: v["p"] for t, v in tasks.items()})
    for t, v in tasks.items():
        v |= {"p holm": adjusted[t], "difference claimed": adjusted[t] <= m1.ALPHA}
    return {
        "tasks": tasks,
        "family": f"Holm over these {len(tasks)} tasks at {m1.ALPHA:.0%} family-wise",
    }


def scans_of(rec: dict[str, Any]) -> dict[str, Any]:
    """A task record's scan record without what may rightly differ: its folders' paths and order."""
    decontam = rec.get("decontam") or {}
    folders = [{key: v for key, v in f.items() if key != "dir"} for f in decontam.get("folders") or []]
    out = {key: v for key, v in decontam.items() if key not in ("dirs", "folders")}
    return out | {"folders": sorted(folders, key=lambda f: str(f.get("store")))}


def zero_shot(k: dict[str, dict[str, Tasks]]) -> dict[str, Any]:
    """Every scored stage's accuracies, and the plan's three families of tests."""
    first = next(t for arm in ARMS for t in k[arm].values())
    scans = first.scans
    for arm, other in (("billet", "twin"), ("twin", "billet")):
        for stage, t in k[arm].items():
            # P and M at their last step; at C and at W the two arms at one step.
            final = stage in ("P", "M")
            want = m1.EXPECT["steps"] if final else k[other].get(stage, t).rec.get("step")
            if t.rec.get("step") != want:
                raise Refused(f"{t.path}: step {t.rec.get('step')}, not {want}")
            if len(set(scans)) != SCANS or None in scans:
                raise Refused(f"{t.path}: not the items that {SCANS} scans keep")
            if scans_of(t.rec) != scans_of(first.rec) or t.ids != first.ids:
                raise Refused(f"{t.path}: not the items of {first.path}, left out by the same lists")
    out: dict[str, Any] = {
        "accuracy": {arm: {s: t.accuracy() for s, t in k[arm].items()} for arm in ARMS},
        "scanned sets": scans,
    }
    if "M" in k["billet"] and "M" in k["twin"]:
        out["billet against the twin at M"] = family(
            k["billet"]["M"], k["twin"]["M"], ("billet", "twin"), 0
        )
    for i, arm in enumerate(ARMS):
        if "M" in k[arm] and "P" in k[arm]:
            out[f"M against P, {arm}"] = family(k[arm]["M"], k[arm]["P"], ("M", "P"), 1 + i)
    out["claims"] = (
        "only a Holm-adjusted McNemar test claims a difference; the other figures are described"
    )
    return out


# ---------------------------------------------------------------- what was scored


def _real(path: Any) -> str | None:
    """A recorded path with its links resolved, so two records of one checkpoint agree."""
    return str(Path(path).resolve()) if isinstance(path, str) and path else None


def made_as(ckpt: str) -> tuple[str, dict[str, Any], bool]:
    """A checkpoint's stage, the record that says so, and whether its model has the table.

    All three come from the checkpoint's run folder: `blend.json` is a blend's (W), `fork.json` a
    fork's (M), a `post` block in `run.json` a fine-tune's (C), and a run with none of them is a
    plain run, whose last checkpoint is P.
    """
    run = Path(ckpt).parent
    if (run / "blend.json").is_file():
        blend = m1._json(run / "blend.json")
        return "W", blend, blend.get("table") is not None
    if not (run / "run.json").is_file():
        raise Refused(f"{ckpt}: its run folder holds no run.json or blend.json to say what it is")
    config = m1._json(run / "run.json").get("config") or {}
    table = bool((config.get("model") or {}).get("table"))
    if (run / "fork.json").is_file():
        return "M", m1._json(run / "fork.json"), table
    post = config.get("post")
    return ("C", post, table) if post else ("P", {}, table)


def checkpoints(h: Held, k: dict[str, dict[str, Tasks]]) -> dict[str, dict[str, str]]:
    """The checkpoint each scored stage names: one for its held-out and its task record."""
    out: dict[str, dict[str, str]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        recs = [(s, x.path, x.rec) for s, x in h[arm].items()]
        recs += [(s, t.path, t.rec) for s, t in k[arm].items()]
        for stage, path, rec in recs:
            ckpt = _real(rec.get("ckpt"))
            if ckpt is None or out[arm].setdefault(stage, ckpt) != ckpt:
                raise Refused(f"{path}: no checkpoint, or not that of {arm}'s other {stage} record")
    return out


def lineage(ckpts: dict[str, dict[str, str]], base: str) -> dict[str, Any]:
    """Every scored checkpoint with what its run folder says it is, checked against the plan.

    A checkpoint is of the stage and arm it is given as, and is given once. Both arms' forks are
    of one mix and schedule, and each held the plan's validation split out: its documents, by
    their hash, whichever run the split was cut from. Both fine-tunes are of one recipe, each
    from its arm's chat base, raw weights. Both blends are of one α, each of its arm's chat base and its C.
    A link to a stage that was not scored cannot be checked, and is reported as recorded.
    """
    given = [c for arm in ARMS for c in ckpts[arm].values()]
    if len(set(given)) != len(given):
        raise Refused("one checkpoint is given at two places")
    out: dict[str, Any] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for stage, ckpt in ckpts[arm].items():
            found, made, table = made_as(ckpt)
            if found != stage or table != (ARMS[arm][0] == "on"):
                has = "has" if table else "has no"
                raise Refused(f"{ckpt}: given as {arm}'s {stage}; it is a {found} and {has} table")
            out[arm][stage] = {"ckpt": ckpt, "made": made}
        post = out[arm].get("C", {}).get("made")
        blend = out[arm].get("W", {}).get("made")
        start, chat = ckpts[arm].get(base), ckpts[arm].get("C")
        if post and (post.get("weights") != "raw" or start not in (None, _real(post.get("base")))):
            raise Refused(f"{arm}'s C was not fine-tuned from the raw weights of its {base}")
        if blend:
            b, c = blend.get("base") or {}, blend.get("chat") or {}
            if b.get("weights") != "raw" or start not in (None, _real(b.get("path"))):
                raise Refused(f"{arm}'s W does not blend the raw weights of its {base}")
            if chat not in (None, _real(c.get("path"))):
                raise Refused(f"{arm}'s W does not blend its C")
    same = {
        "M": lambda r: {key: v for key, v in r.items() if key not in ("pin", "hold_out")},
        "C": lambda r: {key: v for key, v in r.items() if key != "base"},
        "W": lambda r: r.get("alpha"),
    }
    for stage, part in same.items():
        both = [out[arm][stage]["made"] for arm in ARMS if stage in out[arm]]
        if len(both) == len(ARMS) and part(both[0]) != part(both[1]):
            raise Refused(f"the two arms' {stage} were not made alike: see fork.json, run.json or blend.json")
        held = [(r.get("hold_out") or {}).get("documents_sha256") for r in both]
        if stage == "M" and any(h != VALID for h in held):
            raise Refused("a fork did not hold the plan's validation split out of its pool")
    return out


# ---------------------------------------------------------------- the report


def _paths(inputs: Any, base: Path) -> dict[str, dict[str, dict[str, Path]]]:
    """INPUTS.json as {arm: {stage: {kind: path}}}, paths taken from the file's own folder."""
    inputs = (
        {k: v for k, v in inputs.items() if k != CHAT_BASE} if isinstance(inputs, dict) else inputs
    )
    ok = isinstance(inputs, dict) and set(inputs) == set(ARMS)
    ok = ok and all(isinstance(v, dict) and set(v) <= set(STAGES) for v in inputs.values())
    ok = ok and all(
        isinstance(r, dict) and set(r) <= KINDS for v in inputs.values() for r in v.values()
    )
    if not ok:
        raise Refused(
            f"the inputs name arms {sorted(ARMS)}, stages among {STAGES} and kinds among {sorted(KINDS)}"
        )
    out: dict[str, dict[str, dict[str, Path]]] = {}
    for arm, stages in inputs.items():
        out[arm] = {
            s: {k: base / Path(p).expanduser() for k, p in r.items()} for s, r in stages.items()
        }
        if any(("mc" in r) != ("samples" in r) for r in out[arm].values()):
            raise Refused(f"{arm}: mc and samples go together")
    return out


def run(a: argparse.Namespace) -> dict[str, Any]:
    """Every readout of the plan whose records are given."""
    inputs = m1._json(a.inputs)
    paths = _paths(inputs, a.inputs.parent)
    base = inputs.get(CHAT_BASE, "M")
    if base not in ("M", "P"):
        raise Refused(f"{a.inputs}: {CHAT_BASE!r} is M or P")
    files = [p for stages in paths.values() for r in stages.values() for p in r.values()]
    files += [a.set / "manifest.json"]
    report: dict[str, Any] = {
        "what": "the training stages' readouts for Billet and its twin",
        "plan": PLAN,
        "analysis sha256": m1.sha256(Path(__file__)),
        "m1 analysis sha256": m1.sha256(Path(m1.__file__)),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs": {str(p): m1.sha256(p) if p.is_file() else m1._missing(p) for p in files},
        "bar": m1.bar(m1.EXPECT["targets"], m1.EXPECT["bytes"]),
        CHAT_BASE: base,
    }
    h = {
        arm: {
            s: read_heldout(r["heldout"], ARMS[arm][0])
            for s, r in paths[arm].items()
            if "heldout" in r
        }
        for arm in ARMS
    }
    scored = [x for arm in ARMS for x in h[arm].values()]
    for x in scored[1:]:
        same_text(scored[0], x)
    if scored:  # the first record against the split's own layout; the rest against the first
        m1.check_pair(scored[0], scored[0], scored[0].rec.get("step"), m1.read_split(a.split))
    report |= held_out(h, report["bar"]["delta"], base)
    set_id, items, heads = read_set(a.set)
    k = {
        arm: {
            s: Tasks(r["mc"], r["samples"], arm, set_id, items, heads)
            for s, r in paths[arm].items()
            if "mc" in r
        }
        for arm in ARMS
    }
    report["tasks"] = zero_shot(k) if any(k.values()) else m1.NOT_RUN
    ckpts = checkpoints(h, k)
    report["scored"] = lineage(ckpts, base)
    losses: dict[str, Any] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for stage, r in paths[arm].items():
            if "answer_loss" in r:
                loss = m1._json(r["answer_loss"])
                if any(loss.get(key) != v for key, v in ANSWERS.items()):
                    raise Refused(f"{r['answer_loss']}: not an answer loss of {ANSWERS}")
                if stage not in ckpts[arm] or _real(loss.get("ckpt")) != ckpts[arm][stage]:
                    raise Refused(f"{r['answer_loss']}: not of {arm}'s scored {stage} checkpoint")
                losses[arm][stage] = loss
    report["answer loss"] = (
        (losses | {"status": "described, not tested"}) if any(losses.values()) else m1.NOT_RUN
    )
    return report


def main(argv: list[str] | None = None) -> int:
    """Write the report; returns 0, or 2 when an input is refused."""
    p = argparse.ArgumentParser(
        prog="stages.py", description="The training stages' readouts for Billet and its twin."
    )
    p.add_argument(
        "--inputs", type=Path, required=True, help="a JSON file naming each arm's records by stage"
    )
    p.add_argument(
        "--set", type=Path, required=True, help="the prepared task set the mc records scored"
    )
    p.add_argument(
        "--split", type=Path, required=True, help="the store's held-out split the records scored"
    )
    p.add_argument("--out", type=Path, required=True, help="the report (JSON)")
    a = p.parse_args(argv)
    try:
        report = run(a)
    except Refused as e:
        sys.stderr.write(f"refused: {e}\n")
        return 2
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
