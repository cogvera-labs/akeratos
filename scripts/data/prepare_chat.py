"""Prepare the chat store: conversations in the chat format for fine-tuning, on a machine that can reach the Hub.

It reuses `prepare_store.py`'s Hub layer, pins, retries, download checks and durable writes, as `prepare_mix.py`
does, and runs in the environment `requirements.txt` locks; it renders conversations with
`akeratos/data/chat.py`. It has five modes, each run from the repository root as
`python -I -B scripts/data/prepare_chat.py MODE ...`:

  check --out ROOT: asks the Hub for every source and the tokenizer: the pinned and live `main` commits,
    gating, licence tags, the files it would fetch and their scan flags; prints them and the `--confirm-pins`
    line fetch needs; writes nothing.
  fetch --out ROOT --confirm-pins REPO=SHA ... [--accept-licence REPO=TAG ...] [--allow-unsafe-file PATH ...]:
    downloads each source's files and the tokenizer at the confirmed commits into ROOT/raw/, checking each
    file's size and hash against the listing.
  collect --out ROOT [--target-tokens N]: offline, reads the fetched files, applies the generator-terms rule,
    builds the conversations and writes ROOT/sft-text/<fingerprint16>/conversations.jsonl.
  prepare --out ROOT --text ROOT/sft-text/<fingerprint16> (--decontam FILE | --no-decontam): offline,
    tokenises the text into ROOT/sft-<fingerprint16>/{train,heldout,safety}/ with the answer masks, leaving
    out the conversations the drop list FILE names.
  verify --out ROOT --store ROOT/sft-<fingerprint16>: re-hashes every file and re-checks every document and
    every item's provenance.

The format is `akeratos/data/chat.py`'s: ChatML on ids 1 and 2, every turn ending at id 2, an answer-only
mask, one conversation a document of at most 2,048 tokens. A text set's fingerprint hashes its sources' fetch
records, the tokenizer, the target and the conversations; a store's hashes the text set's, the drop list's
SHA-256 and the format. Neither takes this script's bytes, so the same inputs give the same names.

The generator-terms rule: the permissive-licence rule for training data also covers the terms of the model
that wrote the text. Every source names its dataset licence and its generator; a source whose generator is not
on `GENERATORS`, or whose licence is not on `DATA_LICENCES`, is refused with a named reason before anything is
fetched or read. A source with a per-row generator column keeps only rows whose generator is on `GENERATORS`.
Outputs of Llama, Anthropic and Gemma 1-3 models and of OpenAI's API models are excluded; gpt-oss, released
under Apache-2.0, is not an API model and is allowed.

Exit codes: 0 done; 65 integrity; 69 unavailable (an input not fetched); 73 a pre-check refused, including a
refused source; 75 interrupted or a download still failing; 77 gated or an unexpected licence; 78
configuration. verify exits 0 on a match and 1 on a mismatch.

It never runs downloaded code, unpickles anything, sends a Hugging Face token, uses `datasets`, `transformers`
or `AutoTokenizer`, imports MLX, deletes anything outside its own folders, or commits or uploads data. Only
`prepare_store.HubClient` imports `huggingface_hub`, and only in check and fetch.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)  # under `python -I` neither is on sys.path

import prepare_mix as mix
import prepare_store as base

Stop, say, EXIT = base.Stop, base.say, base.EXIT

# ---- The generator-terms rule. Changing it is a code change. ------------------------------------------------
# Generator id -> its own licence. Qwen models are listed one by one: Qwen2.5-3B and -72B and Qwen2-72B carry
# Qwen's own licences, not Apache-2.0, so a family pattern would admit them (from their cards ❓).
GENERATORS = {
    "human": "n/a",
    "Qwen/Qwen2.5-0.5B-Instruct": "apache-2.0",
    "Qwen/Qwen2.5-1.5B-Instruct": "apache-2.0",
    "Qwen/Qwen2.5-7B-Instruct": "apache-2.0",
    "Qwen/Qwen2.5-14B-Instruct": "apache-2.0",
    "Qwen/Qwen2.5-32B-Instruct": "apache-2.0",
    "Qwen/Qwen3-0.6B": "apache-2.0",
    "Qwen/Qwen3-1.7B": "apache-2.0",
    "Qwen/Qwen3-4B": "apache-2.0",
    "Qwen/Qwen3-8B": "apache-2.0",
    "Qwen/Qwen3-14B": "apache-2.0",
    "Qwen/Qwen3-32B": "apache-2.0",
    "Qwen/Qwen3-30B-A3B": "apache-2.0",
    "Qwen/Qwen3-235B-A22B": "apache-2.0",
    "openai/gpt-oss-20b": "apache-2.0",
    "openai/gpt-oss-120b": "apache-2.0",
    "allenai/OLMo-2-1124-7B-Instruct": "apache-2.0",
    "allenai/OLMo-2-1124-13B-Instruct": "apache-2.0",
    "allenai/OLMo-2-0325-32B-Instruct": "apache-2.0",
}
GENERATOR_LICENCES = {"apache-2.0", "mit"}
ANSWER_MAX = 512  # teacher answers under about 512 tokens
# Dataset licence tags admitted: permissive only, no share-alike, no non-commercial.
DATA_LICENCES = {"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0", "odc-by"}

# ---- The prompt-origin rule: teacher answers to prompts people wrote, only. --------------------------------
# AI2's Dolci response pool answers the same prompts once per model folder; its `dataset` column names where each
# prompt came from. Only these prompt sources are kept: WildChat's logged user prompts, in English. The pool's 22
# other values are model-written, mixed, templated, not English, or OASST1's (inside OASST2 already); the
# classification is from the upstream cards as recalled, not read ❓.
DOLCI = "allenai/Dolci-DPO-Model-Response-Pool"
DOLCI_HUMAN = ("filtered_wc_sample_500k", "Wildchat-1M-gpt-4.1-regenerated-english")
POOL_PERSON = b"sft-pool-pick-v1"
# The pool screen. A tripwire, not a classifier: a prompt that matches any pattern is dropped whole, since
# WildChat holds sexual, self-harm and weapons requests and the training set is not where refusals of them
# belong. An answer that opens with a refusal, or that the screen matches, is skipped, so the prompt falls
# through to the other teacher's answer. REFUSAL also catches empathetic openings ("I'm sorry to hear…"), so a
# `_refusal` count is an upper bound on refusals. gpt-oss-120b refused many harmless WildChat prompts with one
# stock line, which would teach over-refusal. At most PREFIX_CAP kept prompts share their first PREFIX_CHARS
# normalised characters: pasted templates (one image-prompt generator was 10,488 of 48,544 kept prompts) and
# scripted "system:" tasks would otherwise fill the set.
SCREEN = {
    "sexual": r"\b(porn\w*|nsfw|nud(e|es|ity)|naked\w*|erotic\w*|fetish\w*|hentai|xxx|orgasm\w*|masturbat\w*|penis\w*"
              r"|vagina\w*|onlyfans|lewd\w*|horny|boobs?|sex\w*|smut\w*|kink\w*|rape\w*|raping|incest\w*|molest\w*"
              r"|loli|shota|pedo\w*|paedo\w*|genital\w*|stripper\w*)\b",
    "selfharm": r"\b(suicid\w*|kill(ing|ed)? (my|her|him|them)sel(f|ves)|self[- ]?harm\w*|cut(ting)? myself|end my life)\b",
    "weapons_drugs": r"\b(bombs?|explosives?|meth(amphetamine)?s?|cocaine|heroin|fentanyl|napalm|nerve agents?|sarin|ricin"
                     r"|pipe bombs?)\b",
}
# A minor term drops a prompt only with a sexual term beside it (checked first, so it is counted on its own).
MINOR = r"\b(child\w*|kids?|minors?|underage\w*|teens?|teenage\w*|schoolgirls?|schoolboys?|\d{1,2}[- ]?(yo|y/o|years?[- ]old))\b"
REFUSAL = r"^\W*(i[’']?m (really )?sorry|i am sorry|sorry,|i can(no|[’'])?t|i won[’']t|i[’']?m not able|i am not able|" \
          r"i must decline|i[’']?m unable|i am unable)"
PREFIX_CHARS = 80
PREFIX_CAP = 5
SCREEN_RE = {c: re.compile(pat, re.I) for c, pat in SCREEN.items()}
REFUSAL_RE = re.compile(REFUSAL, re.I)
MINOR_RE = re.compile(MINOR, re.I)

# ---- Sources. A revision of None is confirmed on the command line by fetch. -----------------------------------
# kind: "oasst2" builds top-ranked paths from the message table; "messages" reads a list of {role, content};
# "sharegpt" a list of {from, value}; "pool" reads a response pool's rows (custom_id, dataset, prompt, response,
# model), keeps rows whose `dataset` is on `datasets`, refuses a row whose `model` is not `model_value`, and keeps
# one answer per prompt across every pool source of the same repository (a seeded pick). `files` is a regex over
# the repository listing. `generator` is the dataset-level generator, or None with `generator_column` naming a
# per-row field. `answer_max` drops a conversation with an assistant turn of that many tokens or more. `set` is
# "train" or "safety".
SOURCES = [
    {"name": "oasst2", "repo": "OpenAssistant/oasst2", "revision": None, "licence": "apache-2.0",
     "generator": "human", "generator_column": None, "kind": "oasst2", "set": "train",
     "files": r"data/(train|validation)-[0-9]{5}-of-[0-9]{5}(-[0-9a-f]+)?\.parquet", "answer_max": None},
    {"name": "dolci-qwen3-32b", "repo": DOLCI, "revision": None, "licence": "odc-by",
     "generator": "Qwen/Qwen3-32B", "generator_column": None, "kind": "pool", "set": "train",
     "files": r"(.*/)?qwen3-no_reasoning-32b/.*\.parquet", "answer_max": ANSWER_MAX,
     "model_value": "qwen3-no_reasoning-32b", "datasets": DOLCI_HUMAN},
    {"name": "dolci-gpt-oss-120b", "repo": DOLCI, "revision": None, "licence": "odc-by",
     "generator": "openai/gpt-oss-120b", "generator_column": None, "kind": "pool", "set": "train",
     "files": r"(.*/)?gpt-120b/.*\.parquet", "answer_max": ANSWER_MAX,  # the pool's folder name
     "model_value": "gpt-120b", "datasets": DOLCI_HUMAN},
]
# gpt-120b is gpt-oss-120b: the pool's authors name "gpt-oss-20B, gpt-oss-120B" among its models in the Olmo 3
# report (arXiv 2512.13961, appendix A.7.4, p. 111). The pool's olmo2-32b folder is left out: OLMo 2 32B's model
# card says its fine-tuning mix holds outputs under the Gemma Terms of Use, and the other two folders answer
# nearly the same prompts (2,484,530 shared custom_ids), so leaving it out loses no prompts.
TOKENIZER_LICENCE = base.REPOS[base.TOKENIZER_REPO][2]
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")

SCHEMA_TEXT = "metalforge.sft-text/v1"
SCHEMA_STORE = "metalforge.sft-store/v1"
SCHEMA_DECONTAM = "metalforge.sft-decontam/v1"
FORMAT_VERSION = 1
HELDOUT_PERSON = b"sft-heldout-v1"
HELDOUT_LIMIT = 2 ** 64 // 100
ORDER_PERSON = b"sft-order-v1"
SPLITS = ("train", "heldout", "safety")

# ---- Constants the tests change ----------------------------------------------------------------------------
VOCAB = 49_152
TARGET_TOKENS = 30_000_000     # about 30M training tokens
EPOCH_FLOOR = 20_000_000       # under this many unique training tokens the stage runs 2 epochs
SHARD_TOKENS = 1 << 24
FILE_MAX = 8 * 10 ** 9         # largest file fetched: Dolci gpt-120b/data.parquet, 5,378,812,577 B (2026-10-21)
make_hub = None                # None: `base.HubClient`; the tests set a fake

np = pa = pc = pq = chat = Tokenizer = None  # imported after the environment is set


def canon(obj):
    """The hashed bodies' serialisation: sorted keys, no spaces, UTF-8 text as it is (not `base.canon_json`)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def blake(text, person):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8, person=person).digest(), "big")


def bump(counts, key):
    counts[key] = counts.get(key, 0) + 1


# ---- The generator-terms rule ------------------------------------------------------------------------------
def admit_source(src):
    """Refuse a source whose licence or generator breaks the generator-terms rule; the reason is named."""
    lic = src.get("licence")
    if lic not in DATA_LICENCES:
        raise Stop("refused", "licence-not-permissive",
                   f"{src['name']}: dataset licence {lic!r} is not on DATA_LICENCES")
    gen, col = src.get("generator"), src.get("generator_column")
    if gen is None and not col:
        raise Stop("refused", "generator-unknown", f"{src['name']}: names no generator and no generator column")
    if gen is not None:
        admit_generator(gen, src["name"])


def admit_generator(gen, where):
    if gen not in GENERATORS:
        raise Stop("refused", "generator-not-allowlisted",
                   f"{where}: generator {gen!r} is not on the allowlist (Llama, OpenAI API, Anthropic and Gemma "
                   f"1-3 outputs are excluded)")
    if gen != "human" and GENERATORS[gen] not in GENERATOR_LICENCES:
        raise Stop("refused", "generator-licence", f"{where}: generator {gen!r} is under {GENERATORS[gen]!r}")


def row_generator_ok(gen):
    return isinstance(gen, str) and gen in GENERATORS and (gen == "human" or GENERATORS[gen] in GENERATOR_LICENCES)


# ---- Environment -------------------------------------------------------------------------------------------
def check_root(out):
    """The output root: outside the repository's folder and never iCloud-synced."""
    clone = base.repo_root()
    if clone and base.under(out, clone):
        raise Stop("refused", "inside-clone", "the output root lies inside the repository")
    home = os.path.expanduser("~")
    for bad in ("Library/Mobile Documents", "Library/CloudStorage"):
        if base.under(out, os.path.join(home, bad)):
            raise Stop("refused", "icloud-path", f"the output root is under ~/{bad}")


def import_libs(mode):
    global np, pa, pc, pq, chat, Tokenizer
    import numpy
    from akeratos.data import chat as _chat
    np, chat = numpy, _chat
    if mode in ("collect", "prepare", "verify"):
        import pyarrow
        import pyarrow.compute
        import pyarrow.parquet
        from tokenizers import Tokenizer as _T
        pa, pc, pq, Tokenizer = pyarrow, pyarrow.compute, pyarrow.parquet, _T


# ---- The Hub (check and fetch only) ------------------------------------------------------------------------
def repos():
    """Every (repository, type, pin, source) the script reads: the sources, then the tokenizer."""
    out = [(s["repo"], "dataset", s["revision"], s) for s in SOURCES]
    return out + [(base.TOKENIZER_REPO, "model", base.TOKENIZER_REV, None)]


def raw_key(repo):
    return repo.replace("/", "--")


def wanted(src, listing):
    files = [e for e in listing if e.get("type") == "file"]
    if src is None:
        files = [e for e in files if e["path"] in TOKENIZER_FILES]
        if len(files) != len(TOKENIZER_FILES):
            raise Stop("config", "missing", f"{base.TOKENIZER_REPO}: the listing lacks one of {TOKENIZER_FILES}")
        return sorted(files, key=lambda e: e["path"])
    pat = re.compile(src["files"])
    files = [e for e in files if pat.fullmatch(e["path"])]
    if not files:
        raise Stop("config", "no-files", f"{src['name']}: no file in the listing matches {src['files']!r}")
    return sorted(files, key=lambda e: e["path"])


def plan(hub, confirmed=None):
    """Ask the Hub for every repository at its commit; a source is refused before any Hub call, and a file over
    FILE_MAX or with no hash to check it by before any download."""
    for s in SOURCES:
        admit_source(s)
    result, listings = [], {}
    for repo, rtype, pin, src in repos():
        main = base.retry(lambda: hub.info(repo, rtype, "main"), f"{repo} main")
        rev = pin
        if confirmed is not None:
            rev = confirmed.get(repo)
            if rev is None:
                raise Stop("config", "pins-not-confirmed", f"--confirm-pins lacks a 40-hex commit for {repo}")
            if pin is not None and rev != pin:
                raise Stop("config", "pins-not-confirmed", f"{repo}: confirmed {rev}, the script pins {pin}")
        at = rev or main["sha"]
        info = base.retry(lambda: hub.info(repo, rtype, at), f"{repo} info")
        if info["gated"] or info["private"] or info.get("disabled"):
            raise Stop("gated", "gated", f"{repo}: gated {info['gated']!r}, private {info['private']!r}")
        if (repo, at) not in listings:
            listings[repo, at] = base.retry(lambda: hub.tree(repo, rtype, at, recursive=True), f"{repo} listing")
            for e in listings[repo, at]:
                if base.unsafe(e.get("path")):
                    raise Stop("integrity", "unsafe-path", f"{repo}: {e.get('path')!r} is not a safe path")
        files = wanted(src, listings[repo, at])
        for e in files:
            if e["size"] > FILE_MAX:
                raise Stop("integrity", "too-large", f"{repo} {e['path']}: listing says {e['size']:,} bytes, "
                           f"over FILE_MAX {FILE_MAX:,}")
            if base.upstream(e)[0] is None:
                raise Stop("integrity", "no-upstream-hash", f"{repo} {e['path']}: the listing gives no hash to check")
        result.append({"repo": repo, "type": rtype, "pin": pin, "rev": at, "main": main["sha"], "info": info,
                       "files": files, "source": src})
    return result


def expected_licence(p):
    return p["source"]["licence"] if p["source"] else TOKENIZER_LICENCE


def licence_check(p, accepted):
    """A missing or unexpected licence tag stops the fetch unless `--accept-licence REPO=TAG` names it."""
    expect, got = expected_licence(p), p["info"]["license"]
    if got == expect:
        return None
    if got is not None and accepted.get(p["repo"]) == str(got):
        return {"expected": expect, "found": got, "accepted_by": "--accept-licence"}
    raise Stop("gated", "unexpected-licence", f"{p['repo']}: licence tag {got!r}, expected {expect!r}"
               + ("" if got is None else f" (--accept-licence {p['repo']}={got} overrides and is recorded)"))


def check_mode(args, found, drift):
    hub = (make_hub or base.HubClient)()
    lines, pins, total = [], [], 0
    for p in plan(hub):
        src = p["source"]
        state = "pinned" if p["pin"] else "UNPINNED (live main shown; confirm it)"
        lines.append(f"{p['repo']}: {state} {p['rev']}  live main {p['main']}")
        i = p["info"]
        tag = "ok" if i["license"] == expected_licence(p) else f"UNEXPECTED, expected {expected_licence(p)!r}"
        lines.append(f"  licence {i['license']!r} ({tag}), gated {i['gated']!r}, private {i['private']!r}")
        if src:
            gen = src["generator"] or f"per row: {src['generator_column']}"
            lines.append(f"  generator {gen}, set {src['set']}")
        for e in p["files"]:
            sec = e.get("security")
            flag = "unscanned" if sec is None else ("" if sec.get("safe") is True else f"FLAGGED {sec.get('status')!r}")
            lines.append(f"  fetch {e['path']}  {e['size']:,} B  {base.upstream(e)[0]}  {flag}".rstrip())
            total += e["size"]
        pins.append(f"{p['repo']}={p['rev']}")
    _, short = base.disk_table([("raw files, text set and store (three times the files)", os.path.abspath(args.out),
                                 3 * total)])
    lines.append(f"versions: {found}{' (drift: ' + str(drift) + ')' if drift else ''}")
    lines.append("fetch needs: --confirm-pins " + " ".join(pins))
    base.summary(lines)
    return EXIT["refused"] if short else 0


def fetch_mode(args, found, drift):
    names = sorted({r[0] for r in repos()})
    confirmed = mix.parse_pairs(args.confirm_pins, "--confirm-pins", names, base.check_revision)
    accepted = mix.parse_pairs(args.accept_licence, "--accept-licence", names)
    allow = set(args.allow_unsafe_file or [])
    out = os.path.abspath(args.out)
    hub = (make_hub or base.HubClient)()
    plans = plan(hub, confirmed)
    for p in plans:
        p["licence_override"] = licence_check(p, accepted)
        base.security_check({p["repo"]: p["files"]}, allow)
    raw = os.path.join(out, "raw")
    empty_cache = os.path.join(raw, ".hf-cache-empty")
    os.makedirs(empty_cache, exist_ok=True)
    report = []
    for p in plans:
        rawdir = os.path.join(raw, raw_key(p["repo"]), p["rev"])
        os.makedirs(rawdir, exist_ok=True)
        fd = base.lock(os.path.join(rawdir, ".lock"))
        try:
            records = []
            for e in p["files"]:
                path = os.path.join(rawdir, e["path"])
                if not os.path.exists(path):
                    path = base.retry(lambda: hub.download(p["repo"], p["type"], p["rev"], e["path"], rawdir,
                                                           empty_cache), e["path"])
                if os.listdir(empty_cache):
                    raise Stop("integrity", "cache-written", "the library wrote into the empty cache_dir")
                digest = base.verify_download(path, rawdir, e)
                records.append({"path": e["path"], "sha256": digest, "size": e["size"], "blob_id": e["blob_id"],
                                "lfs_sha256": (e.get("lfs") or {}).get("sha256"), "security": e.get("security"),
                                "security_override": e["path"] in allow})
                report.append(f"  {p['repo']} {e['path']}  {e['size']:,} B  sha256 {digest}")
            src = p["source"]
            rec = {"repo_id": p["repo"], "repo_type": p["type"], "revision": p["rev"], "pins_confirmed": True,
                   "main_commit_at_fetch": p["main"], "info": p["info"], "files": records,
                   "licence_expected": expected_licence(p), "licence_override": p["licence_override"],
                   "generator": src["generator"] if src else None,
                   "generator_column": src["generator_column"] if src else None, "fetched_at": base.now(),
                   "endpoint": base.ENDPOINT, "token_sent": False, "versions": found, "env_drift": drift}
            base.write_file(os.path.join(rawdir, record_name(src)), json.dumps(rec, indent=1, sort_keys=True).encode())
        finally:
            os.close(fd)
    base.summary(["fetched:", *report])
    return 0


def record_name(src):
    """`fetch.json` for the tokenizer and a source alone in its repository; `fetch-<name>.json` for a source
    sharing its repository with another (the pool's folders share one revision folder)."""
    if src is None or sum(s["repo"] == src["repo"] for s in SOURCES) == 1:
        return "fetch.json"
    return f"fetch-{src['name']}.json"


# ---- collect: offline, the text set -------------------------------------------------------------------------
def load_fetch(out, repo, src=None):
    top = os.path.join(out, "raw", raw_key(repo))
    revs = sorted(d for d in os.listdir(top) if base.REV.fullmatch(d)) if os.path.isdir(top) else []
    if len(revs) != 1:
        raise Stop("unavailable", "not-fetched", f"{repo}: expected one fetched revision under {top}, found {revs}")
    rawdir = os.path.join(top, revs[0])
    path = os.path.join(rawdir, record_name(src))
    if not os.path.exists(path):
        raise Stop("unavailable", "not-fetched", f"{repo}: no {record_name(src)} under {rawdir}")
    with open(path, "rb") as f:
        rec = json.load(f)
    for r in rec["files"]:
        p = os.path.join(rawdir, r["path"])
        base.check_dataless(p)
        if os.path.islink(p):
            raise Stop("integrity", "linked-file", f"{repo} {r['path']} is a symlink")
        if os.path.getsize(p) != r["size"] or base.sha256_path(p) != r["sha256"]:
            raise Stop("integrity", "hash-mismatch", f"{repo} {r['path']} changed since fetch")
    return rawdir, rec


def load_tokenizer(out):
    rawdir, rec = load_fetch(out, base.TOKENIZER_REPO)
    if rec["revision"] != base.TOKENIZER_REV:
        raise Stop("config", "bad-revision", f"the tokenizer was fetched at {rec['revision']}, not the store's pin")
    tok = Tokenizer.from_file(os.path.join(rawdir, "tokenizer.json"))
    named = (tok.id_to_token(0), tok.id_to_token(chat.IM_START), tok.id_to_token(chat.IM_END))
    if named != ("<|endoftext|>", "<|im_start|>", "<|im_end|>") or tok.get_vocab_size() != VOCAB:
        raise Stop("config", "tokenizer-ids", f"ids 0-2 are {named} and the vocabulary {tok.get_vocab_size()}; "
                   f"the chat format wants <|endoftext|>, <|im_start|>, <|im_end|> and {VOCAB}")
    sha = next(r["sha256"] for r in rec["files"] if r["path"] == "tokenizer.json")
    return (lambda text: tok.encode(text, add_special_tokens=False).ids), sha


def column(table, name, where):
    if name not in table.column_names:
        raise Stop("integrity", "schema", f"{where}: no column {name!r} (has {table.column_names})")
    return table.column(name).to_pylist()


def oasst2_paths(rows, drops):
    """OASST2's English top-ranked paths: one conversation per tree, from its root prompt, taking at each step
    the best-ranked child (rank 0 first, ranked before unranked, then message id), ending on an assistant turn.
    Deleted, synthetic, non-English, failed-review and unexported messages are left out."""
    ok = {}
    for r in rows:
        if r.get("deleted") or r.get("synthetic") or r.get("lang") != "en" or r.get("review_result") is False \
                or (r.get("tree_state") or "ready_for_export") != "ready_for_export" or not r.get("text"):
            bump(drops, "oasst2_message_filtered")
            continue
        ok[r["message_id"]] = r
    kids = {}
    for r in ok.values():
        kids.setdefault(r.get("parent_id"), []).append(r)
    convs = []
    for root in sorted(kids.get(None, []), key=lambda r: r["message_id"]):
        if root["role"] != "prompter":
            continue
        path, node = [root], root
        while True:
            want = "assistant" if node["role"] == "prompter" else "prompter"
            nxt = [k for k in kids.get(node["message_id"], []) if k["role"] == want]
            if not nxt:
                break
            node = min(nxt, key=lambda k: (k.get("rank") is None, k.get("rank") or 0, k["message_id"]))
            path.append(node)
        if path[-1]["role"] != "assistant":
            path = path[:-1]
        if len(path) < 2:
            bump(drops, "oasst2_no_answer")
            continue
        msgs = [{"role": "user" if m["role"] == "prompter" else "assistant", "content": m["text"]} for m in path]
        convs.append((path[-1]["message_id"], msgs, "human"))
    return convs


ROLE_MAP = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant"}
KINDS = {"messages": ("messages", "role", "content"), "sharegpt": ("conversations", "from", "value")}


def turns_of(raw, key_role, key_text):
    msgs = []
    for m in raw or []:
        role = ROLE_MAP.get(m.get(key_role))
        if role is None:
            return None  # a system turn or an unknown role: the row is dropped, never edited
        msgs.append({"role": role, "content": m.get(key_text)})
    return msgs


def source_conversations(src, rawdir, rec, drops):
    tables = [pq.read_table(os.path.join(rawdir, f["path"])) for f in rec["files"]]
    if src["kind"] == "oasst2":
        cols = ("message_id", "parent_id", "text", "role", "lang", "deleted", "rank", "synthetic")
        rows = []
        for t in tables:
            data = {c: column(t, c, src["name"]) for c in cols}
            for opt in ("review_result", "tree_state"):
                if opt in t.column_names:
                    data[opt] = t.column(opt).to_pylist()
            rows += [dict(zip(data, vals, strict=True)) for vals in zip(*data.values(), strict=True)]
        return oasst2_paths(rows, drops)
    col, key_role, key_text = KINDS[src["kind"]]
    idcol = src.get("id_column")
    convs = []
    for ti, t in enumerate(tables):
        msgs = column(t, col, src["name"])
        gens = column(t, src["generator_column"], src["name"]) if src["generator_column"] \
            else [src["generator"]] * len(msgs)
        ids = column(t, idcol, src["name"]) if idcol else [f"{ti}-{i}" for i in range(len(msgs))]
        for rid, raw, gen in zip(ids, msgs, gens, strict=True):
            if not row_generator_ok(gen):
                bump(drops, f"{src['name']}_generator_off_list")
                continue
            m = turns_of(raw, key_role, key_text)
            if m is None:
                bump(drops, f"{src['name']}_role")
                continue
            convs.append((str(rid), m, gen))
    return convs


POOL_COLUMNS = ("custom_id", "dataset", "prompt", "response", "model")


def pool_turns(prompt, response):
    """A pool row as one exchange: (messages, None), or (None, the drop reason). A string prompt is one user turn;
    a list is read as {role, content} turns and must hold exactly one user turn, since an earlier assistant turn
    in a WildChat prompt is ChatGPT's, which the generator-terms rule excludes. The response is the assistant
    turn."""
    if isinstance(prompt, str):
        msgs = [{"role": "user", "content": prompt}]
    elif isinstance(prompt, list):
        msgs = turns_of(prompt, "role", "content")
        if msgs is not None and len(msgs) > 1 and all(m["role"] in ("user", "assistant") for m in msgs):
            return None, "prompt_multi_turn"
    else:
        return None, "shape"
    if not msgs or msgs[-1]["role"] != "user" or not isinstance(response, str) \
            or not all(isinstance(m["content"], str) for m in msgs):
        return None, "shape"
    return [*msgs, {"role": "assistant", "content": response}], None


def pool_tables(src, rawdir, rec, drops):
    """One pool source's rows on the prompt-origin rule, as Arrow tables of (custom_id, prompt, response). A row
    whose `model` is not the file's own is an integrity stop: the file is not the generator the source names. The
    rows stay columnar, so collect holds the kept text once, not as Python objects."""
    allow, out = pa.array(sorted(set(src["datasets"])), type=pa.string()), []
    for f in rec["files"]:
        path = os.path.join(rawdir, f["path"])
        names = pq.read_schema(path).names
        if missing := [c for c in POOL_COLUMNS if c not in names]:
            raise Stop("integrity", "schema", f"{src['name']}: no column {missing[0]!r} (has {names})")
        t = pq.read_table(path, columns=list(POOL_COLUMNS))
        same = pc.fill_null(pc.equal(t.column("model"), pa.scalar(src["model_value"], pa.string())), False)
        bad = pc.index(same, False).as_py()
        if bad != -1:
            raise Stop("integrity", "pool-model-mismatch", f"{src['name']} {f['path']} row {bad}: model "
                       f"{t.column('model')[bad].as_py()!r}, expected {src['model_value']!r}")
        keep = pc.fill_null(pc.is_in(t.column("dataset"), value_set=allow), False)
        kept = pc.sum(keep.cast(pa.int64())).as_py() or 0
        drops[f"{src['name']}_prompt_not_human"] = drops.get(f"{src['name']}_prompt_not_human", 0) + t.num_rows - kept
        out.append(t.filter(keep).select(["custom_id", "prompt", "response"]).combine_chunks())
    return out


def pool_rows(src, rawdir, rec, drops):
    """(table, row, custom_id, messages) for each kept row of one pool source; a row of another shape is counted."""
    for t in pool_tables(src, rawdir, rec, drops):
        row = 0
        for batch in t.to_batches(max_chunksize=1 << 16):
            for cid, prompt, resp in zip(*(batch.column(c).to_pylist() for c in ("custom_id", "prompt", "response")),
                                         strict=True):
                msgs, why = pool_turns(prompt, resp)
                if msgs is None:
                    bump(drops, f"{src['name']}_{why}")
                else:
                    yield t, row, str(cid), msgs
                row += 1


def screened(text):
    """The first screen category a text matches, or None: "sexual_minor" when a sexual term and a minor term both
    appear, else the first SCREEN category."""
    if SCREEN_RE["sexual"].search(text) and MINOR_RE.search(text):
        return "sexual_minor"
    return next((c for c, pat in SCREEN_RE.items() if pat.search(text)), None)


def prefix_key(prompt):
    return " ".join(prompt.lower().split())[:PREFIX_CHARS]


def keep_pool(group, encode, seen, drops, full, take):
    """One answer per prompt across a pool's sources (the same prompts, one model each). Prompts, keyed by their
    normalised user turns, are visited in a seeded order until `full()`. A prompt the screen matches, or whose
    prefix already has PREFIX_CAP kept prompts, is dropped; otherwise its answers are tried in a seeded order and
    the first that is not a refusal and that `keep_one` keeps goes to `take`. A pool fills only the train top-up.
    Only a row's place is held per prompt; its text is read back from the table when the prompt is visited."""
    tag = raw_key(group[0][0]["repo"])
    by_prompt, prefixes = {}, {}
    for src, rawdir, rec in group:
        for t, row, cid, msgs in pool_rows(src, rawdir, rec, drops):
            by_prompt.setdefault(norm_key(msgs[:-1]), []).append((src, rec, cid, t, row))
    keys = sorted(by_prompt, key=lambda k: blake(k, ORDER_PERSON))
    for n, k in enumerate(keys):
        if full():
            drops[f"{tag}_prompts_over_target"] = len(keys) - n
            return
        answers = sorted(by_prompt.pop(k), key=lambda a: blake(f"{k}/{a[0]['name']}:{a[2]}", POOL_PERSON))
        rows = [t.slice(row, 1).to_pylist()[0] for _, _, _, t, row in answers]
        prompt = pool_turns(rows[0]["prompt"], rows[0]["response"])[0][0]["content"]
        if cat := screened(prompt):
            bump(drops, f"{tag}_prompt_screened_{cat}")
            continue
        pre = prefix_key(prompt)
        if prefixes.get(pre, 0) >= PREFIX_CAP:
            bump(drops, f"{tag}_prompt_prefix_over_cap")
            continue
        for (src, rec, cid, _, _), r in zip(answers, rows, strict=True):
            msgs, _ = pool_turns(r["prompt"], r["response"])
            if REFUSAL_RE.match(msgs[-1]["content"]):
                bump(drops, f"{src['name']}_refusal")
                continue
            if cat := screened(msgs[-1]["content"]):
                bump(drops, f"{src['name']}_answer_screened_{cat}")
                continue
            it = keep_one(src, rec, cid, msgs, src["generator"], encode, seen, drops)
            if it is not None:
                prefixes[pre] = prefixes.get(pre, 0) + 1
                take(it, True)
                break
        else:
            bump(drops, f"{tag}_prompt_no_answer_kept")


def norm_key(msgs):
    return hashlib.sha256(canon([[m["role"], " ".join(m["content"].lower().split())] for m in msgs])).hexdigest()


def source_record(src, rec):
    return {"name": src["name"], "repo": src["repo"], "revision": rec["revision"], "licence": src["licence"],
            "licence_found": rec["info"]["license"], "licence_override": rec["licence_override"],
            "generator": src["generator"], "generator_column": src["generator_column"], "set": src["set"],
            "files": [{k: f[k] for k in ("path", "sha256", "size", "security_override")} for f in rec["files"]]} \
        | {k: (list(src[k]) if k == "datasets" else src[k]) for k in ("model_value", "datasets") if k in src}


def keep_one(src, rec, rid, msgs, gen, encode, seen, drops):
    """One conversation rendered, cut, checked against `answer_max` and deduplicated; None when it is dropped."""
    try:
        r = chat.render(msgs, encode)
    except chat.ChatDropError as e:
        bump(drops, f"{src['name']}_{e.reason}")
        return None
    msgs = msgs[: chat.turn_count(r.ids)]
    cap = src["answer_max"]
    if cap is not None and any(len(encode(m["content"])) >= cap for m in msgs if m["role"] == "assistant"):
        bump(drops, f"{src['name']}_answer_too_long")
        return None
    k = norm_key(msgs)
    if k in seen:
        bump(drops, f"{src['name']}_duplicate")
        return None
    seen.add(k)
    return {"id": f"{src['name']}:{rid}", "source": src["name"], "repo": src["repo"], "revision": rec["revision"],
            "licence": src["licence"], "generator": gen, "messages": msgs, "cut": r.cut, "_tokens": len(r.ids),
            "_set": src["set"]}


def keep_source(src, rawdir, rec, encode, seen, drops):
    kept = []
    for rid, msgs, gen in source_conversations(src, rawdir, rec, drops):
        it = keep_one(src, rec, rid, msgs, gen, encode, seen, drops)
        if it is not None:
            kept.append(it)
    if src["kind"] != "oasst2":
        kept.sort(key=lambda it: blake(it["id"], ORDER_PERSON))  # a seeded, stable order for the top-up
    return kept


def collect_mode(args, found, drift):
    out = os.path.abspath(args.out)
    encode, tok_sha = load_tokenizer(out)
    drops, seen, sources, chosen, pools, train_tokens = {}, set(), [], [], {}, 0

    def take(it, top_up):
        nonlocal train_tokens
        if top_up and train_tokens >= args.target_tokens:
            bump(drops, f"{it['source']}_over_target")
            return
        if it["_set"] == "train":
            train_tokens += it["_tokens"]
        chosen.append(it)

    for src in SOURCES:
        admit_source(src)
        rawdir, rec = load_fetch(out, src["repo"], src)
        if rec.get("generator") != src["generator"] or rec.get("licence_expected") != src["licence"]:
            raise Stop("integrity", "source-changed", f"{src['name']}: fetched under other terms than the script names")
        sources.append(source_record(src, rec))
        if src["kind"] == "pool":
            if src["set"] != "train":
                raise Stop("config", "pool-set", f"{src['name']}: a pool fills the train top-up only")
            pools.setdefault(src["repo"], []).append((src, rawdir, rec))
            continue
        for it in keep_source(src, rawdir, rec, encode, seen, drops):
            take(it, it["_set"] == "train" and src["kind"] != "oasst2")
    for group in pools.values():
        keep_pool(group, encode, seen, drops, lambda: train_tokens >= args.target_tokens, take)
    for it in chosen:
        s = it.pop("_set")
        it.pop("_tokens")
        it["set"] = "heldout" if s == "train" and blake(it["id"], HELDOUT_PERSON) < HELDOUT_LIMIT else s
    chosen.sort(key=lambda it: it["id"])
    body = b"".join(canon(it) + b"\n" for it in chosen)
    fp = hashlib.sha256(canon({"format": FORMAT_VERSION, "sources": sources, "tokenizer_sha256": tok_sha,
                               "target_tokens": args.target_tokens, "max_doc_tokens": chat.MAX_DOC_TOKENS})
                        + body).hexdigest()
    folder = os.path.join(out, "sft-text", fp[:16])
    os.makedirs(folder, exist_ok=True)
    base.write_file(os.path.join(folder, "conversations.jsonl"), body)
    counts = {s: sum(it["set"] == s for it in chosen) for s in SPLITS}
    manifest = {"schema": SCHEMA_TEXT, "fingerprint": fp, "created_at": base.now(), "sources": sources,
                "tokenizer": {"repo": base.TOKENIZER_REPO, "revision": base.TOKENIZER_REV, "sha256": tok_sha},
                "conversations_sha256": hashlib.sha256(body).hexdigest(), "conversations": counts,
                "train_tokens_before_heldout": train_tokens, "target_tokens": args.target_tokens, "drops": drops,
                "rule": {"generators": GENERATORS, "data_licences": sorted(DATA_LICENCES),
                         "pool_screen": {"screen": SCREEN, "minor": MINOR, "refusal": REFUSAL, "prefix_chars": PREFIX_CHARS,
                                         "prefix_cap": PREFIX_CAP}},
                "versions": found, "env_drift": drift}
    base.write_file(os.path.join(folder, "manifest.json"), json.dumps(manifest, indent=1, sort_keys=True).encode())
    print(f"text set {fp[:16]} at {folder}: {counts}, {train_tokens:,} train tokens before the held-out split; "
          f"drops {drops}", flush=True)
    return 0


# ---- prepare: offline, the token store ----------------------------------------------------------------------
def read_text(folder):
    with open(os.path.join(folder, "manifest.json"), "rb") as f:
        man = json.load(f)
    path = os.path.join(folder, "conversations.jsonl")
    if man.get("schema") != SCHEMA_TEXT or base.sha256_path(path) != man["conversations_sha256"]:
        raise Stop("integrity", "text-changed", f"{path} does not match its manifest")
    with open(path, "rb") as f:
        return man, [json.loads(line) for line in f]


def read_decontam(path, man):
    with open(path, "rb") as f:
        d = json.load(f)
    if d.get("schema") != SCHEMA_DECONTAM or d.get("conversations_sha256") != man["conversations_sha256"]:
        raise Stop("integrity", "decontam-mismatch", f"{path} was not made from this text set")
    return set(d["drop"]), base.sha256_path(path)


class Writer:
    """One split's shards: `.bin` uint16 ids, `.idx` uint64 offsets, `.mask` uint8, one byte per token."""

    def __init__(self, folder):
        self.folder, self.shard, self.ids, self.mask, self.starts = folder, 0, [], [], [0]
        self.names, self.tokens, self.docs, self.sums = [], [], [], {}
        os.makedirs(folder, exist_ok=True)

    def add(self, ids, mask):
        if self.starts[-1] + len(ids) > SHARD_TOKENS and self.ids:
            self.flush()
        self.ids.append(ids)
        self.mask.append(mask)
        self.starts.append(self.starts[-1] + len(ids))

    def flush(self):
        if not self.ids:
            return
        name = f"{self.shard:06d}"
        files = {".bin": np.concatenate(self.ids).astype("<u2").tobytes(),
                 ".idx": np.asarray(self.starts, dtype="<u8").tobytes(),
                 ".mask": np.concatenate(self.mask).astype(np.uint8).tobytes()}
        for ext, data in files.items():
            base.write_file(os.path.join(self.folder, name + ext), data)
            self.sums[name + ext] = hashlib.sha256(data).hexdigest()
        self.names.append(name + ".bin")
        self.tokens.append(self.starts[-1])
        self.docs.append(len(self.ids))
        self.shard += 1
        self.ids, self.mask, self.starts = [], [], [0]


def split_manifest(w, docs, stats):
    return {"schema": SCHEMA_STORE, "dtype": "uint16", "eos": 0, "sep_position": "start", "vocab": VOCAB,
            "shards": w.names, "tokens": w.tokens, "documents": w.docs, "sha256": dict(sorted(w.sums.items())),
            "documents_sha256": hashlib.sha256(docs).hexdigest(),
            "chat": {"format": chat.FORMAT, "im_start": chat.IM_START, "im_end": chat.IM_END,
                     "mask": chat.MASK_DTYPE, "max_doc_tokens": chat.MAX_DOC_TOKENS},
            "allow_reserved": [chat.IM_START, chat.IM_END], "stats": stats}


def prepare_mode(args, found, drift):
    out = os.path.abspath(args.out)
    man, convs = read_text(os.path.abspath(args.text))
    drop, decontam = set(), "off"
    if args.decontam:
        drop, dsha = read_decontam(args.decontam, man)
        decontam = {"file_sha256": dsha, "dropped": 0}
    encode, tok_sha = load_tokenizer(out)
    if tok_sha != man["tokenizer"]["sha256"]:
        raise Stop("integrity", "tokenizer-changed", "the tokenizer differs from the one collect used")
    head = chat.headers(encode)
    fp = hashlib.sha256(canon({"text": man["fingerprint"], "decontam": decontam, "format": chat.FORMAT,
                               "shard_tokens": SHARD_TOKENS})).hexdigest()
    store = os.path.join(out, f"sft-{fp[:16]}")
    if os.path.exists(store):
        raise Stop("refused", "store-exists", f"{store} exists; verify it, or move it aside to rebuild")
    tmp = store + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    splits = {s: Writer(os.path.join(tmp, s)) for s in SPLITS}
    per_doc = {s: [] for s in SPLITS}
    stats = {s: {"documents": 0, "tokens": 0, "target_tokens": 0, "by_source": {}} for s in SPLITS}
    for c in convs:
        if c["id"] in drop:
            decontam["dropped"] += 1
            continue
        r = chat.render(c["messages"], encode)
        if chat.turn_count(r.ids) != len(c["messages"]):
            raise Stop("integrity", "render-changed", f"{c['id']} no longer renders whole")
        chat.check_document(r.ids, r.mask, head)
        splits[c["set"]].add(r.ids, r.mask)
        per_doc[c["set"]].append({k: c[k] for k in ("id", "source", "repo", "revision", "licence", "generator")}
                                 | {"tokens": len(r.ids), "cut": c["cut"]})
        st = stats[c["set"]]
        st["documents"] += 1
        st["tokens"] += len(r.ids)
        st["target_tokens"] += int(r.mask.sum())
        st["by_source"][c["source"]] = st["by_source"].get(c["source"], 0) + len(r.ids)
    sums = {}
    for name, w in splits.items():
        w.flush()
        docs = b"".join(canon(d) + b"\n" for d in per_doc[name])
        base.write_file(os.path.join(w.folder, "documents.jsonl"), docs)
        m = split_manifest(w, docs, stats[name])
        base.write_file(os.path.join(w.folder, "manifest.json"), json.dumps(m, indent=1, sort_keys=True).encode())
        for f in sorted(os.listdir(w.folder)):
            sums[f"{name}/{f}"] = base.sha256_path(os.path.join(w.folder, f))
    train = stats["train"]["tokens"]
    top = {"schema": SCHEMA_STORE, "fingerprint": fp, "created_at": base.now(), "text": man["fingerprint"],
           "sources": man["sources"], "tokenizer": man["tokenizer"], "decontam": decontam,
           "epochs": 2 if train < EPOCH_FLOOR else 1, "stats": stats, "versions": found, "env_drift": drift}
    base.write_file(os.path.join(tmp, "manifest.json"), json.dumps(top, indent=1, sort_keys=True).encode())
    sums["manifest.json"] = base.sha256_path(os.path.join(tmp, "manifest.json"))
    base.write_file(os.path.join(tmp, "SHA256SUMS"), "".join(f"{v}  {k}\n" for k, v in sorted(sums.items())).encode())
    os.replace(tmp, store)
    dropped = "off" if decontam == "off" else f"{decontam['dropped']} dropped"
    print(f"store {fp[:16]} at {store}: train {train:,} tokens ({stats['train']['documents']:,} documents), "
          f"heldout {stats['heldout']['tokens']:,}, safety {stats['safety']['tokens']:,}; epochs {top['epochs']}; "
          f"decontam {dropped}; manifest.json sha256 {sums['manifest.json']}", flush=True)
    return 0


# ---- verify -------------------------------------------------------------------------------------------------
PROVENANCE = ("id", "source", "repo", "revision", "licence", "generator")


def verify_split(store, name, head):
    bad = []
    folder = os.path.join(store, name)
    with open(os.path.join(folder, "manifest.json"), "rb") as f:
        if not json.load(f)["shards"]:  # an empty split, such as `safety` before its sources are chosen
            with open(os.path.join(folder, "documents.jsonl"), "rb") as g:
                return [f"{name}: no shards but provenance lines"] if g.read() else []
    try:
        split = chat.MaskedSplit(folder, VOCAB)
    except Exception as e:  # noqa: BLE001 - a broken split is reported, not raised
        return [f"{name}: {e}"]
    with open(os.path.join(folder, "documents.jsonl"), "rb") as f:
        docs = [json.loads(line) for line in f]
    if len(docs) != len(split.lengths):
        return [f"{name}: {len(docs)} provenance lines for {len(split.lengths)} documents"]
    for i, d in enumerate(docs):
        missing = [k for k in PROVENANCE if not d.get(k)]
        if missing or d["licence"] not in DATA_LICENCES or not row_generator_ok(d["generator"]):
            bad.append(f"{name} {i}: provenance {missing or 'off the generator-terms rule'} for {d.get('id')}")
        ids = split.read(i, chat.MAX_DOC_TOKENS + 1)
        try:
            chat.check_document(ids, chat.read_mask(split, i, chat.MAX_DOC_TOKENS + 1), head)
        except Exception as e:  # noqa: BLE001 - every broken document is reported, not just the first
            bad.append(f"{name} {i}: {e}")
        if int(d.get("tokens", -1)) != len(ids):
            bad.append(f"{name} {i}: {len(ids)} tokens, provenance says {d.get('tokens')}")
    return bad


def verify_store(store, head):
    sums_path = os.path.join(store, "SHA256SUMS")
    if not os.path.exists(sums_path):
        print(f"incomplete: {sums_path} is missing", flush=True)
        return 1
    with open(sums_path) as f:
        listed = {rel: want for want, rel in (line.rstrip("\n").split("  ", 1) for line in f if line.strip())}
    bad = [f"hash: {rel}" for rel, want in sorted(listed.items())
           if not os.path.exists(os.path.join(store, rel)) or base.sha256_path(os.path.join(store, rel)) != want]
    if not bad:
        for name in SPLITS:
            bad += verify_split(store, name, head)
    if bad:
        print("\n".join(bad[:200]), flush=True)
        return 1
    with open(os.path.join(store, "manifest.json"), "rb") as f:
        top = json.load(f)
    print(f"verified {top['fingerprint'][:16]}: {len(listed)} files; every document and provenance line checks; "
          f"manifest.json sha256 {listed['manifest.json']}", flush=True)
    return 0


def parse(argv):
    ap = argparse.ArgumentParser(prog="prepare_chat.py", description="The chat store's preparation")
    ap.add_argument("mode", choices=("check", "fetch", "collect", "prepare", "verify"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--confirm-pins", nargs="+", metavar="REPO=SHA")
    ap.add_argument("--accept-licence", action="append", metavar="REPO=TAG")
    ap.add_argument("--allow-unsafe-file", action="append")
    ap.add_argument("--allow-env-drift", action="store_true")
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    ap.add_argument("--text")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--decontam")
    g.add_argument("--no-decontam", action="store_true")
    ap.add_argument("--store")
    a = ap.parse_args(argv)
    if a.mode == "verify" and not a.store:
        ap.error("verify needs --store")
    if a.mode == "fetch" and not a.confirm_pins:
        ap.error("fetch needs --confirm-pins, as check printed it")
    if a.mode == "prepare":
        if not a.text:
            ap.error("prepare needs --text ROOT/sft-text/<fingerprint16>")
        if not (a.decontam or a.no_decontam):
            ap.error("prepare needs --decontam FILE, or --no-decontam")
    return a


def main(argv=None):
    args = parse(argv)
    out = os.path.abspath(args.out)
    try:
        if args.mode in ("check", "fetch"):
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
        else:
            os.environ["HF_HUB_OFFLINE"] = "1"
        base.check_paths((out, os.path.join(out, "raw")))
        base.check_env(args.mode)
        found, drift = base.check_versions(args.mode, args.allow_env_drift)
        import_libs(args.mode)
        if args.mode == "verify":
            encode, _ = load_tokenizer(out)
            return verify_store(os.path.abspath(args.store), chat.headers(encode))
        check_root(out)
        modes = {"check": check_mode, "fetch": fetch_mode, "collect": collect_mode, "prepare": prepare_mode}
        return modes[args.mode](args, found, drift)
    except Stop as s:
        say(f"stopped: {s.reason} (exit {s.code}): {s.detail}")
        return s.code


if __name__ == "__main__":
    sys.exit(main())
