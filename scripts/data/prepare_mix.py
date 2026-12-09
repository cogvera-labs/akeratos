"""Prepare the mid-training mix's four extra components as store splits, on a machine that can reach the Hub.

It reuses `prepare_store.py`'s Hub layer, retries, download checks and durable writes, as `prepare_evals.py`
does, and runs in the environment `requirements.txt` locks. It has four modes, each run from the repository
root as `python -I -B scripts/data/prepare_mix.py MODE ...`:

  check --out ROOT: prints each repository's live commit, gating, licence tag, scan flags and the files it
    will read; writes nothing.
  fetch --out ROOT --confirm-pins PIN=SHA ...: downloads each pin's files and dataset card at its confirmed
    commit into ROOT/raw/, checking each file's size and hash against the listing.
  prepare --out ROOT --store STORE --confirm-pins PIN=SHA ...: offline, re-hashes the fetched files, keeps the
    rows the licence rules allow, renders them, tokenises them with STORE's own tokenizer and writes each
    component to ROOT/<component>-<fingerprint16>/: `train/` (a store split), `fingerprint.json`,
    `manifest.json` and `SHA256SUMS`. The same inputs give the same bytes.
  verify --out ROOT: re-hashes every component folder and re-reads every split.

The components:
  stories: Project Gutenberg (Common Pile's filtered copy), the first data file by name; English,
    public-domain rows; Gutenberg's own header and footer cut; books cut into documents.
  textbooks: LibreTexts, PressBooks and OER Commons (Common Pile); rows under CC0, CC BY or public domain
    only; pages cut into documents.
  maths: AQuA-RAT's raw train split as worked problems, and arithmetic with its working that this script
    writes from a fixed seed. The arithmetic rows hold no natural-language text, only digits, operators and
    lm-eval's `Question:` and `Answer:`: text an agent writes counts as model output, which the data rule
    bars from training data.
  questions: QASC's and Cosmos QA's train splits as "Question: ... Answer: ...".

It refuses by default: a licence tag other than the expected one, a gated repository, a file in a listing
outside the pin's allowlist, a size or hash that differs, a schema field it does not know. A text the store's
tokenizer cannot hold byte for byte is dropped and counted (`unencodable`): SmolLM2's alphabet lacks six
control characters, which a few scanned books carry. It never runs
downloaded code, unpickles anything, sends a Hugging Face token, or uses `datasets`, `transformers` or MLX.
ROOT must not be a data store's root: `~/mf-mix` is the suggested one.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # under `python -I` the script's own directory is not on sys.path

import prepare_store as base

Stop, say, EXIT = base.Stop, base.say, base.EXIT

FORMAT = "metalforge.mix-component/v1"
MAX_DOC_TOKENS = 2000          # the packer reads only a row's worth of a document; pieces stay under it
MIN_PIECE_TOKENS = 64          # a book's or page's last piece under this is dropped
ARITH_TOKENS = 13_000_000      # the arithmetic generator writes problems until this many tokens
ARITH_SEED = 20261125
SHARD_TOKENS = 1 << 27
DATA_MAX = {".gz": 1 << 30, ".parquet": 64 << 20}
README_MAX = 1 << 20
LINE_MAX = 64 << 20            # one JSON line, decompressed
BATCH_ROWS = 1024
GUTENBERG_FILES = 1            # the first data file by name: about 570 MB, over twice the stories share's pool
BATCH_BYTES = 8 << 20          # text bytes encoded in one call
SCRIPT_SHA256 = None           # None: this file's SHA-256, which the fingerprint binds; a test may set it
make_hub = None                # None: `base.HubClient`; the tests' entry sets a fake

COMPONENTS = ("stories", "textbooks", "maths", "questions")
README, GITATTR = r"README\.md", r"\.gitattributes"
PARQUET = r"(train|test|validation)-[0-9]{5}-of-[0-9]{5}\.parquet"
# pin name: (repository, branch whose commit is confirmed, the files its listing may hold)
PINS = {
    "gutenberg": ("common-pile/project_gutenberg_filtered", "main",
                  (README, GITATTR, r"project_gutenberg-dolma-[0-9]{4}\.json\.gz")),
    "libretexts": ("common-pile/libretexts_filtered", "main", (README, GITATTR, r"libretexts-[0-9]{4}\.json\.gz")),
    "pressbooks": ("common-pile/pressbooks_filtered", "main", (README, GITATTR, r"pressbooks-[0-9]{4}\.json\.gz")),
    "oercommons": ("common-pile/oercommons_filtered", "main", (README, GITATTR, r"oercommons-[0-9]{4}\.json\.gz")),
    "aqua_rat": ("deepmind/aqua_rat", "main", (README, GITATTR, r"(raw|tokenized)/" + PARQUET)),
    "qasc": ("allenai/qasc", "main", (README, GITATTR, r"data/" + PARQUET)),
    "cosmos_qa": ("allenai/cosmos_qa", "main", (README, GITATTR, r"cosmos_qa\.py")),
    "cosmos_qa-parquet": ("allenai/cosmos_qa", "refs/convert/parquet",
                          (GITATTR, r"default/(train|test|validation)/[0-9]{4}\.parquet")),
}
# The licence tag each card carries (None: the card has no tag; Common Pile's cards carry none, and their
# rows carry a licence each). Cosmos QA's data comes from its parquet branch, which holds no card.
LICENCE = {"gutenberg": None, "libretexts": None, "pressbooks": None, "oercommons": None,
           "aqua_rat": "apache-2.0", "qasc": "cc-by-4.0", "cosmos_qa": "cc-by-4.0"}
# source: component, data pin, card pin, file pattern, how many files (first by name; None: the one), reader
SOURCES = {
    "gutenberg": ("stories", "gutenberg", "gutenberg", r"project_gutenberg-dolma-[0-9]{4}\.json\.gz",
                  GUTENBERG_FILES, "books"),
    "libretexts": ("textbooks", "libretexts", "libretexts", r"libretexts-[0-9]{4}\.json\.gz", None, "pages"),
    "pressbooks": ("textbooks", "pressbooks", "pressbooks", r"pressbooks-[0-9]{4}\.json\.gz", None, "pages"),
    "oercommons": ("textbooks", "oercommons", "oercommons", r"oercommons-[0-9]{4}\.json\.gz", None, "pages"),
    "aqua_rat": ("maths", "aqua_rat", "aqua_rat", r"raw/train-[0-9]{5}-of-[0-9]{5}\.parquet", None, "aqua"),
    "qasc": ("questions", "qasc", "qasc", r"data/train-[0-9]{5}-of-[0-9]{5}\.parquet", None, "qasc"),
    "cosmos_qa": ("questions", "cosmos_qa-parquet", "cosmos_qa", r"default/train/[0-9]{4}\.parquet", None, "cosmos"),
}
PILE_KEYS = {"added", "created", "id", "metadata", "source", "text"}
PILE_META = {"author", "book_url", "institution", "language", "license", "provenance", "subject", "title", "url"}
COLUMNS = {  # every column the schema may hold, and those a row needs
    "aqua": ({"question", "options", "rationale", "correct"}, {"question", "options", "rationale", "correct"}),
    "qasc": ({"id", "question", "choices", "answerKey", "fact1", "fact2", "combinedfact", "formatted_question"},
             {"question", "choices", "answerKey", "fact1", "fact2"}),
    "cosmos": ({"id", "context", "question", "answer0", "answer1", "answer2", "answer3", "label"},
               {"context", "question", "answer0", "answer1", "answer2", "answer3", "label"}),
}
KEEP = {"books": {"public-domain"}, "pages": {"cc0", "cc-by", "public-domain"}}
COMPONENT_DIR = re.compile(r"(" + "|".join(COMPONENTS) + r")-[0-9a-f]{16}")
np = None


# ---- Pins, licences, the root ------------------------------------------------------------------------------
def parse_pairs(pairs, what, names, check=None):
    out = {}
    for p in pairs or []:
        t, sep, v = p.partition("=")
        if not sep or t not in names or t in out:
            raise Stop("config", "bad-option", f"{what}: {p!r} is not a name=value pair for a new name of {names}")
        if check is not None:
            check(v, f"{what} {t}")
        out[t] = v
    return out


def pins_of(args):
    """Each pin's confirmed commit, from `--confirm-pins pin=<40-hex>`, one per pin.

    The script holds no pin: `check` prints each repository's live commit, and `fetch` and `prepare` take each
    one back here; `survey` refuses a commit the Hub does not resolve to exactly.
    """
    pins = parse_pairs(args.confirm_pins, "--confirm-pins", sorted(PINS), base.check_revision)
    if sorted(pins) != sorted(PINS):
        raise Stop("config", "pins-not-confirmed", f"--confirm-pins needs one pin=SHA for each of {sorted(PINS)}, "
                   f"as check printed them")
    return pins


def licence_ok(pin, tag, accepted):
    """The card's tag (a string, a list, or None) is the expected one, or the one `--accept-licence pin=<tag>`
    accepts (`none` for a card with no tag). A pin without a card of its own has nothing to check."""
    if pin not in LICENCE:
        return True
    want = "none" if LICENCE[pin] is None else LICENCE[pin]
    tags = ["none" if t is None else str(t) for t in (tag if isinstance(tag, list) else [tag])]
    return tags == [want] or accepted.get(pin) in tags


def check_root(out):
    """The output root: outside the clone, never iCloud-synced, new or holding only components and raw/."""
    clone = base.repo_root()
    if clone and base.under(out, clone):
        raise Stop("refused", "inside-clone", "the output root lies inside the repository")
    home = os.path.expanduser("~")
    for bad in ("Library/Mobile Documents", "Library/CloudStorage"):
        if base.under(out, os.path.join(home, bad)):
            raise Stop("refused", "icloud-path", f"the output root is under ~/{bad}")
    if os.path.isdir(out):
        for e in os.scandir(out):
            if e.name == ".DS_Store" and e.is_file(follow_symlinks=False):
                continue
            if not (e.name == "raw" or COMPONENT_DIR.fullmatch(e.name)) or e.is_symlink() or not e.is_dir():
                raise Stop("refused", "root-not-empty", f"the output root holds {e.name!r}: it must be new or hold "
                           f"only components and raw/ (a data store's root is refused)")


# ---- The Hub ---------------------------------------------------------------------------------------------
def pick(name, pattern, take, listing):
    """The source's data files: the one match when `take` is None, else the first `take` by name."""
    hit = sorted((e for e in listing if e.get("type") == "file" and re.fullmatch(pattern, e["path"])),
                 key=lambda e: e["path"])
    if (take is None and len(hit) != 1) or len(hit) < (take or 1):
        raise Stop("config", "layout", f"{name}: {pattern} matches {[e['path'] for e in hit]}, wanted {take}")
    return hit[:take or 1]


def survey(hub, rev_of, accepted, attempts, strict):
    """Each pin's info, listing and files to fetch; refuses before any download.

    A file outside the pin's allowlist, or a source whose files do not match, stops fetch at once; check
    (`strict` off) collects them, prints the rest and stops as a configuration error with every miss."""
    plan, misses = {}, []
    for pin, (repo, _, allow) in sorted(PINS.items()):
        rev = rev_of(pin)
        info = base.retry(lambda: hub.info(repo, "dataset", rev), f"{repo} info", attempts)
        if strict and info["sha"] != rev:
            raise Stop("config", "pin-mismatch", f"{pin}: the Hub resolves {rev} to {info['sha']}")
        if info["gated"] is not False or info["private"] is not False or info.get("disabled"):
            raise Stop("gated", "gated", f"{repo}: gated {info['gated']!r}, private {info['private']!r}")
        listing = base.retry(lambda: hub.tree(repo, "dataset", info["sha"], recursive=True),
                             f"{repo} listing", attempts)
        for e in listing:
            if base.unsafe(e.get("path")):
                raise Stop("integrity", "unsafe-path", f"{repo}: {e.get('path')!r} is not a safe path")
        try:
            off = sorted(e["path"] for e in listing if e.get("type") == "file"
                         and not any(re.fullmatch(a, e["path"]) for a in allow))
            if off:
                raise Stop("integrity", "off-allowlist", f"{pin}: files outside the allowlist: {off}")
            data = {s: pick(s, spec[3], spec[4], listing) for s, spec in sorted(SOURCES.items()) if spec[1] == pin}
        except Stop as e:
            if strict:
                raise
            misses.append(e.detail)
            continue
        card = next((e for e in listing if e.get("type") == "file" and e["path"] == "README.md"), None)
        if pin in LICENCE and card is None:
            raise Stop("config", "layout", f"{pin}: no README.md, so no card to take the licence from")
        fetch = [e for s in sorted(data) for e in data[s]] + ([card] if card else [])
        for e in fetch:
            cap = README_MAX if e is card else DATA_MAX[os.path.splitext(e["path"])[1]]
            if e["size"] > cap:
                raise Stop("integrity", "over-size-cap", f"{pin}: {e['path']} is {e['size']} bytes > {cap}")
            if base.upstream(e)[0] is None or (e is not card and not e.get("lfs")):
                raise Stop("integrity", "no-upstream-hash", f"{pin}: {e['path']} has no hash to check")
        py = sorted(e["path"] for e in listing if e.get("type") == "file" and e["path"].endswith(".py"))
        plan[pin] = {"info": info, "fetch": fetch, "data": {s: [e["path"] for e in es] for s, es in data.items()},
                     "card": card, "py": py, "licence_ok": licence_ok(pin, info["license"], accepted)}
    return plan, misses


def check_mode(args):
    hub = (make_hub or base.HubClient)()
    accepted = parse_pairs(args.accept_licence, "--accept-licence", sorted(LICENCE))
    plan, misses = survey(hub, lambda p: PINS[p][1], accepted, {}, strict=False)
    out, code, total = [], 0, 0
    for pin, p in plan.items():
        repo, branch, _ = PINS[pin]
        i = p["info"]
        out.append(f"{pin}: {repo} ({branch})  live {i['sha']}  (pass it as --confirm-pins {pin}={i['sha']})")
        lic = "" if p["licence_ok"] else f"  LICENCE MISMATCH: expected {LICENCE.get(pin)!r}"
        out.append(f"  gated {i['gated']!r}, private {i['private']!r}, licence {i['license']!r}{lic}")
        for e in p["fetch"]:
            sec = e.get("security")
            flag = "unscanned" if sec is None else ("" if sec.get("safe") is True else f"FLAGGED {sec.get('status')!r}")
            out.append(f"  fetch {e['path']}  {e['size']:,} B  {base.upstream(e)[0]}  {flag}".rstrip())
            total += e["size"]
        if p["py"]:
            out.append(f"  *.py (recorded, never fetched): {p['py']}")
        if not p["licence_ok"]:
            code = EXIT["gated"]
    out.append(f"total to fetch: {total:,} B")
    out.extend(f"LAYOUT: {m}" for m in misses)
    base.summary(out)
    return EXIT["config"] if misses else code


def fetch_mode(args):
    pins = pins_of(args)
    accepted = parse_pairs(args.accept_licence, "--accept-licence", sorted(LICENCE))
    allow = set(args.allow_unsafe_file or [])
    out = os.path.abspath(args.out)
    hub = (make_hub or base.HubClient)()
    attempts = {}
    plan, _ = survey(hub, pins.__getitem__, accepted, attempts, strict=True)
    for pin, p in plan.items():
        if not p["licence_ok"]:
            raise Stop("gated", "licence", f"{pin}: licence tag {p['info']['license']!r}, expected "
                       f"{LICENCE[pin]!r} (--accept-licence {pin}=<tag> is for the person running the script)")
        base.security_check({pin: p["fetch"]}, allow)
    raw = os.path.join(out, "raw")
    empty = os.path.join(raw, ".hf-cache-empty")
    os.makedirs(empty, exist_ok=True)
    _, short = base.disk_table([("raw files", raw, sum(e["size"] for p in plan.values() for e in p["fetch"]))])
    if short:
        raise Stop("refused", "disk", "too little free space for the raw files")
    report = []
    for pin, p in plan.items():
        repo, rev = PINS[pin][0], pins[pin]
        rawdir = os.path.join(raw, f"mix-{pin}", rev)
        os.makedirs(rawdir, exist_ok=True)
        fd = base.lock(os.path.join(rawdir, ".lock"))
        try:
            records = []
            for e in p["fetch"]:
                path = base.retry(lambda: hub.download(repo, "dataset", rev, e["path"], rawdir, empty),
                                  e["path"], attempts)
                if os.listdir(empty):
                    raise Stop("integrity", "cache-written", "the library wrote into the empty cache_dir")
                digest = base.verify_download(path, rawdir, e)
                records.append({"path": e["path"], "size": e["size"], "sha256": digest, "blob_id": e.get("blob_id"),
                                "lfs_sha256": (e.get("lfs") or {}).get("sha256"), "security": e.get("security"),
                                "security_override": e["path"] in allow})
                report.append(f"  {pin}: {e['path']}  {e['size']:,} B  sha256 {digest}")
            rec = {"pin": pin, "repo_id": repo, "branch": PINS[pin][1], "revision": rev, "files": records,
                   "data": p["data"], "info": p["info"], "py": p["py"], "licence_tag": p["info"]["license"],
                   "licence_expected": LICENCE.get(pin, "no card at this pin"),
                   "licence_override": accepted.get(pin) if not licence_ok(pin, p["info"]["license"], {}) else None,
                   "endpoint": base.ENDPOINT, "token_sent": False, "fetched_at": base.now(), "fetched_by": "prepare_mix"}
            base.write_file(os.path.join(rawdir, "fetch.json"), json.dumps(rec, indent=1, sort_keys=True).encode())
        finally:
            os.close(fd)
    base.summary(["fetched the mix's files at their confirmed pins"] + report)
    return 0


# ---- Rows ------------------------------------------------------------------------------------------------
def licence_class(text):
    """A Common Pile row's `metadata.license` string, as one class; anything not recognised is `unknown`.

    The strings name the licence and its URL ("Creative Commons - Attribution - https://creativecommons.org/
    licenses/by/4.0/", "Public Domain"). The string is read as words split at anything but a letter or digit.
    A share-alike, non-commercial, no-derivatives or GFDL marker (the words `sa`, `nc`, `nd`, `gfdl` among
    them) wins over every other word, and CC BY needs "creative commons attribution", "cc by" or the
    licence's URL, so only a plain CC BY, CC0 or public-domain string is kept."""
    if not isinstance(text, str) or not text.strip():
        return "missing"
    s = text.lower()
    words = [w for w in re.split(r"[^a-z0-9]+", s) if w]
    joined = " ".join(words)
    for cls, word, marks in (("share-alike", "sa", ("sharealike", "share alike")),
                             ("non-commercial", "nc", ("noncommercial", "non commercial")),
                             ("no-derivatives", "nd", ("noderiv", "no deriv")),
                             ("gfdl", "gfdl", ("gnu free documentation", "gnu fdl"))):
        if word in words or any(m in joined for m in marks):
            return cls
    if "publicdomain/zero" in s or "cc0" in words or "cc zero" in joined:
        return "cc0"
    if "creativecommons.org/licenses/by/" in s or "creative commons attribution" in joined \
            or re.search(r"(^| )cc by( |$)", joined):
        return "cc-by"
    if "public domain" in joined or "publicdomain/mark" in s:
        return "public-domain"
    return "unknown"


def keep_pile(row, reader):
    """None when the row is kept, else the reason it is dropped."""
    md = row["metadata"]
    if reader == "books" and md.get("language") != "en":
        return "language"
    cls = licence_class(md.get("license"))
    return None if cls in KEEP[reader] else f"licence:{cls}"


def read_pile(path, name):
    """A Common Pile `.json.gz` file's rows, one JSON object a line; refuses a field it does not know."""
    with gzip.open(path, "rb") as f:
        while line := f.readline(LINE_MAX + 1):
            if len(line) > LINE_MAX:
                raise Stop("integrity", "line-too-long", f"{name}: a line over {LINE_MAX} bytes")
            if not line.strip():
                continue
            row = json.loads(line.decode("utf-8", errors="strict"))
            if not isinstance(row, dict) or not isinstance(row.get("metadata"), dict) or set(row) - PILE_KEYS \
                    or set(row["metadata"]) - PILE_META or "text" not in row:
                keys = sorted(row) if isinstance(row, dict) else type(row).__name__
                raise Stop("integrity", "schema", f"{name}: a row with fields {keys} (known: {sorted(PILE_KEYS)}, "
                           f"metadata {sorted(PILE_META)})")
            yield row


def read_parquet(path, name, reader):
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    known, need = COLUMNS[reader]
    cols = set(table.column_names)
    if cols - known or need - cols:
        raise Stop("integrity", "schema", f"{name}: columns {sorted(cols)}; known {sorted(known)}, "
                   f"needed {sorted(need)}")
    return table.to_pylist()


def strs(*vals):
    return all(isinstance(v, str) and v.strip() for v in vals)


def sentence(s):
    s = s.strip()
    s = s[:1].upper() + s[1:]
    return s if s.endswith((".", "!", "?")) else s + "."


# A reference to an option by its letter ("Answer is B", "The answer is E.", "ANSWER:B", "Ans. (D)",
# "Correct option: A", "Option B"): the rendered problem shows no options, so no letter may stay.
OPTION = (r"(?i:(?:the\s+)?(?:correct\s+)?(?:answer|ans|option|choice)s?\.?\s*(?:is|=|:|-)?\s*(?:option\s*)?)"
          r"[\(\[]?\s*[A-E]\s*[\)\]]?")
OPTION_LINE = re.compile(r"\s*" + OPTION.replace("[A-E]", "[A-Ea-e]") + r"\s*\.?\s*")
OPTION_REF = re.compile(r"\b" + OPTION + r"(?![A-Za-z])")


def render_aqua(row):
    """`Question: {question}\\nAnswer: {rationale}\\n#### {the correct option's text}`; (text, drop reason).

    A last line of the rationale that only names the option is cut; a row whose working still names an
    option by its letter is dropped."""
    q, opts, work, corr = row["question"], row["options"], row["rationale"], row["correct"]
    if not strs(q, work, corr) or not isinstance(opts, list):
        return None, "empty"
    hit = [o for o in opts if isinstance(o, str) and o.startswith(corr.strip() + ")")]
    if len(hit) != 1 or not hit[0][len(corr.strip()) + 1:].strip():
        return None, "no_answer"
    lines = work.strip().split("\n")
    while lines and OPTION_LINE.fullmatch(lines[-1]):
        lines.pop()
    work = "\n".join(lines).strip()
    if not work:
        return None, "empty"
    if OPTION_REF.search(work):
        return None, "option_letter"
    return f"Question: {q.strip()}\nAnswer: {work}\n#### {hit[0][len(corr.strip()) + 1:].strip()}", None


def render_qasc(row):
    """The two facts as two sentences, then `Question: ...\\nAnswer: {the correct choice's text}`."""
    q, ch, key, f1, f2 = row["question"], row["choices"], row["answerKey"], row["fact1"], row["fact2"]
    if not strs(q, key, f1, f2) or not isinstance(ch, dict):
        return None, "empty"
    pairs = list(zip(ch.get("label") or [], ch.get("text") or [], strict=False))
    hit = [t for lab, t in pairs if lab == key]
    if len(hit) != 1 or not strs(hit[0]):
        return None, "no_answer"
    return f"{sentence(f1)} {sentence(f2)}\nQuestion: {q.strip()}\nAnswer: {hit[0].strip()}", None


def render_cosmos(row):
    """The passage on its own lines, then `Question: ...\\nAnswer: {the labelled answer's text}`."""
    ctx, q, lab = row["context"], row["question"], row["label"]
    if not strs(ctx, q):
        return None, "empty"
    if not isinstance(lab, int) or isinstance(lab, bool) or not 0 <= lab <= 3 or not strs(row[f"answer{lab}"]):
        return None, "no_answer"
    if row[f"answer{lab}"].strip().rstrip(".").strip().lower() == "none of the above choices":
        return None, "no_answer"
    return f"{ctx.strip()}\nQuestion: {q.strip()}\nAnswer: {row[f'answer{lab}'].strip()}", None


RENDER = {"aqua": render_aqua, "qasc": render_qasc, "cosmos": render_cosmos}
START = re.compile(r"^[^\n]*\*\*\*\s*START OF[^\n]*\n?", re.I | re.M)
END = re.compile(r"^[^\n]*\*\*\*\s*END OF", re.I | re.M)


def strip_gutenberg(text):
    """The book without Project Gutenberg's header (through the "*** START OF" line) and its footer (from the
    "*** END OF" line), where the text still carries them."""
    m = START.search(text)
    if m:
        text = text[m.end():]
    m = END.search(text)
    if m:
        text = text[:m.start()]
    return text


def paragraphs(text):
    """The text in pieces that join back to it, each a paragraph with the blank lines after it."""
    parts = re.split(r"(\n[ \t\r]*\n\s*)", text)
    pieces = [a + b for a, b in zip(parts[0::2], parts[1::2] + [""], strict=True)]
    return [p for p in pieces if p]


def chunk(pieces, most=None, least=None):
    """Join consecutive pieces' ids into documents of at most `most` tokens. A piece that does not fit ends
    the document, unless the document would stay under `least` or the piece alone is over `most`: then the
    piece is cut at a token boundary to fill it. The last document is dropped when it is under `least` and
    there is more than one. Returns (documents, dropped tokens)."""
    most, least = most or MAX_DOC_TOKENS, least or MIN_PIECE_TOKENS
    docs, cur = [], []
    for p in pieces:
        p = p.tolist() if hasattr(p, "tolist") else list(p)
        if len(cur) + len(p) <= most:
            cur = cur + p
            continue
        if len(cur) < least or len(p) > most:
            take = most - len(cur)
            cur, p = cur + p[:take], p[take:]
        docs.append(cur)
        while len(p) > most:
            docs.append(p[:most])
            p = p[most:]
        cur = p
    if cur:
        docs.append(cur)
    dropped = 0
    if len(docs) > 1 and len(docs[-1]) < least:
        dropped = len(docs.pop())
    return docs, dropped


# ---- Arithmetic --------------------------------------------------------------------------------------------
# A problem is symbols only: digits, the operators + - × ÷ / %, `=`, `r` (a remainder) and a decimal point.
# Text an agent writes counts as model output, which the data rule bars, so no word is written here; the
# rows' only words are the worked-problem form's `Question:` and `Answer:`, lm-eval's.


def number(rng):
    n = rng.randint(1, 6)
    return rng.randint(10 ** (n - 1) if n > 1 else 0, 10 ** n - 1)


def places(x):
    """x's non-zero place values, largest first ([x] for 0)."""
    s = str(x)
    return [int(d) * 10 ** (len(s) - 1 - i) for i, d in enumerate(s) if d != "0"] or [x]


def addition(a, b):
    a, b = max(a, b), min(a, b)  # the smaller number's places are added to the larger
    pb = places(b)
    if len(pb) == 1:
        return f"{a} + {b}", [f"{a} + {b} = {a + b}"], str(a + b)
    steps, acc = [f"{a} + {' + '.join(map(str, pb))}"], a
    for i, p in enumerate(pb[:-1]):
        acc += p
        steps.append(" + ".join([str(acc)] + [str(q) for q in pb[i + 1:]]))
    return f"{a} + {b}", [f"{a} + {b} = " + " = ".join(steps + [str(a + b)])], str(a + b)


def subtraction(a, b):
    a, b = max(a, b), min(a, b)
    pb = places(b)
    if len(pb) == 1:
        return f"{a} - {b}", [f"{a} - {b} = {a - b}"], str(a - b)
    steps, acc = [f"{a} - {' - '.join(map(str, pb))}"], a
    for i, p in enumerate(pb[:-1]):
        acc -= p
        steps.append(" - ".join([str(acc)] + [str(q) for q in pb[i + 1:]]))
    return f"{a} - {b}", [f"{a} - {b} = " + " = ".join(steps + [str(a - b)])], str(a - b)


def multiplication(a, b):
    a, b = max(a, b), min(a, b)
    pb = places(b)
    if len(pb) == 1:
        return f"{a} × {b}", [f"{a} × {b} = {a * b}"], str(a * b)
    split = " + ".join(f"{a} × {p}" for p in pb)
    partial = " + ".join(str(a * p) for p in pb)
    return f"{a} × {b}", [f"{a} × {b} = {split} = {partial} = {a * b}"], str(a * b)


def division(a, b):
    a, b = max(a, b), max(min(a, b), 1)
    q, r = divmod(a, b)
    return f"{a} ÷ {b}", [f"{a} ÷ {b} = {q} r {r}", f"{b} × {q} + {r} = {a}"], f"{q} r {r}"


def decimal(f):
    """An exact decimal for a non-negative fraction whose denominator divides 100."""
    whole, part = divmod(f.numerator * 100 // f.denominator, 100)
    return f"{whole}.{part:02d}".rstrip("0").rstrip(".")


def percentage(rng):
    p, n = rng.randint(1, 100), number(rng)
    v = decimal(Fraction(n * p, 100))
    return f"{p}% × {n}", [f"{p}% × {n} = {decimal(Fraction(p, 100))} × {n} = {v}"], v


def fraction_text(f):
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def fractions(rng):
    b, d = rng.randint(2, 12), rng.randint(2, 12)
    a, c = rng.randint(1, b - 1), rng.randint(1, d - 1)
    op = rng.choice(("+", "-", "×"))
    if op == "-" and Fraction(a, b) < Fraction(c, d):
        a, b, c, d = c, d, a, b
    if op == "×":
        num, den = a * c, b * d
        steps = [f"({a} × {c})/({b} × {d})", f"{num}/{den}"]
    else:
        den = b * d // math.gcd(b, d)
        x, y = a * (den // b), c * (den // d)
        num = x + y if op == "+" else x - y
        steps = [f"{x}/{den} {op} {y}/{den}", f"{num}/{den}"]
    v = Fraction(num, den)
    if steps[-1] != fraction_text(v):
        steps.append(fraction_text(v))
    q = f"{a}/{b} {op} {c}/{d}"
    return q, [f"{q} = " + " = ".join(steps)], fraction_text(v)


def arithmetic(seed):
    """Problems with their working, forever, from `seed`: (question, working lines, answer)."""
    rng = random.Random(seed)
    while True:
        kind = rng.choices(("add", "sub", "mul", "div", "pct", "frac"), (2, 2, 2, 2, 1, 1))[0]
        if kind == "pct":
            yield percentage(rng)
        elif kind == "frac":
            yield fractions(rng)
        else:
            fn = {"add": addition, "sub": subtraction, "mul": multiplication, "div": division}[kind]
            yield fn(number(rng), number(rng))


def worked(question, lines, answer):
    """The worked-problem form lm-eval's GSM8K task uses."""
    return f"Question: {question}\nAnswer: {chr(10).join(lines)}\n#### {answer}"


# ---- Writing a component -----------------------------------------------------------------------------------
class Writer:
    """One component's `train/` split, written shard by shard through the store script's durable writes."""

    def __init__(self, d, vocab):
        from layout import U16, U64
        self.u16, self.u64 = U16, U64
        self.train, self.vocab = os.path.join(d, "train"), vocab
        os.makedirs(self.train)
        self.recs, self.i = [], 0
        self.open()

    def open(self):
        self.bin = base.Out(os.path.join(self.train, f"{self.i:06d}.bin"))
        self.offs, self.tokens, self.max = [0], 0, 0

    def add(self, ids):
        doc = np.concatenate([np.zeros(1, self.u16), ids.astype(self.u16)])
        if self.tokens and self.tokens + len(doc) > SHARD_TOKENS:
            self.close()
            self.i += 1
            self.open()
        self.bin.write(doc.tobytes())
        self.tokens += len(doc)
        self.offs.append(self.tokens)
        self.max = max(self.max, int(doc.max()))

    def close(self):
        n = f"{self.i:06d}"
        idx = base.Out(os.path.join(self.train, n + ".idx"))
        idx.write(np.asarray(self.offs, self.u64).tobytes())
        base.commit([self.bin, idx])
        self.recs.append({"name": n + ".bin", "tokens": self.tokens, "documents": len(self.offs) - 1,
                          "max_id": self.max, "sha256_bin": self.bin.h.hexdigest(), "sha256_idx": idx.h.hexdigest()})

    def finish(self):
        from layout import FORMAT as SPLIT_FORMAT
        if self.tokens:
            self.close()
        else:
            self.bin.abort()
        if not self.recs:
            raise Stop("integrity", "empty-component", f"{self.train}: no document was kept")
        r = self.recs
        m = {"dtype": "uint16", "eos": 0, "vocab": self.vocab, "format": SPLIT_FORMAT, "split": "train",
             "sep_id": 0, "sep_position": "start", "reserved_ids": [1, 16], "shards": [x["name"] for x in r],
             "idx": [x["name"][:-4] + ".idx" for x in r], "tokens": [x["tokens"] for x in r],
             "documents": [x["documents"] for x in r], "max_id": [x["max_id"] for x in r],
             "sha256_bin": [x["sha256_bin"] for x in r], "sha256_idx": [x["sha256_idx"] for x in r]}
        base.write_file(os.path.join(self.train, "manifest.json"), base.canon_json(m))
        return m


class Encoder:
    """Tokenises texts with the store's tokenizer, checks them, and writes them into a `Writer`."""

    def __init__(self, tok, writer, stats):
        global np
        import numpy
        np = numpy
        from layout import content_ids
        self.tok, self.w, self.stats, self.content_ids = tok, writer, stats, content_ids
        self.tb = tok.token_bytes()
        self.batch, self.size = [], 0

    def put(self, source, text, pieces, cut):
        """Queue one text: `cut` texts (books, pages) become documents of at most MAX_DOC_TOKENS; any other
        text is one document, dropped when it is longer. A text whose tokens' bytes do not sum to its own is
        dropped whole as `unencodable`, so every stored document is its text byte for byte."""
        self.batch.append((source, text, pieces, cut))
        self.size += len(text)
        if len(self.batch) >= BATCH_ROWS or self.size >= BATCH_BYTES:
            self.flush()

    def flush(self):
        flat = [p for _, _, ps, _ in self.batch for p in ps]
        ids = iter(self.tok.encode(flat))
        for source, text, ps, cut in self.batch:
            enc = [next(ids) for _ in ps]
            s = self.stats[source]
            if sum(int(self.tb[e].sum()) for e in enc) != len(text.encode()):
                drop(s, "unencodable")  # the tokenizer encodes a character it does not know as nothing
                continue
            s["rows_kept"] += 1
            if cut:
                docs, dropped = chunk(enc)
                s["pieces_dropped"] += dropped > 0
                s["tokens_dropped"] += dropped
            else:
                docs = [enc[0]]
                if len(enc[0]) > MAX_DOC_TOKENS:
                    s["documents_dropped"]["too_long"] += 1
                    continue
            for d in docs:
                try:
                    a = self.content_ids(np.asarray(d, np.int64), self.tok.vocab)
                except ValueError:
                    s["documents_dropped"]["reserved_id"] += 1
                    continue
                self.w.add(a)
                s["documents"] += 1
                s["tokens"] += len(a) + 1
        self.batch, self.size = [], 0


def new_stats():
    return {"rows_read": 0, "rows_kept": 0, "drops": {}, "documents": 0, "tokens": 0, "pieces_dropped": 0,
            "tokens_dropped": 0, "documents_dropped": {"too_long": 0, "reserved_id": 0}}


def drop(s, why):
    s["drops"][why] = s["drops"].get(why, 0) + 1


def build(comp, d, tok, files, stats):
    """Write component `comp` into `d`; `files[source]` are its fetched files' paths, in order."""
    w = Writer(d, tok.vocab)
    enc = Encoder(tok, w, stats)
    for source, spec in sorted(SOURCES.items()):
        if spec[0] != comp:
            continue
        s, reader = stats[source], spec[5]
        for path, name in files[source]:
            rows = read_pile(path, name) if reader in KEEP else read_parquet(path, name, reader)
            for row in rows:
                s["rows_read"] += 1
                if reader in KEEP:
                    why = keep_pile(row, reader)
                    text = row["text"] if isinstance(row["text"], str) else ""
                    text = (strip_gutenberg(text) if reader == "books" else text).strip()
                    why = why or (None if text else "empty")
                else:
                    text, why = RENDER[reader](row)
                if not why:
                    try:
                        text.encode("utf-8")
                    except UnicodeEncodeError:  # a lone surrogate, which JSON allows
                        why = "encoding"
                if why:
                    drop(s, why)
                    continue
                enc.put(source, text, paragraphs(text) if reader in KEEP else [text], reader in KEEP)
    enc.flush()
    if comp == "maths":  # whole batches until the target: the same seed gives the same problems
        s = stats["arithmetic"]
        for q, lines, a in arithmetic(ARITH_SEED):
            if s["tokens"] >= ARITH_TOKENS:
                break
            s["rows_read"] += 1
            text = worked(q, lines, a)
            enc.put("arithmetic", text, [text], False)
        enc.flush()
    return w.finish()


def sums(d):
    names = []
    for dp, dns, fs in os.walk(d):
        dns.sort()
        names += [os.path.relpath(os.path.join(dp, f), d) for f in fs]
    return sorted(n for n in names if n != "SHA256SUMS")


def write_component(comp, out, tok, inputs, files, records):
    fp = hashlib.sha256(base.canon_json(inputs)).hexdigest()
    final = os.path.join(out, f"{comp}-{fp[:16]}")
    if os.path.isdir(final):
        if verify_component(final):
            raise Stop("integrity", "component-differs", f"{final} exists and does not verify; move it aside")
        return final, json.loads(open(os.path.join(final, "manifest.json"), "rb").read()), True
    tmp = os.path.join(out, "raw", f".{comp}-{fp[:16]}.tmp")  # under raw/, which the root check allows
    if os.path.exists(tmp):
        for dp, _, fs in os.walk(tmp, topdown=False):
            for f in fs:
                os.unlink(os.path.join(dp, f))
            os.rmdir(dp)
    os.makedirs(tmp)
    names = [s for s, spec in sorted(SOURCES.items()) if spec[0] == comp] + (["arithmetic"] if comp == "maths" else [])
    stats = {s: new_stats() for s in names}
    split = build(comp, tmp, tok, files, stats)
    manifest = {"schema": FORMAT, "component": comp, "fingerprint": fp, "inputs": inputs,
                "sources": {s: stats[s] | records.get(s, {}) for s in names},
                "totals": {"documents": sum(split["documents"]), "tokens": sum(split["tokens"])}}
    base.write_file(os.path.join(tmp, "fingerprint.json"), base.canon_json({"fingerprint": fp, "inputs": inputs}))
    base.write_file(os.path.join(tmp, "manifest.json"), base.canon_json(manifest))
    lines = "".join(f"{base.sha256_path(os.path.join(tmp, n))}  {n}\n" for n in sums(tmp))
    base.write_file(os.path.join(tmp, "SHA256SUMS"), lines.encode())
    os.replace(tmp, final)
    base.sync_dir(out)
    if verify_component(final):
        raise Stop("integrity", "verify", f"{final} does not verify after writing")
    return final, manifest, False


def load_fetched(out, pins):
    """Each pin's fetch record, after re-hashing every file it names."""
    recs = {}
    for pin in sorted(PINS):
        rawdir = os.path.join(out, "raw", f"mix-{pin}", pins[pin])
        try:
            with open(os.path.join(rawdir, "fetch.json"), "rb") as f:
                rec = json.loads(f.read())
        except OSError:
            raise Stop("refused", "not-fetched", f"{pin}: no fetch record at {pins[pin]}; run fetch first") from None
        if rec["revision"] != pins[pin] or rec["repo_id"] != PINS[pin][0]:
            raise Stop("integrity", "fetch-record", f"{pin}: its fetch record names {rec['repo_id']}@{rec['revision']}")
        if not (licence_ok(pin, rec["licence_tag"], {}) or rec["licence_override"]):
            raise Stop("gated", "licence", f"{pin}: licence tag {rec['licence_tag']!r} was never accepted")
        for r in rec["files"]:
            p = os.path.join(rawdir, r["path"])
            base.check_dataless(p)
            if os.path.islink(p) or os.path.getsize(p) != r["size"] or base.sha256_path(p) != r["sha256"]:
                raise Stop("integrity", "hash-mismatch", f"{pin}: {r['path']} differs from its fetch record")
        recs[pin] = (rawdir, rec)
    return recs


def prepare_mode(args):
    global np
    import numpy
    np = numpy
    from bpe import BPE, TokenizerError
    pins = pins_of(args)
    out = os.path.abspath(args.out)
    recs = load_fetched(out, pins)
    store = os.path.abspath(args.store)
    try:
        tok = BPE.from_store(store)
        tok.check(golden=False)
        with open(os.path.join(store, "fingerprint.json"), "rb") as f:
            sfp = json.loads(f.read())
    except (OSError, KeyError, ValueError, TokenizerError) as e:
        raise Stop("config", "store", f"{store}: not a data store whose tokenizer can be read: {e}") from None
    if sfp.get("vocab") != tok.vocab:
        raise Stop("integrity", "vocab", f"the tokenizer has {tok.vocab} ids, the store records {sfp.get('vocab')}")
    rules = {"max_doc_tokens": MAX_DOC_TOKENS, "min_piece_tokens": MIN_PIECE_TOKENS, "shard_tokens": SHARD_TOKENS}
    lines = []
    for comp in COMPONENTS:
        files, records, src_in = {}, {}, []
        for source, spec in sorted(SOURCES.items()):
            if spec[0] != comp:
                continue
            rawdir, rec = recs[spec[1]]
            card = recs[spec[2]][1]
            by = {r["path"]: r for r in rec["files"]}
            files[source] = [(os.path.join(rawdir, p), p) for p in rec["data"][source]]
            entry = {"repo": rec["repo_id"], "branch": rec["branch"], "revision": rec["revision"],
                     "files": [{k: by[p][k] for k in ("path", "size", "sha256")} for p in rec["data"][source]],
                     "card_revision": card["revision"],
                     "card_sha256": next((r["sha256"] for r in card["files"] if r["path"] == "README.md"), None),
                     "licence_tag": card["licence_tag"], "licence_override": card["licence_override"]}
            records[source] = entry
            src_in.append({"name": source} | entry)
        gen = {"arith_seed": ARITH_SEED, "arith_tokens": ARITH_TOKENS} if comp == "maths" else {}
        if gen:
            records["arithmetic"] = {"generator": "prepare_mix.arithmetic"} | gen
        inputs = {"format": FORMAT, "component": comp, "script_sha256": SCRIPT_SHA256 or base.sha256_path(__file__),
                  "sources": src_in, "tokenizer_sha256": tok.sha256,
                  "store_fingerprint": sfp.get("fingerprint"), "vocab": tok.vocab, "rules": rules | gen}
        final, m, old = write_component(comp, out, tok, inputs, files, records)
        per = ", ".join(f"{s} {v['tokens']:,}" for s, v in m["sources"].items())
        lines.append(f"{comp}: {m['totals']['documents']:,} documents, {m['totals']['tokens']:,} tokens ({per})"
                     f"{'  (already complete)' if old else ''}  at {final}")
    base.summary(lines)
    return 0


# ---- Verify ------------------------------------------------------------------------------------------------
def check_split(d, man):
    """The split's shards re-read: offsets, id 0 at each start only, no reserved id, ids below the vocabulary,
    no document over the limit, and the counts and hashes the manifest records."""
    from layout import FIRST_ID, U16, U64, check_idx
    sm = json.loads(open(os.path.join(d, "train", "manifest.json"), "rb").read())
    errs, toks, docs = [], 0, 0
    for k, name in enumerate(sm["shards"]):
        p = os.path.join(d, "train", name)
        b, idx = np.fromfile(p, U16), np.fromfile(p[:-4] + ".idx", U64)
        try:
            check_idx(idx, b.size, name)
        except ValueError as e:
            errs.append(str(e))
            continue
        starts = idx[:-1].astype(np.int64)
        if not np.array_equal(np.flatnonzero(b == 0), starts):
            errs.append(f"{name}: id 0 is not exactly at the document starts")
        if np.any((b > 0) & (b < FIRST_ID)) or int(b.max()) >= sm["vocab"]:
            errs.append(f"{name}: an id outside [{FIRST_ID}, {sm['vocab'] - 1}] inside a document")
        if np.any(np.diff(idx.astype(np.int64)) > MAX_DOC_TOKENS + 1):
            errs.append(f"{name}: a document over {MAX_DOC_TOKENS} tokens")
        got = (int(b.size), int(idx.size - 1), base.sha256_path(p), base.sha256_path(p[:-4] + ".idx"))
        want = (sm["tokens"][k], sm["documents"][k], sm["sha256_bin"][k], sm["sha256_idx"][k])
        if got != want:
            errs.append(f"{name}: tokens, documents or hashes differ from the split manifest")
        toks, docs = toks + got[0], docs + got[1]
    if (docs, toks) != (man["totals"]["documents"], man["totals"]["tokens"]):
        errs.append("the component manifest's totals differ from the split")
    if sum(s["tokens"] for s in man["sources"].values()) != toks:
        errs.append("the sources' tokens do not sum to the split's")
    return errs


def verify_component(d):
    """Every error found in component folder `d` (empty when it verifies)."""
    global np
    import numpy
    np = numpy
    try:
        lines = open(os.path.join(d, "SHA256SUMS")).read().splitlines()
        listed = dict(reversed(ln.split("  ", 1)) for ln in lines if ln)
        if sorted(listed) != sums(d):
            return [f"SHA256SUMS lists {sorted(listed)}, the folder holds {sums(d)}"]
        errs = [f"{n}: bytes differ from SHA256SUMS" for n, h in sorted(listed.items())
                if base.sha256_path(os.path.join(d, n)) != h]
        if errs:
            return errs
        fpj = json.loads(open(os.path.join(d, "fingerprint.json"), "rb").read())
        man = json.loads(open(os.path.join(d, "manifest.json"), "rb").read())
        fp = fpj["fingerprint"]
        if hashlib.sha256(base.canon_json(fpj["inputs"])).hexdigest() != fp or man["fingerprint"] != fp \
                or not os.path.basename(d).endswith("-" + fp[:16]) or man["inputs"] != fpj["inputs"]:
            return ["fingerprint.json, manifest.json and the folder's name disagree"]
        return check_split(d, man)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        return [f"unreadable: {type(e).__name__}: {e}"]


def verify_mode(out):
    found = sorted(e.name for e in os.scandir(out) if COMPONENT_DIR.fullmatch(e.name)) if os.path.isdir(out) else []
    if not found:
        say(f"mismatch: no component folder in {out}")
        return 1
    code = 0
    for name in found:
        errs = verify_component(os.path.join(out, name))
        print(f"{name}: {'ok' if not errs else 'MISMATCH'}")
        for e in errs:
            say(f"mismatch: {name}: {e}")
        code = code or (1 if errs else 0)
    return code


def parse(argv):
    ap = argparse.ArgumentParser(prog="prepare_mix.py", description="The mid-training mix's Mac preparation")
    ap.add_argument("mode", choices=("check", "fetch", "prepare", "verify"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--store")
    ap.add_argument("--confirm-pins", nargs="+", metavar="PIN=SHA")
    ap.add_argument("--accept-licence", action="append", metavar="PIN=TAG")
    ap.add_argument("--allow-unsafe-file", action="append")
    a = ap.parse_args(argv)
    if a.mode == "prepare" and not a.store:
        ap.error("prepare needs --store")
    return a


def main(argv=None):
    args = parse(argv)
    out = os.path.abspath(args.out)
    if args.mode == "verify":
        return verify_mode(out)
    try:
        if args.mode in ("check", "fetch"):
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
        else:
            os.environ["HF_HUB_OFFLINE"] = "1"
        base.check_paths((out, os.path.join(out, "raw")))
        base.check_env(args.mode)
        check_root(out)
        return {"check": check_mode, "fetch": fetch_mode, "prepare": prepare_mode}[args.mode](args)
    except Stop as s:
        say(f"stopped: {s.reason} (exit {s.code}): {s.detail}")
        return s.code


if __name__ == "__main__":
    sys.exit(main())
