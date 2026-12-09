"""Put on disk, at pins, what lm-evaluation-harness 0.4.13 reads for its stock tasks, so scoring runs offline.

It reuses `prepare_store.py`'s Hub layer, retries, download checks and durable writes. Each mode runs from the
repository root as `python -I -B scripts/data/prepare_harness.py MODE --out ROOT ...`:

  check: for each set, its live `main` commit, gating, licence tag, scan flags and the files with their bytes;
    for `punkt_tab`, the fixed URL, size and SHA-256 held here. Writes nothing.
  fetch --confirm-pins NAME=SHA ...: at each confirmed commit, every file a load of the set's configs reads (each
    split's data files, and the card, `.huggingface.yaml` or `dataset_infos.json` where the repository has
    them), each checked for size and for its LFS SHA-256 or git blob SHA-1, into ROOT/raw/<set>/<commit>/. And
    NLTK's `punkt_tab` zip from nltk_data commit `PUNKT_COMMIT`, checked against `PUNKT_SIZE` and `PUNKT_SHA256`
    (confirmed as `--confirm-pins punkt_tab=<that SHA-256>`), unpacked into ROOT/nltk_data/tokenizers/punkt_tab/.
  make: offline, in the environment that holds `datasets` 5.1.0 (the eval extra). From the fetched files it
    makes `datasets`' own prepared cache in ROOT/hf/datasets/, then loads each stock task's data the way the
    harness does (`load_dataset(path, name)`, both offline variables set) and checks that the rows, split names,
    column names and types equal the fetched files. It writes ROOT/hf/made.json.
  verify: offline, any environment: re-hashes every fetched and made file against the records, checks that each
    cache holds exactly one commit, and prints for each stock task the repository, commit and files read.

Why the prepared cache. Offline, `datasets` 5.1.0 never builds a dataset from a Hub snapshot:
`dataset_module_factory` raises on `_raise_if_offline_mode_is_enabled()` before it opens the Hub cache
(`datasets/load.py:1105`), and its fallback is `CachedDatasetModuleFactory` (`load.py:1170`, `:794-833`), which
uses the `cache` packaged builder (`datasets/packaged_modules/cache/cache.py`). That builder takes the newest
folder `<HF_DATASETS_CACHE>/<owner>___<name>/<config>/<version>/<hash>` (`cache.py:25-96`) and reads its
`dataset_info.json` and `<name>-<split>.arrow` files. Online, a Hub load writes that folder with the commit as
the hash (`load.py:1112`, `:707-709`). `make` writes the same folder with the pinned commit as the hash, and
`verify` refuses any prepared folder `made.json` does not name (any other hash, any folder of a `make` that
stopped), so the newest folder is always the pinned one.

`make` relies on these parts of `datasets` 5.1.0 that are not its documented interface, and refuses any
other version: from `datasets.load`, `DatasetModule`, `BuilderConfigsParameters`,
`create_builder_configs_from_metadata_configs`, `infer_module_for_data_files`, `import_main_class`,
`get_dataset_builder_class` and `_ALL_ALLOWED_EXTENSIONS` (it assembles the module as
`HubDatasetModuleFactory.get_module` does, over local files, `load.py:577-717`);
`datasets.data_files.get_data_patterns`, `sanitize_patterns` and `DataFilesDict`; from
`datasets.packaged_modules`, `_PACKAGED_DATASETS_MODULES`, `_MODULE_TO_EXTENSIONS`,
`_MODULE_TO_METADATA_EXTENSIONS` and `_MODULE_TO_METADATA_FILE_NAMES`; `datasets.utils.metadata.MetadataConfigs`;
and, on the builder, `repo_id`, `_build_cache_dir`, `_cache_dir` and `_output_dir`, set after construction
because the constructor refuses local data files for a `repo_id` (`builder.py:358-368`) and the namespace in
the folder name comes only from `repo_id` (`builder.py:639-640`). It also relies on the layout the cache
fallback reads, named above. Two differences from an online load: the module's format is inferred from the
chosen config's files, not the card's first config's; and an online load without a revision also merges
datasets-server's exported infos (`load.py:615-632`), which this never asks for.

Licences: each set's tag must be the table's, or the one `--accept-licence NAME=TAG` names (`none` for no tag);
fetch records the override. A non-commercial tag is refused even when accepted. A file the Hub's scan has not
marked safe needs `--allow-unsafe-file PATH`, recorded. `--sets` limits check and fetch.

It never runs downloaded code, unpickles anything or sends a Hugging Face token. ROOT is a folder of its own
(`~/mf-harness`): not a data store's root, not `~/mf-evals`. A scoring run then sets HF_HOME=ROOT/hf,
HF_DATASETS_CACHE=ROOT/hf/datasets, NLTK_DATA=ROOT/nltk_data, HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1.
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)  # under `python -I` neither is on sys.path

import prepare_store as base

Stop, say, EXIT = base.Stop, base.say, base.EXIT
FILE_MAX = 64 << 20          # a cap, not a size: each file is a few MB
CARD_MAX = 1 << 20
DATASETS = "5.1.0"
MAKING = ".making"           # in ROOT/hf while a make runs, and after one that stopped
PUNKT_COMMIT = "4f15a3d89eefe9748ec1c05be495d91289197155"
PUNKT_URL = f"https://raw.githubusercontent.com/nltk/nltk_data/{PUNKT_COMMIT}/packages/tokenizers/punkt_tab.zip"
PUNKT_SIZE = 4_319_076
PUNKT_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
PUNKT_UNZIPPED = 10_885_330  # NLTK's index, `unzipped_size`
make_hub = None              # None: `base.HubClient`; the tests' entry sets a fake
fetch_url = None             # None: `urllib`; the tests' entry sets a fake


def part(split, ext="parquet"):
    return rf"{split}-[0-9]{{5}}-of-[0-9]{{5}}\.{ext}"


# Each Hub set: repository, expected licence tag (None: the card has none, which the person running the script
# accepts by name), and for each config the harness loads (None: the default) each split's data files as
# patterns (FACT: research/harness-fetch.md, A and E, read on the Hub on 2026-11-27).
SETS = {
    "piqa": ("baber/piqa", None, {None: {s: rf"piqa_{s}\.parquet" for s in ("train", "validation", "test")}}),
    "ai2_arc": ("allenai/ai2_arc", "cc-by-sa-4.0",
                {c: {s: rf"{c}/{part(s)}" for s in ("train", "validation", "test")}
                 for c in ("ARC-Easy", "ARC-Challenge")}),
    "winogrande": ("allenai/winogrande", None,
                   {"winogrande_xl": {s: rf"winogrande_xl/{part(s)}" for s in ("train", "validation", "test")}}),
    "lambada_openai": ("EleutherAI/lambada_openai", "mit", {"default": {"test": r"default/test/[^/]+\.parquet"}}),
    "instruction_following_eval": ("wis-k/instruction-following-eval", "apache-2.0",
                                   {None: {"train": r"input_data\.jsonl"}}),
    "ifeval": ("google/IFEval", "apache-2.0", {None: {"train": r"ifeval_input_data\.jsonl"}}),
    "gsm8k": ("openai/gsm8k", "mit", {"main": {s: rf"main/{part(s)}" for s in ("train", "test")}}),
}
PUNKT = "punkt_tab"
NAMES = [*SETS, PUNKT]
# lm-eval 0.4.13's stock tasks (`dataset_path`, `dataset_name` in their YAMLs) and the set each reads.
TASKS = {"piqa": ("piqa", None), "arc_easy": ("ai2_arc", "ARC-Easy"), "arc_challenge": ("ai2_arc", "ARC-Challenge"),
         "winogrande": ("winogrande", "winogrande_xl"), "lambada_openai": ("lambada_openai", "default"),
         "leaderboard_ifeval": ("instruction_following_eval", None), "ifeval": ("ifeval", None),
         "gsm8k": ("gsm8k", "main")}
META = ("README.md", ".huggingface.yaml", "dataset_infos.json")  # root files a load reads where they exist
NON_COMMERCIAL = re.compile(r"(^|[-_ ])nc([-_ ]|$)|non-?commercial|research-only")


def parse_pairs(pairs, what, check=None):
    out = {}
    for p in pairs or []:
        n, sep, v = p.partition("=")
        if not sep or n not in NAMES or n in out:
            raise Stop("config", "bad-option", f"{what}: {p!r} is not a name=value pair for a new set of {NAMES}")
        if check is not None:
            check(n, v)
        out[n] = v
    return out


def chosen(args):
    names = args.sets or NAMES
    if any(n not in NAMES for n in names) or len(set(names)) != len(names):
        raise Stop("config", "bad-option", f"--sets {names}: each once, from {NAMES}")
    return [n for n in NAMES if n in names]


def check_pin(name, value):
    if name == PUNKT:
        if value != PUNKT_SHA256:
            raise Stop("config", "pin-mismatch", f"punkt_tab: {value!r} is not the SHA-256 this script holds")
    else:
        base.check_revision(value, f"--confirm-pins {name}")


def pins_of(args):
    pins = parse_pairs(args.confirm_pins, "--confirm-pins", check_pin)
    if sorted(pins) != sorted(chosen(args)):
        raise Stop("config", "pins-not-confirmed", f"--confirm-pins needs one name=value for each of "
                   f"{chosen(args)}, as check printed them")
    return pins


def non_commercial(tag):
    tags = tag if isinstance(tag, list) else [tag]
    return any(t is not None and NON_COMMERCIAL.search(str(t).lower()) for t in tags)


def licence_ok(expected, tag, accepted):
    """The tag (a string, a list or None) is the expected one, or the one accepted (`none`: no tag).

    An expected None is a set whose Hub card has no tag: it stops until `--accept-licence NAME=none`.
    """
    if non_commercial(tag) or non_commercial(accepted):
        return False
    tags = ["none" if t is None else str(t) for t in (tag if isinstance(tag, list) else [tag])]
    return (expected is not None and expected in tags) or accepted in tags


def pick(name, listing):
    """{config: {split: [entries]}} and the root metadata entries; every split must match a file."""
    _, _, configs = SETS[name]
    files = [e for e in listing if e.get("type") == "file"]
    out = {}
    for config, splits in configs.items():
        out[config] = {}
        for split, pat in splits.items():
            hit = sorted((e for e in files if re.fullmatch(pat, e["path"])), key=lambda e: e["path"])
            if not hit:
                raise Stop("config", "layout", f"{name}: no file matches {pat}; listing: "
                           f"{sorted(e['path'] for e in files)}")
            out[config][split] = hit
    meta = [e for e in files if e["path"] in META]
    return out, meta


def survey(hub, names, rev_of, accepted, attempts, strict):
    """Each Hub set's info, files and licence verdict; refuses before any download."""
    plan = {}
    for n in names:
        repo, expected, _ = SETS[n]
        rev = rev_of(n)
        info = base.retry(lambda: hub.info(repo, "dataset", rev), f"{repo} info", attempts)
        if strict and info["sha"] != rev:
            raise Stop("config", "pin-mismatch", f"{repo}: the Hub resolves {rev} to {info['sha']}")
        if info["gated"] is not False or info["private"] is not False or info["disabled"]:
            raise Stop("gated", "gated", f"{repo}: gated {info['gated']!r}, private {info['private']!r}")
        listing = base.retry(lambda: hub.tree(repo, "dataset", info["sha"], recursive=True),
                             f"{repo} listing", attempts)
        script = repo.split("/")[1] + ".py"
        for e in listing:
            if base.unsafe(e.get("path")):
                raise Stop("integrity", "unsafe-path", f"{repo}: {e.get('path')!r} is not a safe path")
            if e.get("path") == script:
                raise Stop("refused", "loading-script", f"{repo}: {script} is a loading script, which no load runs")
        configs, meta = pick(n, listing)
        entries = [e for s in configs.values() for es in s.values() for e in es] + meta
        for e in entries:
            cap = CARD_MAX if e in meta else FILE_MAX
            if e["size"] > cap:
                raise Stop("integrity", "over-size-cap", f"{repo}: {e['path']} is {e['size']} bytes > {cap}")
            if base.upstream(e)[0] is None:
                raise Stop("integrity", "no-upstream-hash", f"{repo}: {e['path']} has no hash to check")
        plan[n] = {"info": info, "configs": configs, "entries": entries,
                   "licence_ok": licence_ok(expected, info["license"], accepted.get(n))}
    return plan


def flag(e):
    sec = e.get("security")
    return "unscanned" if sec is None else ("" if sec.get("safe") is True else f"FLAGGED {sec.get('status')!r}")


def check_mode(args):
    names = chosen(args)
    accepted = parse_pairs(args.accept_licence, "--accept-licence")
    hub = (make_hub or base.HubClient)()
    hubs = [n for n in names if n != PUNKT]
    plan = survey(hub, hubs, lambda n: "main", accepted, {}, strict=False) if hubs else {}
    out, code = [], 0
    for n, p in plan.items():
        repo, expected, _ = SETS[n]
        i = p["info"]
        out.append(f"{n}: {repo}  live main {i['sha']}  (pass it as --confirm-pins {n}={i['sha']})")
        want = expected or "no tag, accepted by name"
        lic = "" if p["licence_ok"] else f"  LICENCE MISMATCH: expected {want!r}"
        lic += "  NON-COMMERCIAL: always refused" if non_commercial(i["license"]) else ""
        out.append(f"  gated {i['gated']!r}, private {i['private']!r}, licence {i['license']!r}{lic}")
        for e in p["entries"]:
            out.append(f"  fetch {e['path']}  {e['size']:,} B  {base.upstream(e)[0]}  {flag(e)}".rstrip())
        code = code if p["licence_ok"] else EXIT["gated"]
    if PUNKT in names:
        out.append(f"{PUNKT}: {PUNKT_URL}  {PUNKT_SIZE:,} B  sha256 {PUNKT_SHA256}  (pass it as --confirm-pins "
                   f"{PUNKT}={PUNKT_SHA256}; no licence stated: --accept-licence {PUNKT}=none)")
        code = code if accepted.get(PUNKT) == "none" else EXIT["gated"]
    base.summary(out)
    return code


def refuse_licences(plan, accepted):
    for n, p in plan.items():
        repo, expected, _ = SETS[n]
        tag = p["info"]["license"]
        if non_commercial(tag) or non_commercial(accepted.get(n)):
            raise Stop("gated", "licence", f"{repo}: licence tag {tag!r} is non-commercial, which no flag accepts")
        if not p["licence_ok"]:
            raise Stop("gated", "licence", f"{repo}: licence tag {tag!r}, expected "
                       f"{expected or 'no tag, accepted by name'!r} (--accept-licence {n}=<tag> is for the person "
                       f"running the script to decide)")


def record_of(e, digest, allow):
    return {"path": e["path"], "size": e["size"], "sha256": digest, "blob_id": e.get("blob_id"),
            "lfs_sha256": (e.get("lfs") or {}).get("sha256"), "security": e.get("security"),
            "security_override": e["path"] in allow}


def fetch_set(hub, out, n, p, rev, accepted, allow, attempts):
    repo, expected, _ = SETS[n]
    rawdir = os.path.join(out, "raw", n, rev)
    empty = os.path.join(out, "raw", ".hf-cache-empty")
    os.makedirs(rawdir, exist_ok=True)
    os.makedirs(empty, exist_ok=True)
    fd = base.lock(os.path.join(rawdir, ".lock"))
    try:
        records = []
        for e in p["entries"]:
            path = base.retry(lambda: hub.download(repo, "dataset", rev, e["path"], rawdir, empty), e["path"],
                              attempts)
            if os.listdir(empty):
                raise Stop("integrity", "cache-written", "the library wrote into the empty cache_dir")
            records.append(record_of(e, base.verify_download(path, rawdir, e), allow))
        tag = p["info"]["license"]
        rec = {"set": n, "repo_id": repo, "revision": rev, "files": records,
               "configs": {str(c): {s: [e["path"] for e in es] for s, es in sp.items()}
                           for c, sp in p["configs"].items()},
               "info": p["info"], "licence_tag": tag, "licence_expected": expected,
               "licence_override": None if licence_ok(expected, tag, None) else accepted.get(n),
               "endpoint": base.ENDPOINT, "token_sent": False, "fetched_at": base.now(),
               "fetched_by": "prepare_harness"}
        base.write_file(os.path.join(rawdir, "fetch.json"), json.dumps(rec, indent=1, sort_keys=True).encode())
    finally:
        os.close(fd)
    return [f"  {n}: {r['path']}  {r['size']:,} B  sha256 {r['sha256']}" for r in records]


def get_url(url, limit):
    """At most `limit` bytes of `url`, through `fetch_url` when a test sets one."""
    if fetch_url is not None:
        return fetch_url(url, limit)
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (a fixed https URL)
            return r.read(limit)
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise base.Transient(str(e)) from None


def safe_member(info, total):
    """Refuse a zip entry with an absolute path, a `..`, a link, or bytes past the index's stated size."""
    name = info.filename
    mode = info.external_attr >> 16
    if name.startswith("/") or "\\" in name or ".." in name.split("/") or re.match(r"[A-Za-z]:", name):
        raise Stop("integrity", "zip-path", f"punkt_tab.zip: entry {name!r} is not a safe relative path")
    if not name.startswith(PUNKT + "/"):
        raise Stop("integrity", "zip-path", f"punkt_tab.zip: entry {name!r} is outside {PUNKT}/")
    if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):  # 0: a writer that records no file type
        raise Stop("integrity", "zip-link", f"punkt_tab.zip: entry {name!r} is a link or a special file")
    if total + info.file_size > PUNKT_UNZIPPED:
        raise Stop("integrity", "zip-size", f"punkt_tab.zip: more than the index's {PUNKT_UNZIPPED:,} bytes")


def unpack(data, dest):
    """Unpack the checked zip into a new `dest`/punkt_tab; returns each file's record."""
    tmp = os.path.join(dest, f".{PUNKT}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    total, records = 0, []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos, seen = z.infolist(), set()
        for info in infos:
            safe_member(info, total)
            name = info.filename.rstrip("/").casefold()  # this Mac's disk ignores case
            if name in seen:
                raise Stop("integrity", "zip-path", f"punkt_tab.zip: {info.filename!r} names an entry twice")
            seen.add(name)
            total += info.file_size
        for info in infos:
            path = os.path.join(tmp, info.filename)
            if info.is_dir():
                os.makedirs(path, exist_ok=True)
                continue
            with z.open(info) as f:
                body = f.read(info.file_size + 1)
            if len(body) != info.file_size:
                raise Stop("integrity", "zip-size", f"punkt_tab.zip: {info.filename} holds more than it states")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            base.write_file(path, body)
            records.append({"path": info.filename, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()})
    final = os.path.join(dest, PUNKT)
    if os.path.exists(final):
        shutil.rmtree(final)
    os.replace(os.path.join(tmp, PUNKT), final)
    shutil.rmtree(tmp)
    base.sync_dir(dest)
    return records


def fetch_punkt(out, attempts):
    data = base.retry(lambda: get_url(PUNKT_URL, PUNKT_SIZE + 1), PUNKT_URL, attempts)
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != PUNKT_SIZE:
        raise Stop("integrity", "size-mismatch", f"punkt_tab.zip: {len(data)} bytes, expected {PUNKT_SIZE}")
    if digest != PUNKT_SHA256:
        raise Stop("integrity", "hash-mismatch", f"punkt_tab.zip: sha256 {digest}, expected {PUNKT_SHA256}")
    rawdir = os.path.join(out, "raw", PUNKT, PUNKT_COMMIT)
    os.makedirs(rawdir, exist_ok=True)
    base.write_file(os.path.join(rawdir, "punkt_tab.zip"), data)
    dest = os.path.join(out, "nltk_data", "tokenizers")
    os.makedirs(dest, exist_ok=True)
    unpacked = unpack(data, dest)
    rec = {"set": PUNKT, "url": PUNKT_URL, "revision": PUNKT_COMMIT, "licence_override": "none",
           "files": [{"path": "punkt_tab.zip", "size": PUNKT_SIZE, "sha256": digest}],
           "unpacked_into": "nltk_data/tokenizers", "unpacked": unpacked, "fetched_at": base.now(),
           "fetched_by": "prepare_harness"}
    base.write_file(os.path.join(rawdir, "fetch.json"), json.dumps(rec, indent=1, sort_keys=True).encode())
    return [f"  {PUNKT}: punkt_tab.zip  {PUNKT_SIZE:,} B  sha256 {digest}; {len(unpacked)} files unpacked"]


def fetch_mode(args):
    pins = pins_of(args)
    accepted = parse_pairs(args.accept_licence, "--accept-licence")
    allow = set(args.allow_unsafe_file or [])
    out = os.path.abspath(args.out)
    if PUNKT in pins and accepted.get(PUNKT) != "none":
        raise Stop("gated", "licence", "punkt_tab states no licence (--accept-licence punkt_tab=none is for the "
                   "person running the script to decide)")
    hubs = [n for n in chosen(args) if n != PUNKT]
    hub = (make_hub or base.HubClient)() if hubs else None
    attempts = {}
    plan = survey(hub, hubs, pins.__getitem__, accepted, attempts, strict=True) if hubs else {}
    refuse_licences(plan, accepted)
    base.security_check({n: p["entries"] for n, p in plan.items()}, allow)
    report = []
    for n, p in plan.items():
        report += fetch_set(hub, out, n, p, pins[n], accepted, allow, attempts)
    if PUNKT in pins:
        report += fetch_punkt(out, attempts)
    base.summary([f"fetched {len(pins)} sets at their confirmed pins"] + report)
    return 0


# ---- make (the eval environment) ------------------------------------------------------------------------
def fetched(out):
    """Every fetch record under ROOT/raw, by set; one commit per set."""
    recs = {}
    for n in NAMES:
        d = os.path.join(out, "raw", n)
        revs = sorted(r for r in os.listdir(d) if os.path.isfile(os.path.join(d, r, "fetch.json"))) \
            if os.path.isdir(d) else []
        if len(revs) > 1:
            raise Stop("refused", "two-commits", f"{n}: fetched at {revs}; move all but one aside")
        if revs:
            with open(os.path.join(d, revs[0], "fetch.json"), "rb") as f:
                recs[n] = json.loads(f.read())
    return recs


def check_files(folder, files):
    """Each recorded file under `folder`: a regular file of its size and SHA-256. Returns the problems."""
    bad = []
    for r in files:
        p = os.path.join(folder, r["path"])
        if not os.path.isfile(p) or os.path.islink(p):
            bad.append(f"{p}: missing")
        elif os.path.getsize(p) != r["size"] or base.sha256_path(p) != r["sha256"]:
            bad.append(f"{p}: differs from its record")
    return bad


def stage(out, rec):
    """A folder holding only the set's recorded files at their repository paths, as the Hub lists them."""
    raw = os.path.join(out, "raw", rec["set"], rec["revision"])
    bad = check_files(raw, rec["files"])
    if bad:
        raise Stop("integrity", "hash-mismatch", "; ".join(bad))
    st = os.path.join(out, "raw", ".stage", rec["set"])
    shutil.rmtree(st, ignore_errors=True)
    for r in rec["files"]:
        os.makedirs(os.path.dirname(os.path.join(st, r["path"])), exist_ok=True)
        shutil.copyfile(os.path.join(raw, r["path"]), os.path.join(st, r["path"]))
    return st


def module_for(stage_dir, rev, dataset_name, metadata, infos, config):
    """The `DatasetModule` `HubDatasetModuleFactory.get_module` would give, over local files."""
    from datasets import load as dl
    from datasets.data_files import DataFilesDict, get_data_patterns, sanitize_patterns
    from datasets.packaged_modules import (_MODULE_TO_EXTENSIONS, _MODULE_TO_METADATA_EXTENSIONS,
                                           _MODULE_TO_METADATA_FILE_NAMES, _PACKAGED_DATASETS_MODULES)
    default = metadata.get_default_config_name() if metadata else None
    params = metadata.get(config or default, {}) if metadata else {}
    patterns = sanitize_patterns(params["data_files"]) if "data_files" in params else get_data_patterns(stage_dir)
    files = DataFilesDict.from_patterns(patterns, base_path=stage_dir, allowed_extensions=dl._ALL_ALLOWED_EXTENSIONS)
    module_name, kwargs = dl.infer_module_for_data_files(data_files=files, path=stage_dir)
    files = files.filter(extensions=_MODULE_TO_EXTENSIONS[module_name] + _MODULE_TO_METADATA_EXTENSIONS[module_name],
                         file_names=_MODULE_TO_METADATA_FILE_NAMES[module_name])
    module_path = _PACKAGED_DATASETS_MODULES[module_name][0]
    if metadata:
        configs, default = dl.create_builder_configs_from_metadata_configs(
            module_path, metadata, base_path=stage_dir, default_builder_kwargs=kwargs)
    else:
        configs = [dl.import_main_class(module_path).BUILDER_CONFIG_CLASS(data_files=files, **kwargs)]
    if default is None and len(infos) == 1:
        default = next(iter(infos))
    params = dl.BuilderConfigsParameters(metadata_configs=metadata, builder_configs=configs,
                                         default_config_name=default)
    return dl.DatasetModule(module_path, rev, {"base_path": stage_dir, "dataset_name": dataset_name},
                            dataset_infos=infos, builder_configs_parameters=params)


def build_one(stage_dir, repo, rev, config, cache):
    """Prepare `repo`'s `config` from the files in `stage_dir` into `cache` as a Hub load at `rev` would.

    Returns the prepared folder, its config id and each split's data files relative to `stage_dir`.
    """
    from datasets import load as dl
    from datasets.info import DatasetInfosDict
    from datasets.naming import camelcase_to_snakecase
    from datasets.utils.metadata import MetadataConfigs
    from huggingface_hub import DatasetCard, DatasetCardData
    for f in META[1:]:
        if os.path.exists(os.path.join(stage_dir, f)):
            raise Stop("refused", "metadata-file", f"{repo}: {f} is not handled; the layout needs a code change")
    readme = os.path.join(stage_dir, "README.md")
    card = DatasetCard.load(readme).data if os.path.isfile(readme) else DatasetCardData()
    metadata = MetadataConfigs.from_dataset_card_data(card)
    infos = DatasetInfosDict.from_dataset_card_data(card)
    name = camelcase_to_snakecase(repo.split("/")[1])
    module = module_for(stage_dir, rev, name, metadata, infos, config)
    cfg = config or module.builder_configs_parameters.default_config_name
    builder = dl.get_dataset_builder_class(module, dataset_name=name)(
        cache_dir=cache, config_name=cfg, hash=rev, info=infos.get(cfg) if infos else None,
        base_path=stage_dir, dataset_name=name)
    builder.repo_id = repo
    builder._cache_dir = builder._output_dir = builder._build_cache_dir()
    if os.path.exists(builder._cache_dir):
        raise Stop("refused", "cache-exists", f"{builder._cache_dir} exists already")
    builder.download_and_prepare()
    splits = {str(s): sorted(os.path.relpath(f, stage_dir) for f in fs)
              for s, fs in builder.config.data_files.items()}
    return {"dir": builder._cache_dir, "config_id": builder.config_id, "splits": splits}


def json_rows(paths):
    """The rows of JSON-lines files as JSON data; "\n" alone ends a line, as `prepare_evals.read_rows` reads."""
    rows = []
    for path in paths:
        with open(path, "rb") as f:
            rows += [json.loads(x) for x in f.read().decode("utf-8", errors="strict").split("\n") if x.strip()]
    return rows


def same_parquet(got, paths, split):
    """The split's Arrow table equals the Parquet files as pyarrow reads them: schema and every row."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    want = pa.concat_tables([pq.read_table(p) for p in paths])
    have = got.data.table
    if have.schema.remove_metadata() != want.schema.remove_metadata():
        raise Stop("integrity", "rows", f"split {split}: columns {have.schema} against the files' {want.schema}")
    if have.to_pylist() != want.to_pylist():
        raise Stop("integrity", "rows", f"split {split}: the rows differ from the files")


def same_json(got, paths, split):
    """The split's decoded rows equal the JSON lines: the columns are the keys in file order, and each row
    is the line's object with a missing key read as None. `datasets` 5.1.0 keeps an object whose keys
    differ from row to row as its `Json` type, so a row decodes to the line's own object."""
    rows = json_rows(paths)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    if list(got.features) != cols:
        raise Stop("integrity", "rows", f"split {split}: columns {list(got.features)} against the files' {cols}")
    if list(got) != [{k: r.get(k) for k in cols} for r in rows]:
        raise Stop("integrity", "rows", f"split {split}: the rows differ from the files")


def same_rows(ds, stage_dir, splits):
    """The loaded DatasetDict equals the files: split names, column names and types, and every row."""
    if sorted(ds) != sorted(splits):
        raise Stop("integrity", "rows", f"splits {sorted(ds)}, files {sorted(splits)}")
    for s, files in splits.items():
        paths = [os.path.join(stage_dir, f) for f in files]
        (same_parquet if all(p.endswith(".parquet") for p in paths) else same_json)(ds[s], paths, s)


def prepared_files(folder):
    out = []
    for dp, _, fs in os.walk(folder):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            out.append({"path": p, "size": os.path.getsize(p), "sha256": base.sha256_path(p)})
    return out


def make_env(out):
    """Variables `datasets` reads when it is imported; refuses any `datasets` but 5.1.0."""
    import importlib.metadata
    try:
        found = importlib.metadata.version("datasets")
    except importlib.metadata.PackageNotFoundError:
        raise Stop("config", "missing-library", "datasets is not installed: run make in the eval environment") \
            from None
    if found != DATASETS:
        raise Stop("config", "datasets-version", f"datasets {found}: make relies on {DATASETS}'s private parts")
    cache = os.path.join(out, "hf", "datasets")
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HOME=os.path.join(out, "hf"),
                      HF_DATASETS_CACHE=cache)
    return cache


def make_set(datasets, out, cache, n, rec):
    """Build and check each config of one fetched set; the made records and report lines."""
    st = stage(out, rec)
    made, lines = {}, []
    for config, want in rec["configs"].items():
        cfg = None if config == "None" else config
        try:
            m = build_one(st, rec["repo_id"], rec["revision"], cfg, cache)
        except Stop:
            raise
        except Exception as e:  # a card naming a file not fetched, a split count the card does not hold
            raise Stop("integrity", "build", f"{n} {config}: {type(e).__name__}: {e}") from None
        if m["splits"] != want:
            raise Stop("integrity", "data-files", f"{n} {config}: datasets reads {m['splits']}, fetched {want}")
        same_rows(datasets.load_dataset(rec["repo_id"], cfg), st, want)
        files = [{**f, "path": os.path.relpath(f["path"], cache)} for f in prepared_files(m["dir"])]
        made[f"{n}/{config}"] = {"set": n, "repo_id": rec["repo_id"], "revision": rec["revision"],
                                 "config": cfg, "dir": os.path.relpath(m["dir"], cache), "files": files,
                                 "splits": want}
        lines.append(f"  {rec['repo_id']} {config}: {os.path.relpath(m['dir'], cache)}, rows equal the files")
    shutil.rmtree(st)
    return made, lines


def make_mode(args):
    """Build every fetched set into a new cache; the old cache waits in `.old` until all of them pass.

    A stop removes the prepared folders of the set that failed and leaves the rest as they are: the marker
    `hf/.making`, no made.json, the sets already built, and `.old` when there was a cache before. `verify`
    refuses that state, and the next `make` refuses to start until `.old` is moved aside.
    """
    out = os.path.abspath(args.out)
    cache = make_env(out)
    recs = {n: r for n, r in fetched(out).items() if n != PUNKT}
    if not recs:
        raise Stop("refused", "not-fetched", "no fetched set under ROOT/raw; run fetch first")
    old = cache + ".old"
    if os.path.exists(old):
        raise Stop("refused", "old-cache", f"{old} is left from an earlier run; move it aside")
    record, making = os.path.join(out, "hf", "made.json"), os.path.join(out, "hf", MAKING)
    os.makedirs(os.path.dirname(record), exist_ok=True)
    base.write_file(making, base.now().encode())  # removed only when every set passed
    if os.path.exists(record):
        os.unlink(record)  # it describes the cache about to move aside
    if os.path.exists(cache):
        os.replace(cache, old)
    import datasets
    made, lines = {}, []
    for n, rec in recs.items():
        before = prepared_dirs(cache)
        try:
            m, ls = make_set(datasets, out, cache, n, rec)
        except BaseException:
            for d in prepared_dirs(cache) - before:
                shutil.rmtree(os.path.join(cache, d))
            raise
        made.update(m)
        lines += ls
    doc = {"datasets": DATASETS, "made_at": base.now(), "made": made}
    base.write_file(record, json.dumps(doc, indent=1, sort_keys=True).encode())
    if os.path.exists(old):
        shutil.rmtree(old)
    os.unlink(making)
    base.summary([f"made {len(made)} prepared caches in {cache}"] + lines)
    return 0


# ---- verify ---------------------------------------------------------------------------------------------
def prepared_dirs(cache):
    """Every folder at a prepared folder's depth, `<owner>___<name>/<config>/<version>/<hash>`, under `cache`."""
    found = set()
    if not os.path.isdir(cache):
        return found
    for root in os.listdir(cache):
        for dp, dns, _ in os.walk(os.path.join(cache, root)):
            rel = os.path.relpath(dp, cache)
            if rel.count(os.sep) == 3:
                found.add(rel)
                dns.clear()
    return found


def verify_made(out, recs):
    """made.json against the fetch records and the cache, and every prepared folder it does not name, which
    a cache lookup could pick (the newest one wins)."""
    cache = os.path.join(out, "hf", "datasets")
    try:
        with open(os.path.join(out, "hf", "made.json"), "rb") as f:
            made = json.loads(f.read())["made"]
    except OSError:
        made = {}
    bad = []
    for k, m in made.items():
        if recs.get(m["set"], {}).get("revision") != m["revision"]:
            bad.append(f"{k}: made from {m['revision']}, fetched at {recs.get(m['set'], {}).get('revision')}")
        bad += check_files(cache, m["files"])
    known = {m["dir"] for m in made.values()}
    bad += [f"{cache}/{d}: a prepared folder no record names" for d in sorted(prepared_dirs(cache) - known)]
    if os.path.exists(os.path.join(out, "hf", MAKING)):
        bad.append(f"{out}/hf/{MAKING}: a make started and did not finish")
    if os.path.exists(cache + ".old"):
        bad.append(f"{cache}.old: left by a make that stopped; move it aside and run make again")
    return made, bad


def verify_fetched(out, recs):
    bad = []
    for n, rec in recs.items():
        bad += check_files(os.path.join(out, "raw", n, rec["revision"]), rec["files"])
        if n == PUNKT:
            folder = os.path.join(out, "nltk_data", "tokenizers")
            bad += check_files(folder, rec["unpacked"])
            have = {os.path.relpath(os.path.join(dp, f), folder)
                    for dp, _, fs in os.walk(os.path.join(folder, PUNKT)) for f in fs}
            bad += [f"{folder}/{p}: not in the record" for p in sorted(have - {r["path"] for r in rec["unpacked"]})]
    return bad


def verify_mode(args):
    out = os.path.abspath(args.out)
    recs = fetched(out)
    made, bad = verify_made(out, recs)
    bad += verify_fetched(out, recs)
    cache = os.path.join(out, "hf", "datasets")
    lines = [f"{len(recs)} fetched sets, {len(made)} prepared caches"]
    for task, (n, config) in TASKS.items():
        m = made.get(f"{n}/{config}")
        if m is None:
            lines.append(f"{task}: not made")
            continue
        lines.append(f"{task}: {m['repo_id']} @ {m['revision']} ({config or 'default config'})")
        lines += [f"  reads {cache}/{f['path']}" for f in m["files"] if f["path"].endswith((".arrow", ".json"))]
        lines += [f"  from {s}: {', '.join(fs)}" for s, fs in m["splits"].items()]
    if PUNKT in recs:
        lines.append(f"{PUNKT}: {len(recs[PUNKT]['unpacked'])} files in {out}/nltk_data/tokenizers/{PUNKT}")
    base.summary(lines + [f"mismatch: {b}" for b in bad])
    return 1 if bad else 0


# ---- the command ----------------------------------------------------------------------------------------
def check_root(out):
    """ROOT is outside the clone and iCloud, and new or holding only this script's folders."""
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
            if e.name not in ("raw", "hf", "nltk_data") or e.is_symlink() or not e.is_dir():
                raise Stop("refused", "root-not-empty", f"the output root holds {e.name!r}: it must be new or hold "
                           f"only raw/, hf/ and nltk_data/")


def parse(argv):
    ap = argparse.ArgumentParser(prog="prepare_harness.py", description="The harness's task data, at pins")
    ap.add_argument("mode", choices=("check", "fetch", "make", "verify"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--confirm-pins", nargs="+", metavar="NAME=SHA")
    ap.add_argument("--accept-licence", action="append", metavar="NAME=TAG")
    ap.add_argument("--sets", nargs="+", metavar="NAME", help="check and fetch: default every set")
    ap.add_argument("--allow-unsafe-file", action="append", metavar="PATH")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    try:
        if args.mode in ("check", "fetch"):
            base.setup_env(args)  # no implicit token, a timeout, and for fetch HF_XET_CACHE=ROOT/raw/.xet-cache
        else:
            os.environ["HF_HUB_OFFLINE"] = "1"
        out = os.path.abspath(args.out)
        base.check_paths((out,))
        base.check_env(args.mode)
        check_root(out)
        return {"check": check_mode, "fetch": fetch_mode, "make": make_mode, "verify": verify_mode}[args.mode](args)
    except Stop as s:
        say(f"stopped: {s.reason} (exit {s.code}): {s.detail}")
        return s.code


if __name__ == "__main__":
    sys.exit(main())
