"""Rebuild public prompts by hash. Artifacts contain identifiers and digests only."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
BASE = Path(os.environ.get("YDS_BASE", PACKAGE / "engine")).resolve()
DATA = Path(os.environ.get("YDS_DATA", BASE / "cache" / "study")).resolve()
ARCHIVE = PACKAGE / "results"
sys.path.insert(0, str(BASE / "src"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    with open(path, newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with open(path, "w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def stamp(record):
    return tuple(str(record[key]) for key in ("sha", "seq_sha", "text_sha", "tokens", "plen"))


def conversation():
    from contest import suite
    from corpus import turns

    used = {rec[0] for rec in turns("train")}
    rows = read(ARCHIVE / "reference.csv")
    require(len(rows) == len({r["idx"] for r in rows}) == 360, "case count")
    registered = {int(r["idx"]): r for r in rows}
    texts = {}
    for j, tag in enumerate(["worker", "new0", "new1", "new2", "new3", "new4"]):
        for group, idx, prompt, seed, limit, digest in suite(tag):
            item = registered[idx]
            require(
                digest == sha(prompt.encode()) and digest not in used, (tag, idx, "overlap or hash")
            )
            expected = ("original" if j < 3 else "new", tag, group, str(seed), str(limit), digest)
            actual = tuple(
                item[k] for k in ("cohort", "source", "suite", "seed", "limit", "input_sha256")
            )
            require(expected == actual, (tag, idx, "case manifest"))
            used.add(digest)
            texts[idx] = prompt
    require(len(texts) == len(rows), "coverage")
    return rows, texts


def prefixes():
    from tokenizers import Tokenizer
    from corpus import turns
    from domains import extract
    from transfer import COUNT, LIMIT, SOURCES, source

    tok = Tokenizer.from_file(str(BASE / "model/tokenizer.json"))
    used = {r[0] for group in ("train", "test") for r in turns(group)}
    texts = {}
    manifest = []
    data = {name: extract(tok, source(name, False), name) for name in SOURCES}
    pilot = read(ARCHIVE / "transfer/reference.csv")
    for group in ("pilot", "held"):
        for g, name in enumerate(SOURCES):
            pool = sorted(set(data[name]) - used)
            require(len(pool) >= COUNT, "insufficient test cases")
            for j, digest in enumerate(pool[:COUNT]):
                pos, p = data[name][digest]
                i = g * COUNT + j
                idx = (10000 if group == "pilot" else 30000) + i
                seed = (77100 if group == "pilot" else 90100) + i
                row = dict(
                    cohort=name + "_" + group,
                    source=name,
                    suite="completion",
                    idx=str(idx),
                    seed=str(seed),
                    limit=str(LIMIT),
                    input_sha256=digest,
                )
                if group == "pilot":
                    r = pilot[i]
                    require(
                        (r["idx"], r["seed"], r["input_sha256"], int(r["source_row"]))
                        == (str(idx), str(seed), digest, pos),
                        "pilot reconstruction",
                    )
                    for k in ("sha", "seq_sha", "text_sha", "tokens", "plen"):
                        row[k] = r[k]
                manifest.append(row)
                texts[idx] = p
                used.add(digest)
    return manifest, texts


def inputs():
    rows, texts = conversation()
    extra, more = prefixes()
    rows.extend(extra)
    texts.update(more)
    train = read(ARCHIVE / "diverse/cal.csv")
    require(len(texts) == len(rows) == 872, "overall request count")
    require(
        len(set(c["input_sha256"] for c in rows + train)) == len(rows) + len(train),
        "overlapping samples",
    )
    return rows, texts


def cases():
    rows, texts = inputs()
    expected = read(DATA / "sample/reference.csv")
    require(len(expected) == len(rows), "reference length")
    for c, r in zip(rows, expected, strict=True):
        require(all(c[k] == r[k] for k in c), "reference request or score mismatch")
    return expected, texts
