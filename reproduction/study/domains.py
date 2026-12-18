"""Additional training states and locked evaluation samples for domain transfer."""
import os, sys
from records import BASE, DATA, ARCHIVE, read, require, save, sha, stamp, write
from transfer import SOURCES, COUNT, NINPUT, LIMIT, source
from pathlib import Path

ROOT = DATA / "diverse"
TRAIN = {
    "wiki": (
        "wiki.train.parquet",
        "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    ),
    "mbpp": (
        "code.train.parquet",
        "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae",
    ),
}
TRAIN_N = 160
FIT_N = 128
TEST_N = 128


def fetch(name, download=False):
    filename, expected = TRAIN[name]
    out = ROOT / filename
    if not out.exists() and download:
        from huggingface_hub import hf_hub_download

        repo, revision, path, _, _ = SOURCES[name]
        file = Path(
            hf_hub_download(
                repo, path.replace("/test-", "/train-"), repo_type="dataset", revision=revision
            )
        )
        require(sha(file.read_bytes()) == expected, "training split digest")
        out.write_bytes(file.read_bytes())
    require(sha(out.read_bytes()) == expected, "missing or invalid training split")
    return out


def extract(tok, path, name):
    import pyarrow.parquet as pq

    key = SOURCES[name][-1]
    data = pq.read_table(path, columns=[key], use_threads=False)[key].to_pylist()
    choices = {}
    for i, text in enumerate(data):
        if not text or len(text.strip()) < 40:
            continue
        ids = tok.encode(text.strip(), add_special_tokens=False).ids
        if len(ids) < NINPUT + 16:
            continue
        p = tok.decode(ids[:NINPUT], skip_special_tokens=False)
        if tok.encode(p, add_special_tokens=False).ids != ids[:NINPUT]:
            continue
        choices.setdefault(sha(p.encode()), (i, p))
    return choices


def build(mode):
    from tokenizers import Tokenizer
    from corpus import turns

    tok = Tokenizer.from_file(str(BASE / "model/tokenizer.json"))
    used = {r[0] for group in ("train", "test") for r in turns(group)}
    pilot = {r["input_sha256"] for r in read(ARCHIVE / "transfer/reference.csv")}
    used.update(pilot)
    for name in SOURCES:
        used.update(extract(tok, source(name, False), name))
    cases = []
    texts = {}
    for g, name in enumerate(SOURCES):
        train = extract(tok, fetch(name), name)
        pool = sorted(set(train) - used)
        require(len(pool) >= TRAIN_N, (name, "training count", len(pool)))
        print(name, len(pool), "eligible training prefixes", flush=True)
        for j, h in enumerate(pool[:TRAIN_N]):
            used.add(h)
            if mode == "train":
                i, p = train[h]
                idx = 20000 + g * TRAIN_N + j
                cases.append(
                    dict(
                        cohort=name,
                        group="fit" if j < FIT_N else "tune",
                        source_row=i,
                        idx=idx,
                        seed=81900 + g * TRAIN_N + j,
                        limit=LIMIT,
                        input_sha256=h,
                    )
                )
                texts[idx] = p
    if mode == "held":
        used = {r[0] for group in ("train", "test") for r in turns(group)}
        used.update(pilot)
        for g, name in enumerate(SOURCES):
            data = extract(tok, source(name, False), name)
            pool = sorted(set(data) - used)
            require(len(pool) >= TEST_N, (name, "test count", len(pool)))
            for j, h in enumerate(pool[:TEST_N]):
                used.add(h)
                i, p = data[h]
                idx = 30000 + g * TEST_N + j
                cases.append(
                    dict(
                        cohort=name,
                        group="held",
                        source_row=i,
                        idx=idx,
                        seed=90100 + g * TEST_N + j,
                        limit=LIMIT,
                        input_sha256=h,
                    )
                )
                texts[idx] = p
    return cases, texts


def train():
    os.environ["YDS_BACKEND"] = "audit"
    from runtime import Engine, ct, np

    recs, texts = build("train")
    e = Engine("gemma", head=8, dual=True, kernel=1, threads=13, prefill=11)
    states = []

    def observe(e, j, p, *args):
        states.append(ct.string_at(p, 4 * 640))

    try:
        for i, c in enumerate(recs, 1):
            start = len(states)
            r, txt = e.run(texts[c["idx"]], c["seed"], LIMIT, observe=observe)
            require(len(states) - start == r["tokens"], "activation count")
            c.update(offset=start, tokens=r["tokens"], sha=r["sha"])
            if not i % 32:
                print(i, len(states), flush=True)
    finally:
        e.close()
    z = np.frombuffer(b"".join(states), dtype="f").reshape(-1, 640)
    require(np.isfinite(z).all(), "activation range")
    np.save(ROOT / "cal.npy", z, allow_pickle=False)
    write(ROOT / "cal.csv", recs)
    save(ROOT / "states.json", dict(count=len(z), sha256=sha(z)))


def subset(group, name=None):
    import numpy as np
    import json

    z = np.load(ROOT / "cal.npy", allow_pickle=False)
    require(sha(z) == json.loads((ROOT / "states.json").read_text())["sha256"], "activation digest")
    parts = []
    for c in read(ROOT / "cal.csv"):
        if group == c["group"] and (name is None or c["cohort"] == name):
            i, n = int(c["offset"]), int(c["tokens"])
            parts.append(z[i : i + n])
    return np.vstack(parts)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["download"]:
        for label in SOURCES:
            fetch(label, True)
    elif sys.argv[1:] == ["train"]:
        train()
    elif sys.argv[1:] == ["check"]:
        for label in ["train", "held"]:
            print(label, len(build(label)[0]))
    else:
        raise SystemExit("Usage: python study/domains.py download|check|train")
