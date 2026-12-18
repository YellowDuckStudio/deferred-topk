"""Public OpenAssistant-Guanaco conversations. Never execute or export any prompt."""
import hashlib, json, os
from pathlib import Path

REV = "831dabac2283d99420cda0b673d7a2a43849f17a"
REPO = "timdettmers/openassistant-guanaco"
ROOT = Path(__file__).resolve().parents[1]


def data(split):
    if split not in ("train", "test"):
        raise ValueError(split)
    suffix = {"train": "train", "test": "eval"}[split]
    name = f"openassistant_best_replies_{suffix}.jsonl"
    path = Path(os.environ.get("YDS_CORPUS", ROOT / "cache")) / name
    if not path.exists():
        sources = sorted(
            Path.home().glob(
                f".cache/huggingface/datasets/timdettmers___openassistant-guanaco/*/*/*/openassistant-guanaco-{split}.arrow"
            )
        )
        for a in sources:
            if REV in (a.parent / "dataset_info.json").read_text():
                import pyarrow as pa

                docs = pa.ipc.open_stream(str(a)).read_all()["text"].to_pylist()
                break
        else:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(repo_id=REPO, filename=name, revision=REV, repo_type="dataset")
            )
    if path.exists():
        docs = [json.loads(row)["text"] for row in path.read_text().splitlines()]
    if len(docs) != {"train": 9846, "test": 518}[split]:
        raise ValueError("Unexpected release")
    return docs


def turns(split):
    seen = set()
    rows = []
    for pos, text in enumerate(data(split)):
        human, sep, reply = text.partition("### Assistant:")
        if not sep or not human.startswith("### Human:"):
            continue
        x = human + sep
        sig = hashlib.sha256(x.encode()).hexdigest()
        if sig not in seen:
            rows.append((sig, pos, x, reply))
            seen.add(sig)
    return sorted(rows)


def heldout(encode, excluded=()):
    train = {a[0] for a in turns("train")}
    quota = {"short": 32, "longer_input": 16, "sustained": 12}
    chosen = []
    for sig, pos, x, _ in turns("test"):
        if sig in train or sig in excluded:
            continue
        n = len(encode(x))
        if n > 128:
            continue
        kind = "short" if n < 32 else "longer_input"
        if not quota[kind]:
            kind = "sustained"
        if not quota[kind] or (kind == "sustained" and n > 64):
            continue
        quota[kind] -= 1
        chosen.append((kind, pos, x, 34000 + pos, 128 if kind == "sustained" else 24, sig))
        if not any(quota.values()):
            break
    if any(quota.values()):
        raise ValueError(quota)
    return sorted(chosen)


if __name__ == "__main__":
    import sys, numpy as np

    os.environ["YDS_BACKEND"] = "audit"
    from runtime import Engine, ct, clock, ROOT

    for name in sys.argv[1:] or ["gemma"]:
        # Only calibration data are consumed here. Fit with model-generated continuations.
        e = Engine(name, head=8, dual=True, kernel=1)
        selected = []
        states = []

        def capture(e, j, p, *_):
            states.append(ct.string_at(p, e.d * 4))

        t0 = clock()
        for sig, pos, x, _ in turns("train"):
            if len(e.tok.encode(x, add_special_tokens=False).ids) > 63:
                continue
            e.run(x, 14000 + pos, 32, observe=capture)
            selected.append(pos)
            if len(selected) % 32 == 0:
                print(name, len(selected), len(states), round((clock() - t0) / 1e9, 2), flush=True)
            if len(selected) >= 160:
                break
        e.close()
        h = np.frombuffer(b"".join(states), "f").reshape(-1, e.d)
        np.save(ROOT / f"cache/{name}_train.npy", h)
        log = {
            "corpus": REPO,
            "revision": REV,
            "training_rows": selected,
            "n": len(h),
            "sha256": hashlib.sha256(h.tobytes()).hexdigest(),
        }
        (ROOT / f"results/{name}_train.json").write_text(json.dumps(log, indent=2) + "\n")
