"""Collect additional activation states exclusively on distinct training prompts."""
import os, sys, hashlib, json
from pathlib import Path
from records import BASE as base, DATA

sys.path.insert(0, str(base / "src"))
os.environ["YDS_BACKEND"] = "audit"
from runtime import Engine, ct, np, ROOT
from contest import suite, dump
from corpus import turns


def main():
    dest = DATA
    dest.mkdir(exist_ok=True, parents=True)
    init = json.loads((ROOT / "baseline/gemma_train.json").read_text())
    used = set(init["training_rows"])
    orig = np.load(ROOT / "cache/gemma_train.npy", allow_pickle=False)
    if orig.shape != (5120, 640) or hashlib.sha256(orig).hexdigest() != init["sha256"]:
        raise ValueError("training states")
    states = []
    meta = []
    e = Engine("gemma", head=8, dual=True, kernel=1, threads=13, prefill=11)

    def observe(e, j, p, *args):
        states.append(ct.string_at(p, 4 * 640))

    try:
        for m in range(9):
            tag = f"fit{m}"
            for cat, i, p, seed, n, digest in suite(tag):
                if i in used:
                    raise ValueError("training overlap")
                used.add(i)
                start = len(states)
                r, t = e.run(p, seed, 32 if m else n, observe=observe)
                if len(states) - start != r["tokens"]:
                    raise ValueError(i)
                meta.append(
                    dict(
                        source=tag,
                        suite=cat,
                        idx=i,
                        seed=seed,
                        input_sha256=digest,
                        offset=start,
                        tokens=r["tokens"],
                        sha=r["sha"],
                    )
                )
            print(tag, len(meta), len(states), flush=True)
            if m == 0:
                np.save(
                    dest / "tune.npy", np.frombuffer(b"".join(states), dtype="f").reshape(-1, 640)
                )
                dump(dest / "tune.csv", meta)
                states.clear()
                meta.clear()
    finally:
        e.close()
    if len(meta) != 480:
        raise ValueError("training sample")
    data = np.vstack((orig, np.frombuffer(b"".join(states), dtype="f").reshape(-1, 640)))
    print("done", len(data), hashlib.sha256(data).hexdigest())
    np.save(dest / "expanded.npy", data, allow_pickle=False)
    dump(dest / "additional.csv", meta)


if __name__ == "__main__":
    main()
