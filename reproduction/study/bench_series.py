"""Interleaved, paired Gemma benchmark. Each graph shares model, queue and buffers."""
import copy
from contextlib import ExitStack
import gc
from pathlib import Path
import random
import sys
import time

from decoder import Hybrid, SPECS, make_index, duplicate, full_copy, release, run, CAL
from records import stamp, cases, require, write
from series import enable, priority

# Cross the two exponents with the two immediate schedules. D uses its own draft index.
ARMS = {
    "B": ("matched_fit", False),
    "P": ("proposed", False),
    "BP": ("matched_fit", True),
    "PP": ("proposed", True),
    "D": ("proposed", False),
}


# Full projection, strongest previously measured immediate index, deferred projection.
DENSE = {"G": ("proposed", False), "P": ARMS["P"], "D": ARMS["D"]}


def load(stack, reverse, arms=ARMS):
    master = Hybrid(**SPECS["g4"])
    stack.callback(master.close)
    bank = {}
    graphs = {}
    for label in list(arms)[:: -1 if reverse else 1]:
        name, paired = arms[label]
        if name not in bank:
            bank[name] = make_index(master.g, name)
            stack.callback(release, bank[name])
        h = copy.copy(master)
        h.g = full_copy(bank[name]) if label == "G" else duplicate(bank[name])
        require(h.g, "duplicate graph")
        stack.callback(release, h.g)
        enable(
            h,
            next(iter(graphs.values()), None),
            deferred=label == "D",
            paired=paired,
            exhaustive=label == "G",
        )
        graphs[label] = h
    for prompt in CAL[:3]:
        ref = None
        for h in graphs.values():
            now = stamp(run(h, prompt, 2320, 12))
            if ref is not None:
                require(ref == now, "warmup mismatch")
            ref = now
    return graphs


def bench(folder, arms=ARMS):
    folder.mkdir(parents=True, exist_ok=False)
    require(priority() == 0, "benchmark scheduling priority")
    t0 = time.monotonic()
    rows, texts = cases()
    saved = []
    for rep in range(2):
        with ExitStack() as stack:
            graphs = load(stack, rep == 1, arms)
            print("Loaded", rep, list(graphs), flush=True)
            order = list(rows)
            random.Random(196923 + rep).shuffle(order)
            gc.collect()
            gc.disable()
            stack.callback(gc.enable)
            for j, c in enumerate(order, 1):
                idx = int(c["idx"])
                names = list(arms)
                random.Random(94139 + idx).shuffle(names)
                if rep:
                    names.reverse()
                for slot, key in enumerate(names):
                    r = run(graphs[key], texts[idx], int(c["seed"]), int(c["limit"]))
                    require(
                        stamp(r) == stamp(c),
                        ("score or trajectory mismatch", rep, idx, key),
                    )
                    entry = dict(rep=rep, ordinal=j, slot=slot, arm=key, idx=idx)
                    for field in (
                        "total_ns",
                        "device_ns",
                        "tokens",
                        "plen",
                        "seeds",
                        "verified",
                        "fallback",
                        "discarded",
                        "redraw",
                        "replayed",
                        "extra_steps",
                        "peak_finalists",
                        "sha",
                        "seq_sha",
                        "text_sha",
                    ):
                        entry[field] = r[field]
                    saved.append(entry)
                if j % 64 == 0 or j == len(order):
                    sums = [sum(t["total_ns"] for t in saved if t["arm"] == k) for k in arms]
                    m = sum(t["tokens"] for t in saved if t["arm"] == "D")
                    print(
                        rep,
                        j,
                        m,
                        "us/token",
                        [round(s / m / 1000, 2) for s in sums],
                        "D throughput gain (%)",
                        [round(100 * (s / sums[-1] - 1), 3) for s in sums[:-1]],
                        "elapsed",
                        round(time.monotonic() - t0, 1),
                        flush=True,
                    )
            write(folder / "timings.csv", saved)
    print("Verified", len(saved), "requests", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["dense"]):
        raise SystemExit("Usage: bench_series.py OUTPUT [dense]")
    bench(Path(sys.argv[1]), DENSE if sys.argv[2:] else ARMS)
