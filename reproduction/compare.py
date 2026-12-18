"""Reconstruct three paired benchmarks from the request logs and CPU digests."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import random
import re

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("B", "P", "BP", "PP", "D")
DENSE = ("G", "P", "D")
STOCK = ("F", "Q", "L", "L4", "M", "M4", "G", "D")
FIELDS = ("sha", "seq_sha", "text_sha", "tokens", "plen")
REPEATS, BOOTSTRAPS = 2, 20000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def valid(digest):
    return bool(re.fullmatch("[0-9a-f]{64}", digest))


def audit(path, arms=ARMS, reference=HERE / "results/sample/reference.csv"):
    ref = read(reference)
    check(len(set(c["input_sha256"] for c in ref)) == len(ref) == 872, "input coverage")
    check(len(set(c["idx"] for c in ref)) == len(ref), "duplicate prompt ID")
    check(sum(int(c["tokens"]) for c in ref) == 32104, "token coverage")
    external = arms == STOCK
    if external:
        ref = [c for c in ref if c["cohort"] == "original"]
        check(len(ref) == 180 and sum(int(c["tokens"]) for c in ref) == 7960, "subset")
    samples = read(path)
    check(
        len(samples) == REPEATS * len(arms) * len(ref), "missing or extra measurements"
    )
    index = {c["idx"]: i for i, c in enumerate(ref)}
    # Last dimension holds elapsed ns, emitted tokens, initial scores and rescored rows.
    cells = np.zeros((len(ref), REPEATS, len(arms), 4), np.int64)
    counts = defaultdict(int)
    inputs, previous = {}, {}
    stream = iter(samples)
    for rep in range(REPEATS):
        cases = list(ref)
        random.Random(196923 + rep).shuffle(cases)
        for j, c in enumerate(cases, 1):
            idx = c["idx"]
            seq = list(arms)
            random.Random(94139 + int(idx)).shuffle(seq)
            if rep % 2:
                seq.reverse()
            for slot, key in enumerate(seq):
                r = next(stream)
                check(
                    (
                        int(r["rep"]),
                        int(r["ordinal"]),
                        int(r["slot"]),
                        r["arm"],
                        r["idx"],
                    )
                    == (rep, j, slot, key, idx),
                    "schedule mismatch",
                )
                wall, n = int(r["total_ns"]), int(r["tokens"])
                check(wall > 0 and 1 <= n <= int(c["limit"]), "timing or token count")
                check(r["plen"] == c["plen"], "prompt length")
                check(valid(r["text_sha"]) and valid(r["seq_sha"]), "output digests")
                mlx = key in ("M", "M4")
                check(r["sha"] == "" if mlx else valid(r["sha"]), "score digest")
                if not external or key in ("D", "G", "F"):
                    check(
                        all(r[f] == c[f] for f in FIELDS),
                        ("CPU reference mismatch", key, idx),
                    )
                counts["trace", key] += int(r["sha"] == c["sha"])
                counts["seq", key] += int(r["seq_sha"] == c["seq_sha"])
                counts["text", key] += int(r["text_sha"] == c["text_sha"])
                values = tuple(r[k] for k in FIELDS)
                if rep:
                    counts["repeat", key] += int(previous[idx, key] == values)
                previous[idx, key] = values
                seeds = verified = 0
                if external:
                    sha = r["input_ids_sha"]
                    check(
                        valid(sha) and inputs.setdefault(idx, sha) == sha,
                        "input token IDs",
                    )
                else:
                    seeds, verified = int(r["seeds"]), int(r["verified"])
                    check(
                        int(r["device_ns"]) > 0 and min(seeds, verified) >= 0,
                        "invalid counters",
                    )
                    for f in (
                        "fallback",
                        "redraw",
                        "replayed",
                        "discarded",
                        "extra_steps",
                    ):
                        check(int(r[f]) >= 0, "invalid retry count")
                        counts[f, key] += int(r[f])
                    if not int(r["fallback"]):
                        check(
                            int(r["extra_steps"]) + n == int(c["limit"]),
                            "length budget",
                        )
                        check(
                            seeds == {"D": 2048, "G": 0}.get(key, 512) * n, "seed count"
                        )
                        if key == "D":
                            check(50 * n <= verified <= 512 * n, "finalist count")
                        if key == "G":
                            check(verified == 262144 * n, "dense row count")
                cells[index[idx], rep, arms.index(key)] = (wall, n, seeds, verified)
    return ref, cells, counts


def gain(t):
    """Relative throughput. The final entry compares D with the fastest control."""
    control = np.concatenate(
        (t[..., :-1], t[..., :-1].min(axis=-1, keepdims=True)), axis=-1
    )
    return 100 * (control / t[..., -1:] - 1)


def per_token(s):
    return s[..., 0] / s[..., 1] / 1000


def intervals(ref, cells):
    # Draw prompts within cohort and task, keeping all methods and both passes.
    strata = defaultdict(list)
    for i, c in enumerate(ref):
        strata[c["cohort"], c["suite"]].append(i)
    rng = np.random.default_rng(641934)
    pop = cells[:, :, :, :2].sum(axis=1)
    totals = np.zeros((BOOTSTRAPS, pop.shape[1], 2), np.int64)
    for _, group in sorted(strata.items()):
        x = pop[group]
        n = len(x)
        for start in range(0, BOOTSTRAPS, 500):
            out = totals[start : start + 500]
            out += x[rng.integers(n, size=(len(out), n))].sum(axis=1)
    return np.percentile(gain(per_token(totals)), [2.5, 97.5], axis=0)


def results(ref, cells, arms=ARMS, show=True):
    t = cells.sum(axis=(0, 1))
    us = per_token(t)
    rates = 1e6 / us
    change = gain(us)
    ci = intervals(ref, cells)
    best = np.argmin(us[:-1])
    if show:
        print(
            f"{len(ref)} prompts, {REPEATS} passes. Throughput uses actual output counts."
        )
        print(
            "Arm    Tokens    Seconds   us/token   tokens/s     D gain     95% paired interval"
        )
        for i, key in enumerate(arms):
            comp = (
                f"{change[i]:+9.3f}%   [{ci[0,i]:.3f}, {ci[1,i]:.3f}]%"
                if key != "D"
                else ""
            )
            print(
                f"{key:<5} {t[i,1]:7,d} {t[i,0]/1e9:10.4f} {us[i]:10.3f} {rates[i]:9.2f} {comp}"
            )
        print(
            f"Fastest control {arms[best]}. D throughput {change[-1]:+.3f}% [{ci[0,-1]:.3f}, {ci[1,-1]:.3f}]%."
        )
        for i, s in enumerate(cells.sum(axis=0)):
            print(f"Pass {i+1} gain vs fastest control {gain(per_token(s))[-1]:+.3f}%")
        if arms == DENSE:
            print(
                f"Full projection to D saves {(t[0,0]-t[2,0])/1e9:.6f} seconds ({100*(1-us[-1]/us[0]):.3f}%)."
            )
            print(
                f"Immediate to D saves {(t[1,0]-t[2,0])/1e9:.6f} seconds ({100*(1-us[-1]/us[1]):.3f}%)."
            )
        if arms != STOCK:
            print("Cohort gains against the fastest control in each cohort")
            for tag in dict.fromkeys(c["cohort"] for c in ref):
                group = [i for i, c in enumerate(ref) if c["cohort"] == tag]
                v = per_token(cells[group].sum(axis=(0, 1)))
                print(f"{tag:13s} {len(group):3d} prompts   {gain(v)[-1]:+.3f}%")
    return us, rates, change, ci


def report(path, arms):
    ref, cells, events = audit(path, arms)
    n = sum(int(c["tokens"]) for c in ref)
    if arms != STOCK:
        print(
            f"All {len(ref)*REPEATS*len(arms):,} request traces match the CPU reference. Each method returns {n:,} positions and {50*n:,} ranked pairs per pass."
        )
    else:
        print(
            "Only F, G and D require reference equality. MLX LM uses native sampling without raw score capture."
        )
    _, rates, _, ci = results(ref, cells, arms)
    if arms == DENSE:
        print("Limit    Prompts    G tok/s    P tok/s    D tok/s    D over G")
        for limit in (24, 32, 128):
            mask = np.array([int(c["limit"]) == limit for c in ref])
            group = 1e6 / per_token(cells[mask].sum(axis=(0, 1)))
            print(
                f"{limit:5d} {mask.sum():10d} {group[0]:10.2f} {group[1]:10.2f} {group[2]:10.2f}  {100*(group[2]/group[0]-1):+8.3f}%"
            )
    if arms == STOCK:
        print(
            "Deferred throughput divided by each system's throughput, with fixed-comparison 95% intervals"
        )
        for j, k in enumerate(arms[:-1]):
            low, high = 1 + ci[:, j] / 100
            print(f"{k:<5} {rates[-1]/rates[j]:.4f} [{low:.4f}, {high:.4f}]")
        print("Arm    Reference matches out of 360 requests       Stable over passes")
        print("       scores   tokens     text                   out of 180 prompts")
        for key in arms:
            value = str(events["trace", key]) if key not in ("M", "M4") else "n/a"
            print(
                f"{key:<4} {value:>8} {events['seq',key]:8} {events['text',key]:8} {events['repeat',key]:26}"
            )
        limits = np.array([int(c["limit"]) for c in ref])
        mask = (cells[:, :, :, 1] == limits[:, None, None]).all(axis=(1, 2))
        print(
            f"Common subset reaching the token limit on every path in both passes: {sum(mask)} prompts."
        )
        if mask.any():
            rates = 1e6 / per_token(cells[mask].sum(axis=(0, 1)))
            for k, v in zip(arms, rates):
                print(f"{k:<5} {v:.2f} tokens/s   D throughput ratio {rates[-1]/v:.4f}")
    else:
        print("Arm     Corrections   Discarded   After EOS   CPU recoveries")
        for arm in arms:
            print(
                f"{arm:<5} {events['redraw',arm]:13,} {events['discarded',arm]:11,}"
                f" {events['extra_steps',arm]:11,} {events['fallback',arm]:16,}"
            )
        t = cells.sum(axis=(0, 1))
        print(f"D rescored {t[-1,3]/t[-1,1]:.2f} rows per returned position.")
        print(
            f"P scored {(t[1,2]+t[1,3])/t[1,1]:,.2f} original rows per returned position."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "csv",
        nargs="?",
        type=Path,
        help="check a fresh experiment instead of the release",
    )
    p.add_argument("--study", choices=("controls", "dense", "stock"))
    args = p.parse_args()
    if args.csv is None and (HERE / "SHA256SUMS").is_file():
        for line in (HERE / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            check(
                hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
            )
        print("Release checksums verified.")
    studies = {
        "controls": (ARMS, "timings.csv"),
        "dense": (DENSE, "dense.csv"),
        "stock": (STOCK, "stock.csv"),
    }
    for name in [args.study] if args.study else ["controls"] if args.csv else studies:
        arms, filename = studies[name]
        print("\n" + name.upper())
        report(args.csv or HERE / "results" / filename, arms)


if __name__ == "__main__":
    main()
