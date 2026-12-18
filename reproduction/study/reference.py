"""Replay the pinned stock CPU build or capture states with its instrumented counterpart."""
import argparse
import json
import sys
import os
from records import DATA, inputs, require, sha, stamp, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cpu", "states", "recover"))
    mode = parser.parse_args().mode
    states = mode == "states"
    os.environ["YDS_BACKEND"] = "audit" if states else "stock"
    from runtime import Engine, ct, np

    cpu = dict(name="gemma", dtype="f32", kernel=0, poll=30, threads=4, prefill=4)
    if mode == "recover":
        prompt, seed, limit = json.load(sys.stdin)
        engine = Engine(**cpu)
        try:
            json.dump(engine.run(prompt, seed, limit), sys.stdout)
        finally:
            engine.close()
        return

    DATA.mkdir(exist_ok=True, parents=True)
    path = DATA / "sample"
    path.mkdir(exist_ok=True)
    rows, texts = inputs()
    settings = (
        dict(name="gemma", head=8, dual=True, kernel=1, threads=13, prefill=11)
        if states
        else cpu
    )
    e = Engine(**settings)
    activations, records = [], []
    try:
        for n, row in enumerate(rows, 1):
            idx = int(row["idx"])
            offset = len(records)
            trace = []

            def observe(engine, step, ptr, ids, values, token):
                block = ids.tobytes() + values.tobytes()
                require(len(block) == 400, "expected ordered int32 IDs then FP32 values")
                trace.append(block)
                if states:
                    activations.append(ct.string_at(ptr, 4 * 640))
                records.append(
                    dict(
                        cohort=row["cohort"],
                        idx=idx,
                        step=step,
                        token=token,
                        rank_sha256=sha(block),
                    )
                )

            result, response = e.run(
                texts[idx], int(row["seed"]), int(row["limit"]), observe=observe
            )
            result.update(
                seq_sha=sha(result["seq"].encode()), text_sha=sha(response.encode())
            )
            require(
                len(records) - offset == result["tokens"]
                and sha(b"".join(trace)) == result["sha"],
                (idx, "trace"),
            )
            if "sha" in row:
                require(stamp(result) == stamp(row), (idx, "reference mismatch"))
            for key in ("plen", "tokens", "sha", "seq_sha", "text_sha"):
                row[key] = result[key]
            if not n % 30:
                print("verified", n, "requests and", len(records), "positions", flush=True)
    finally:
        e.close()
    require(len(records) == sum(r["tokens"] for r in rows), "position count")
    write(path / ("state_reference.csv" if states else "reference.csv"), rows)
    write(path / ("capture.csv" if states else "cpu.csv"), records)
    if states:
        array = np.frombuffer(b"".join(activations), "f").reshape(-1, 640)
        require(
            array.shape == (len(records), 640) and np.isfinite(array).all(), "state array"
        )
        np.save(path / "evaluation.npy", array, allow_pickle=False)
        print("evaluation states", sha(array))


if __name__ == "__main__":
    main()
