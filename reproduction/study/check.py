"""Check one request per cohort on all six paths and force stock CPU recovery."""
from contextlib import ExitStack

from bench_series import ARMS, DENSE, load
from decoder import Decoder, run
from records import cases, require, sha, stamp
from series import clock, priority, recover


def main():
    require(priority() == 0, "scheduling priority")
    rows, texts = cases()
    seen = set()
    with ExitStack() as stack:
        graphs = load(stack, False, {"G": DENSE["G"], **ARMS})
        for row in rows:
            cohort = row["cohort"]
            if cohort in seen:
                continue
            seen.add(cohort)
            args = texts[int(row["idx"])], int(row["seed"]), int(row["limit"])
            for label, graph in graphs.items():
                result = run(graph, *args)
                require(stamp(result) == stamp(row), (row["idx"], label))
            result, text = recover(graphs["D"], *args, clock(), 0, 0)
            result["text_sha"] = sha(text.encode())
            result["seq_sha"] = sha(result["seq"].encode())
            require(stamp(result) == stamp(row), ("CPU recovery", row["idx"]))
            print(f"{cohort} passed all six methods and forced CPU recovery", flush=True)
    require(len(seen) == 6, "cohort coverage")
    with Decoder() as model:
        result, _ = model.generate("At the edge of the forest", seed=42, limit=24)
        require(
            result["sha"] == "d73c6fc1e0f436b305700bc06dd3303189fe5c3bfb59b982ac4d7f97466ed17a",
            "demo trace",
        )
    print("Demo passed")


if __name__ == "__main__":
    main()

