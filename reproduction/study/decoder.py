"""Gemma 3 270M Metal generation and standalone top-50 selection, one caller at a time."""
import os

os.environ["YDS_BACKEND"] = "move"
import json
from records import HERE, BASE, DATA, require, sha
from plan import STAGED
from runtime import api, ct, P, I, np, cpu, lib, top, CAL
from hybrid import Hybrid, device, buffer, release, idle

SPECS = json.loads((HERE / "specs.json").read_text())
fork = api(device, "fork_index", [P] * 8, P)
duplicate = api(device, "yds_copy", [P], P)
full_copy = api(device, "yds_full_copy", [P], P)
measure = api(device, "yds_eval_head", [P, P, I, I, P], I)
reference = api(lib, "yds_dense_audit", [P, P, P], I)
api(cpu, "yds_prompt_binding", [P, I, I], None)(None, 0, 212)


def make_index(graph, name):
    directory = DATA / "banks"
    with np.load(directory / (name + ".npz"), allow_pickle=False) as file:
        cols = ["code", "meta", "transform", "mean", "guard"]
        sizes = [(262144, 320), (262144, 4), (640, 640), (640,), (640, 640)]
        if name in STAGED:
            cols.append("extra")
            sizes.append((262144,))
            cols.append("scales")
            sizes.append((640,))
        arrays = [np.ascontiguousarray(file[k]) for k in cols]
        for j, (a, size) in enumerate(zip(arrays, sizes)):
            require(
                a.shape == size
                and a.dtype == ("u1" if j == 0 else "f")
                and np.isfinite(a).all(),
                (name, cols[j]),
            )
        if name in STAGED:
            require(np.all(arrays[-1] > 0), "positive metric weights")
        # Detect a stale or damaged index before using its row bounds.
        import hashlib
        from records import read

        h = hashlib.sha256()
        for key, value in sorted(zip(cols, arrays)):
            h.update(key.encode())
            h.update(value.tobytes())
        expected = next(
            r["sha256"] for r in read(directory / "index.csv") if r["bank"] == name
        )
        require(h.hexdigest() == expected, "index checksum")
        ptrs = [a.ctypes.data for a in arrays]
        if not np.any(arrays[4]):
            ptrs[4] = None
        if len(ptrs) == 5:
            ptrs.extend([None, None])
        g = fork(graph, *ptrs)
        require(g, (name, "device index"))
        return g


def run(h, prompt, seed, limit):
    r, text = h.run(prompt, seed, limit)
    idle(h.ctx)
    r["seq_sha"] = sha(r.pop("seq").encode())
    r["text_sha"] = sha(text.encode())
    return r


def evaluate(h, x, prefix=8):
    require(
        x.dtype == np.float32
        and x.shape == (len(x), 640)
        and 1 <= len(x) <= 128
        and x.flags.c_contiguous,
        "state shape or layout",
    )
    duration = ct.c_uint64()
    rc = measure(h.g, x.ctypes.data, len(x), prefix, ct.addressof(duration))
    require(rc == 0, ("Metal selection", rc))
    return duration.value


class Decoder:
    """Use as a context manager. Input and output limits match the benchmark."""

    def __init__(self):
        h = Hybrid(**SPECS["g4"])
        try:
            previous = h.g
            h.g = make_index(previous, "proposed")
            release(previous)
            from series import enable

            enable(h, deferred=True)
        except BaseException:
            h.close()
            raise
        self.h = h
        self.full_rows = 0
        self.dense_recoveries = 0

    def close(self):
        if self.h is not None:
            self.h.close()
            self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def generate(self, prompt, seed=42, limit=24):
        require(self.h is not None, "closed")
        require(
            isinstance(prompt, str) and 1 <= limit <= 128,
            "expected a string and a 1 to 128 token limit",
        )
        require(len(self.h.encode(prompt)) <= 128, "prompt too long")
        try:
            return self.h.run(prompt, seed, limit)
        finally:
            idle(self.h.ctx)

    def select(self, state):
        """Return ordered int32 IDs and raw FP32 logits for one Gemma final state."""
        h = self.h
        require(h is not None, "closed")
        require(
            isinstance(state, np.ndarray)
            and state.shape == (640,)
            and state.dtype == np.float32
            and np.isfinite(state).all(),
            "one finite float32[640] state",
        )
        x = np.ascontiguousarray(state)
        f = h.frames[0]
        f[4] = 0
        evaluate(h, x[None])
        self.full_rows = int(f[2])
        if not f[1]:
            return f[28:78].copy(), f[78:128].view("f").copy()
        self.dense_recoveries += 1
        self.full_rows = 262144
        scores = np.empty(262144, "f")
        require(
            reference(h.head.ctx, x.ctypes.data, scores.ctypes.data) == 0
            and np.isfinite(scores).all()
            and top(scores.ctypes.data, *h.fwd) == 0,
            "dense recovery",
        )
        return h.ids.copy(), h.values.copy()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--tokens", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    with Decoder() as engine:
        stats, output = engine.generate(args.prompt, args.seed, args.tokens)
        print(output)
        print(
            json.dumps(
                {k: stats[k] for k in ("tokens", "seeds", "verified", "sha")}, indent=2
            )
        )
