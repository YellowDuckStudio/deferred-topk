"""Gemma 3 270M top-50 decoding on Apple silicon, with a full-projection baseline."""

import argparse
import ctypes as ct
from dataclasses import dataclass
import functools
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from threading import Lock
from time import perf_counter_ns

if sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit(
        "This decoder requires Apple silicon. Run compare.py for the portable results check."
    )

if __package__:
    from .index import design, loadweights, require, check_file, TOKENIZER_HASH
else:
    from index import design, loadweights, require, check_file, TOKENIZER_HASH

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
P, I, S = ct.c_void_p, ct.c_int, ct.c_char_p
DEMO = "At the edge of the forest"
EXPECTED = "d73c6fc1e0f436b305700bc06dd3303189fe5c3bfb59b982ac4d7f97466ed17a"


@functools.lru_cache(maxsize=1)
def native():
    """Compile once per process. The loaded library survives temporary-file cleanup."""
    with tempfile.TemporaryDirectory(prefix="deferred-topk-") as temp:
        path = Path(temp) / "decoder.dylib"
        subprocess.run(
            [
                "/usr/bin/clang++",
                "-O3",
                "-std=c++20",
                "-mmacosx-version-min=15.0",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fobjc-arc",
                "-dynamiclib",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-fblocks",
                str(HERE / "decoder.mm"),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    for name, inputs, output in (
        ("gemma_open", [S, S, S, P, P, P, P], P),
        ("gemma_close", [P], None),
        ("gemma_frames", [P], P),
        ("gemma_run", [P, P, I, I, I, I, I], I),
        ("rank_draws", [P, P, I, P], I),
        ("request_priority", [], I),
    ):
        fn = getattr(lib, name)
        fn.argtypes = inputs
        fn.restype = output
    return lib


def pointers(arrays):
    require(all(a.flags.c_contiguous for a in arrays), "unexpected array layout")
    return (P * len(arrays))(*(a.ctypes.data for a in arrays))


@dataclass(frozen=True)
class Completion:
    text: str
    tokens: np.ndarray
    ids: np.ndarray
    scores: np.ndarray
    elapsed_ns: int
    corrections: int
    dense_recovery: bool

    @property
    def trace(self):
        """Hash each position's 50 int32 IDs followed by its 50 float32 logits."""
        rows = np.concatenate((self.ids, self.scores.view(np.int32)), axis=1)
        return hashlib.sha256(rows.tobytes()).hexdigest()


def sample(lib, rows, uniforms):
    """Apply the host draws to the verified ranks. Resolve near ties with NumPy."""
    ids = rows[:, 28:78]
    values = rows[:, 78:128].view(np.float32)
    tokens = np.empty(len(rows), dtype=np.int32)
    if lib.rank_draws(
        ids.ctypes.data, uniforms.ctypes.data, len(rows), tokens.ctypes.data
    ):
        require(np.isfinite(values).all(), "nonfinite score")
        for j, (scores, draw) in enumerate(zip(values, uniforms)):
            cdf = np.cumsum(np.exp(scores.astype(np.float64) - float(scores[0])))
            pos = min(49, np.searchsorted(cdf, cdf[-1] * draw, side="right"))
            tokens[j] = ids[j, pos]
    return tokens


class Decoder:
    """Own a serial Metal queue. Use the context manager for deterministic cleanup."""

    def __init__(self, model):
        self.lock = Lock()
        self.handle = None
        folder = Path(model).expanduser()
        tokenizer = folder / "tokenizer.json"
        check_file(tokenizer, TOKENIZER_HASH)
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        weights, norms, emb = loadweights(folder)
        self.lib = native()
        tables = design(emb)
        index = [tables[name] for name in ("T", "first", "second", "rows")]
        sizes = ((464, 640), (262144, 48), (262144, 192), (262144,))
        types = ("f", "u1", "u1", "i")
        require(
            all(
                a.shape == size and a.dtype == dtype
                for a, size, dtype in zip(index, sizes, types)
            ),
            "index dimensions",
        )
        require(
            np.isfinite(index[0]).all()
            and np.array_equal(np.sort(index[-1]), np.arange(262144)),
            "invalid draft index",
        )
        programs = [
            (HERE / f"{name}.metal").read_bytes()
            for name in ("transformer", "draft", "check")
        ]
        self.handle = self.lib.gemma_open(
            *programs,
            pointers(weights),
            pointers(norms),
            emb.ctypes.data,
            pointers(index),
        )
        if not self.handle:
            raise RuntimeError(
                "Metal initialization failed. Check the device and compiler diagnostics."
            )
        buf = self.lib.gemma_frames(self.handle)
        self.frames = np.ctypeslib.as_array(
            ct.cast(buf, ct.POINTER(ct.c_int32)), shape=(128, 128)
        )

    def close(self):
        with self.lock:
            if self.handle:
                self.lib.gemma_close(self.handle)
                self.handle = self.frames = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def generate(self, prompt, seed=42, limit=24, *, dense=False):
        """Return an independent copy of every verified rank and raw FP32 logit."""
        with self.lock:
            require(self.handle, "decoder is closed")
            require(isinstance(prompt, str), "prompt must be text")
            require(
                isinstance(limit, int) and 1 <= limit <= 128,
                "output limit must be 1 to 128",
            )
            rng = np.random.default_rng(seed)
            start = perf_counter_ns()
            x = np.asarray(
                [2] + self.tokenizer.encode(prompt, add_special_tokens=False).ids,
                dtype=np.int32,
            )
            require(1 <= len(x) <= 128, "input exceeds 128 tokens including BOS")
            draws = rng.random(limit)
            rows = self.frames[:limit]
            rows[:, 4].view(np.float32)[:] = draws
            begin = token = corrections = 0
            deferred = not dense
            while True:
                status = self.lib.gemma_run(
                    self.handle,
                    x.ctypes.data,
                    len(x),
                    limit,
                    begin,
                    token,
                    int(deferred),
                )
                if status < 0:
                    raise RuntimeError(f"Metal execution failed with code {status}")
                if status or rows[begin:, 1].any():
                    # The standalone runtime can reproject on the same GPU without
                    # loading the CPU library. Never emit a failed dense result.
                    if not deferred:
                        raise RuntimeError("Full projection failed its safety checks")
                    deferred = False
                    begin = token = 0
                    continue
                selected = sample(self.lib, rows, draws)
                stop = np.flatnonzero(selected == 1)
                n = int(stop[0] + 1) if len(stop) else limit
                mismatch = np.flatnonzero(
                    selected[begin : n - 1] != rows[begin : n - 1, 0]
                )
                if not len(mismatch):
                    text = self.tokenizer.decode(
                        selected[:n].tolist(), skip_special_tokens=True
                    )
                    ids = rows[:n, 28:78].copy()
                    scores = rows[:n, 78:128].view(np.float32).copy()
                    elapsed = perf_counter_ns() - start
                    return Completion(
                        text,
                        selected[:n].copy(),
                        ids,
                        scores,
                        elapsed,
                        corrections,
                        not dense and not deferred,
                    )
                # A divergent input invalidates only the states that follow it.
                begin += int(mismatch[0]) + 1
                token = int(selected[begin - 1])
                corrections += 1
                if deferred and corrections >= 3:
                    deferred = False
                    begin = token = 0


def same(a, b):
    require(
        a.trace == b.trace and np.array_equal(a.tokens, b.tokens) and a.text == b.text,
        "full and deferred rankings or continuations differ",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="local directory for the pinned checkpoint",
    )
    parser.add_argument("prompt", nargs="?", default=DEMO)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the saved example and compare both paths",
    )
    args = parser.parse_args()
    with Decoder(args.model) as model:
        if args.check:
            demo = model.generate(DEMO)
            require(
                demo.trace == EXPECTED and not demo.dense_recovery,
                "demo trace or recovery mismatch",
            )
            same(demo, model.generate(DEMO, dense=True))
            print("Saved CPU example and full GPU projection matched.")
        answer = model.generate(args.prompt, args.seed, args.tokens)
        if args.check:
            same(
                answer, model.generate(args.prompt, args.seed, args.tokens, dense=True)
            )
            print(
                "All returned top-50 lists and sampled tokens matched full projection."
            )
        print(answer.text)
        print(
            f"{len(answer.tokens)} tokens, {answer.corrections} corrections, dense recovery {answer.dense_recovery}"
        )
        print(f"Ranked score SHA-256 {answer.trace}")


if __name__ == "__main__":
    main()
