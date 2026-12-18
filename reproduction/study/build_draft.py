"""Build the draft index and the control's optional lookahead table on fit states only."""
from collections import Counter, defaultdict
from pathlib import Path
import ctypes as ct
import time

from records import BASE, DATA, read, require, save, sha
from fit import calibration
from index_math import dense, factors, gemm, norms, weights, np

WIDTHS = (80, 384)
V = 262144
DIRECTORY = DATA / "draft"


def witnesses(w, x):
    """One streaming pass over the training set, at most 160 queries per multiply."""
    eligible = ct.CDLL(str(BASE / "build/move/gemma.dylib")).winners
    eligible.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 3
    eligible.restype = None
    ids = np.empty((len(x), 100), np.int32)
    logits = np.empty_like(ids, dtype=np.float32)
    for i in range(0, len(x), 160):
        subset = slice(i, i + 160)
        scores = gemm(x[subset], w.T)
        eligible(
            len(scores),
            100,
            len(w),
            scores.ctypes.data,
            ids[subset].ctypes.data,
            logits[subset].ctypes.data,
        )
    return ids, logits


def history(ids, values):
    """Preceding token and uniform bin give one vote from each fitting context."""
    v = values[:, :50].astype(np.float64)
    p = np.cumsum(np.exp(v - v[:, :1]), axis=1)
    p /= p[:, -1:]
    z = ids[:, :50]
    records = read(DATA / "additional.csv") + [
        r for r in read(DATA / "diverse/cal.csv") if r["group"] == "fit"
    ]
    contexts = defaultdict(list)
    i = 5120
    for record in records:
        n = int(record["tokens"])
        u = np.random.default_rng(int(record["seed"])).random(n)
        pick = np.sum(p[i : i + n] <= u[:, None], axis=1)
        path = z[i + np.arange(n), pick]
        for j, token in enumerate(path[:-1]):
            contexts[int(token)].append(i + j + 1)
        i += n
    require(i == len(z), "forecast fit coverage")
    prior = np.zeros((V, 8, 3), np.float32)
    for token, rows in contexts.items():
        for b in range(8):
            col = np.sum(p[rows] <= (b + 0.5) / 8, axis=1)
            best, count = Counter(z[rows, col]).most_common(1)[0]
            prior[token, b] = best, (count + 0.025) / (len(rows) + 3), len(rows)
    return prior


def basis(x, raw):
    # The draft favors predictable directions in the training distribution.
    u = x.astype(np.float64)
    u /= norms(u)[:, None]
    mu, _, _, b, c = factors(u, raw)
    b = 0.4 * b + 0.6 * np.eye(640) * np.mean(np.diag(b))
    eig, vec = np.linalg.eigh(c)
    root = (vec * np.sqrt(eig)) @ vec.T
    val, rot = np.linalg.eigh(root @ b @ root)
    f = root @ rot[:, ::-1]
    sigma = np.sqrt(np.maximum(val[::-1], 1e-17) + 0.0001 * val.mean())
    return mu.astype(np.float32), f, sigma, np.linalg.inv(f)


def block(w, mu, f, sigma, inv, start, width):
    sl = slice(start, start + width)
    q = np.linalg.qr(
        np.random.default_rng(1993 + start).standard_normal((width, width))
    )[0]
    a = ((f[:, sl] * sigma[sl] ** (-0.5)) @ q).astype(np.float32)
    transform = ((q.T * sigma[sl] ** 0.5) @ inv[sl]).astype(np.float32)
    y = gemm(w, a) - mu @ a
    scale = (2.69 / 7.5) * np.sqrt(np.mean(y * y, axis=1, keepdims=True))
    for _ in range(4):
        code = np.clip(np.rint(y / scale + 7.5), 0, 15)
        levels = code - 7.5
        scale = np.sum(y * levels, axis=1, keepdims=True) / np.sum(
            levels * levels, axis=1, keepdims=True
        )
    code = code.astype(np.uint8).reshape(V, -1, 4)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).reshape(V, -1)
    return transform, packed, scale[:, 0]


def design(raw, x, ids):
    w = dense(raw)
    count = np.bincount(ids.ravel(), minlength=V)
    gen = np.random.default_rng(493)
    strata = np.argsort(-count + gen.random(V)).reshape(32, -1)
    order = np.stack([gen.permutation(s) for s in strata]).T.ravel().astype(np.int32)
    mu, f, sigma, inv = basis(x, raw)
    a, b = WIDTHS
    ta, ca, sa = block(w, mu, f, sigma, inv, 0, a)
    tb, cb, sb = block(w, mu, f, sigma, inv, a, b)
    f32 = f.astype(np.float32)
    residual = norms((gemm(w, f32) - mu @ f32)[:, a:]) * 120
    bias = 4.25 * (residual - 1.5) + 0.1 * np.log1p(count * 0.2)
    meta = np.column_stack((sa, sb, bias, 0.9 * (residual - 1.5))).astype(np.float16)[
        order
    ]
    # Three consecutive vector reads per row, transposed in 128-row tiles.
    words = np.column_stack((ca[order].view(np.uint32), meta.view(np.uint32)))
    first = words.reshape(-1, 128, 3, 4).transpose(0, 2, 1, 3).copy().reshape(V, 12)
    return dict(
        T=np.vstack((ta, tb)), first=first.view(np.uint8), second=cb[order], rows=order
    )


def main():
    start = time.monotonic()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    raw = weights()
    x = calibration("gemma")
    ids, logits = witnesses(dense(raw), x)
    result = design(raw, x, ids)
    prior = history(ids, logits)
    require(all(np.isfinite(a).all() for a in result.values()), "non-finite draft data")
    np.savez(DIRECTORY / "draft.npz", **result)
    np.save(DIRECTORY / "prior.npy", prior)
    save(
        DIRECTORY / "digest.json",
        {k: sha(v) for k, v in dict(result, prior=prior).items()},
    )
    print(
        "Prepared the draft and lookahead tables in %.1f seconds."
        % (time.monotonic() - start)
    )


if __name__ == "__main__":
    main()
