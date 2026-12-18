"""Fit a reversible metric, quantize once, reduce residual correlations to scalar costs."""
import os

# Match the floating-point reduction order of the measured preparation on this build.
os.environ["OPENBLAS_NUM_THREADS"] = "6"
import numpy as np, time, sys, json, hashlib, ctypes as ct
from runtime import ROOT, Engine, api, P, I, tensor

prep = ct.CDLL(str(ROOT / "precompute.dylib"))
encode = api(prep, "yds_encode", [I, P, I, I, P, P, P, P, P], None)
bounds = api(prep, "bounds", [P, I, I, I, I, P], None)
ptr = lambda x: x.ctypes.data


def fit(h, w):
    # X and W are row vectors. Normalize each calibration state to unit norm.
    d = h.shape[1]
    H = h.astype("d")
    H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-20)
    C = H.T @ H / len(H)
    C = 0.64 * C + 0.36 * np.diag(np.diag(C))
    ev, U = np.linalg.eigh(C)
    S = (U * np.sqrt(np.maximum(ev, 1e-13))) @ U.T
    b = np.zeros((d, d), "d")
    u = np.zeros(d, "d")
    for a in np.array_split(w, 32):
        if a.ndim == 3:
            scales = a[:, :, :2].copy().view("<f2").astype("d")
            a = (scales * a[:, :, 2:].view("i1")).reshape(len(a), -1)
        else:
            a = (a.astype("u4") << 16).view("f").astype("d")
        u += a.sum(0)
        b += a.T @ a
    mu = u / len(w)
    b = b / len(w) - np.outer(mu, mu)
    ev, V = np.linalg.eigh(S @ b @ S)
    # A A^T approximates the positive solution of M Cov(W) M = C.
    A = S @ (V * (np.maximum(ev, 0.0) + 0.02 * ev.mean()) ** (-0.25))
    # Mix the principal coordinates to avoid mapping outliers to a few symbols.
    Q, _ = np.linalg.qr(np.random.default_rng(873).standard_normal((d, d)))
    A = np.ascontiguousarray(A @ Q)
    T = np.ascontiguousarray(np.linalg.inv(A))
    check = np.linalg.norm(A @ T - np.eye(d))
    kappa = np.linalg.norm(A) * np.linalg.norm(T)
    if not (check < 1.0e-8 and kappa < 16384):
        raise ArithmeticError((check, kappa))
    return mu, A, T, check, kappa


def constants(meta, sums, j=2, f=1.31):
    # L=16; top L nonnegative cross-products dominate the needed top L-1.
    L = 4 << j
    r2 = meta[:, 1] ** 2
    gram_margin = 2.5e-4 * r2.max() + 1.0e-9
    a = (r2 + sums[:, 2 * j]) / L + gram_margin
    b = sums[:, 2 * j + 1] / L + gram_margin
    t = np.median(meta[:, 1]) * f
    if not np.isfinite(t) or t <= 0:
        raise ValueError("degenerate residual vectors")
    m = np.stack(
        [
            meta[:, 0],
            meta[:, 1],
            meta[:, 2],
            meta[:, 3],
            (r2 + 2 * b) / (2 * t) + t / 2,
            a / (2 * t),
        ],
        axis=1,
    ).astype("f")
    m[:, 1:] = np.nextafter(m[:, 1:] * (1.0 + 2.0e-6) + 2.0e-10, np.float32(np.inf))
    if not np.isfinite(m).all():
        raise ValueError("invalid bank")
    return m, L, float(t), float(gram_margin)


def prepare(name, seed_only=False):
    if seed_only and name != "gemma":
        raise ValueError("The small setup was tested only with Gemma")
    net = name.split("_")[0]
    quant = name.endswith("_q8")
    engine = Engine(net, dtype="q8_0" if quant else "bf16", kernel=1, head=None)
    v, d = engine.v, engine.d
    h = np.load(ROOT / f"cache/{net}_train.npy")
    fmt = 8 if quant else 30
    target = tensor(engine.ctx, b"output.weight", fmt, d, v) or tensor(
        engine.ctx, b"token_embd.weight", fmt, d, v
    )
    if not target or v % 16:
        raise ValueError("unsupported matrix")
    if quant:
        w = np.ctypeslib.as_array(ct.cast(target, ct.POINTER(ct.c_uint8)), shape=(v, d // 32, 34))
    else:
        w = np.ctypeslib.as_array(ct.cast(target, ct.POINTER(ct.c_uint16)), shape=(v, d))
    start = time.perf_counter()
    digest = hashlib.sha256(w).hexdigest()
    mean, A, T, check, kappa = fit(h, w)
    t1 = time.perf_counter()
    bank = np.empty((v, d // 2), "u1")
    meta = np.empty((v, 4), "d")
    res = None if seed_only else np.empty((v, d), "f")
    encode(
        d, ptr(w), fmt, v, ptr(mean), ptr(A), ptr(bank), ptr(meta), None if seed_only else ptr(res)
    )
    engine.close()
    t2 = time.perf_counter()
    print(
        name,
        "fit",
        t1 - start,
        "encode",
        t2 - t1,
        "product",
        kappa,
        "max radius",
        meta[:, 1].max(),
        flush=True,
    )
    if seed_only:
        # Ordinary intervals require no pairwise residual statistics.
        m = meta.astype("f")
        m[:, 1:] = np.nextafter(m[:, 1:] * (1.0 + 2.0e-6) + 2.0e-10, np.float32(np.inf))
        if not np.isfinite(m).all():
            raise ValueError("invalid bank")
        L, t, margin = 16, None, None
        name += "_early"
        t3 = t2
    else:
        # Stream the residual Gram matrix by block. No V x V file or allocation.
        sums = np.empty((v, 11), "d")
        bounds(ptr(res), v, d, 0, v, ptr(sums))
        del res
        t3 = time.perf_counter()
        m, L, t, margin = constants(meta, sums)
    path = ROOT / f"cache/{name}_bank.npz"
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez(out, code=bank, meta=m, transform=T, mean=mean, L=L, weight_sha256=digest)
    tmp.replace(path)
    log = dict(
        name=name,
        v=v,
        d=d,
        condition_fro=float(kappa),
        inverse_error=float(check),
        rows=len(h),
        weight_sha256=digest,
        group=L,
        t=t,
        gram_margin=margin,
        fit_s=t1 - start,
        encode_s=t2 - t1,
        gram_s=t3 - t2,
        total_s=time.perf_counter() - start,
        bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    print(log, flush=True)
    (ROOT / f"results/{name}_preparation.json").write_text(json.dumps(log, indent=2) + "\n")
    if not seed_only and os.getenv("YDS_DEBUG") == "1":
        np.savez(ROOT / f"cache/{name}_tune.npz", sums=sums, meta=meta, A=A)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="*")
    p.add_argument("--seed-only", action="store_true")
    a = p.parse_args()
    for name in a.jobs or ["gemma"]:
        if name not in ("gemma", "gemma_q8"):
            p.error("unrecognized preparation target")
        prepare(name, a.seed_only)
