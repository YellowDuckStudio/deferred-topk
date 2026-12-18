"""Four-bit encoding, coordinate descent and congruence factors. Fitting uses training states only."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["YDS_BACKEND"] = "stock"
import hashlib, ctypes as ct
from records import BASE as base, require, sha
from runtime import Engine
import numpy as np

lib = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
P = ct.c_void_p
I = ct.c_int
D = ct.c_double


def gemm(X, Y):
    if X.ndim != 2 or Y.ndim != 2:
        return X @ Y
    a, b = X.shape
    b2, c = Y.shape
    require(
        b == b2 and X.dtype == Y.dtype and X.dtype in (np.double, np.float32),
        "matrix shapes or precision",
    )
    result = np.empty((a, c), dtype=X.dtype)
    cast = D if X.dtype == np.double else ct.c_float
    fn = lib.cblas_dgemm if cast == D else lib.cblas_sgemm

    def mat(M):
        if M.flags["C_CONTIGUOUS"]:
            return M, 111, M.shape[1]
        if M.flags["F_CONTIGUOUS"]:
            return M, 112, M.shape[0]
        return np.ascontiguousarray(M), 111, M.shape[1]

    X, tx, lx = mat(X)
    Y, ty, ly = mat(Y)
    fn(
        101,
        tx,
        ty,
        a,
        c,
        b,
        cast(1.0),
        P(X.ctypes.data),
        lx,
        P(Y.ctypes.data),
        ly,
        cast(0.0),
        P(result.ctypes.data),
        c,
    )
    return result


encode = ct.CDLL(str(base / "precompute.dylib")).yds_encode
encode.argtypes = [I, P, I, I, P, P, P, P, P]
encode.restype = None


def code(w, mu, A):
    n, d = w.shape
    A = np.ascontiguousarray(A, dtype="d")
    c = np.empty((n, d // 2), "u1")
    m = np.empty((n, 4), "d")
    e = np.empty((n, d), "f")
    require(
        w.dtype == np.uint16
        and mu.dtype == np.double
        and A.shape == (d, d)
        and w.flags.c_contiguous,
        "row layout",
    )
    encode(
        d,
        w.ctypes.data,
        30,
        n,
        mu.ctypes.data,
        A.ctypes.data,
        c.ctypes.data,
        m.ctypes.data,
        e.ctypes.data,
    )
    return c, m, e


def norms(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def weights(model="gemma"):
    v, d = 262144, 640
    e = Engine(model, dtype="bf16", kernel=0, head=None)
    try:
        w = np.ctypeslib.as_array(ct.cast(e.w, ct.POINTER(ct.c_uint16)), shape=(v, d)).copy()
        require(
            sha(w) == "a0486dfa18144a056be1fc9856089b3aa8a93d896d7d2bf899101e93a49fa0cb",
            "embedding digest",
        )
        return w
    finally:
        e.close()


def dense(w):
    return (w.astype("u4") << 16).view("f")


def eigen(x, p):
    t, U = np.linalg.eigh(x)
    return (U * np.maximum(t, 1.0e-14) ** p) @ U.T


def factors(H, w, ridge=0.0001):
    d = H.shape[1]
    C = H.T @ H / len(H)
    require(np.linalg.eigvalsh(C)[0] > 1e-14, "state moment is positive definite")
    S = eigen(C, 0.5)
    B = np.zeros_like(S)
    u = np.zeros(d)
    for h in np.array_split(w, 32):
        y = dense(h).astype("d")
        B += gemm(y.T, y)
        u += y.sum(0)
    u /= len(w)
    B = B / len(w) - np.outer(u, u)
    t, V = np.linalg.eigh(S @ B @ S)
    require(t[0] > 1e-17, "weight spectrum is positive")
    fac = S @ V
    sig = np.sqrt(np.maximum(t, 1e-17) + t.mean() * ridge)
    return u, fac, sig, B, C


def hadamard(d):
    if d == 1024:
        h = np.ones((1, 1))
        for _ in range(10):
            h = np.kron(h, np.array([[1.0, 1.0], [1.0, -1.0]]))
        return h / 32
    require(d == 640, "supported width")
    n = np.arange(19)
    z = (n[:, None] - n[None, :]) % 19
    h = np.ones((20, 20))
    h[1:, 1:] = np.where(z == 0, 0, np.where(np.isin(z, n**2 % 19), 1, -1)) - np.eye(19)
    for _ in range(5):
        h = np.kron(h, np.array([[1.0, 1.0], [1.0, -1.0]]))
    require(np.array_equal(h.T @ h, d * np.eye(d)), "Hadamard construction")
    return h / np.sqrt(d)


def unpack(C):
    d = 2 * C.shape[1]
    f = C.reshape(-1, d // 32, 16)
    return np.concatenate((f & 15, f >> 4), axis=-1).reshape(-1, d).astype("d") - 7.5


def common(c, m, T, mu, G=None):
    m = m.astype("f")
    m[:, 1:] = np.nextafter(m[:, 1:] * (1.0 + 2.0e-6) + 2.0e-10, np.float32(np.inf))
    t = np.ascontiguousarray(T, dtype="f")
    g = np.ascontiguousarray(G if G is not None else np.zeros_like(t), dtype="f")
    require(
        np.isfinite(m).all() and np.isfinite(t).all() and np.isfinite(g).all(), "nonfinite index"
    )
    return dict(code=c, meta=m, transform=t, mean=mu.astype("f"), guard=g)


def coding_basis(F, sigma, gamma, split, normalize):
    """Singular directions are columns of F, in descending spectral order."""
    d = len(sigma)
    b = np.ones(d)
    A = np.zeros((d, d))
    for section in [slice(0, split), slice(split, d)] if split else [slice(None)]:
        z = sigma[section]
        n = len(z)
        if normalize:
            b[section] = np.sqrt(n / np.sum(z ** (2 - 2 * gamma)))
        if split:
            rotation = np.linalg.qr(np.random.default_rng(1993).standard_normal((n, n)))[0]
        else:
            rotation = hadamard(d).T
        A[:, section] = (F[:, section] * (b[section] * z ** (-gamma))) @ rotation
    T = np.linalg.inv(A)
    G = (sigma ** (gamma / 2) / np.sqrt(b))[:, None] * np.linalg.inv(F)
    return A, T, G


def tighten(q, m, e, L, k, passes):
    # This step proposes discrete codes only. Bounds below use the actual stored
    # parameters and are recomputed independently of this float32 gradient.
    v, d = e.shape
    gram = np.ascontiguousarray(gemm(L, L.T), dtype="f")
    gram[:k, k:] = 0
    gram[k:, :k] = 0
    fn = ct.CDLL(str(base / "refine.dylib")).refine_rows
    fn.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 4
    fn.restype = ct.c_int
    require(
        fn(d, v, k, passes, e.ctypes.data, gram.ctypes.data, q.ctypes.data, m.ctypes.data) == 0,
        "refinement",
    )


def build(w, mu, A, T, G=None, k=0, passes=0):
    """All residuals refer to widened copies of the actual stored FP32 matrices."""
    v, d = w.shape
    c, m, e = code(w, mu, A)
    mu = mu.astype("f").astype("d")
    T = T.astype("f").astype("d")
    if G is not None:
        G = G.astype("f").astype("d")
    metric = T if G is None else G
    R = np.linalg.inv(metric)
    require(np.linalg.norm(R @ metric - np.eye(d)) < 1e-9, "inverse error")
    L = T @ R
    if passes:
        tighten(c, m, e, L, k or d, passes)
    del e
    final = np.empty(v)
    for i in range(0, v, 4096):
        a = slice(i, i + 4096)
        q = unpack(c[a]) * m[a, :1]
        zh = gemm(dense(w[a]).astype("d") - mu, R)
        if k:
            # G0 = diag(I,3I) G. Inverting it divides trailing errors by 3.
            delta = zh - gemm(q[:, :k], L[:k])
            final[a] = norms(delta - gemm(q[:, k:], L[k:]))
            delta[:, k:] /= 3.0
            m[a, 1] = norms(delta)
        else:
            m[a, 1] = norms(zh - gemm(q, L))
    data = common(c, m, T, mu, G)
    if k:
        require(0 < k < d and k % 64 == 0, "tile width")
        data["scales"] = np.where(np.arange(d) < k, 1.0, 9.0).astype("f")
        data["code"] = np.concatenate((c[:, : k // 2].ravel(), c[:, k // 2 :].ravel())).reshape(
            c.shape
        )
        data["extra"] = np.nextafter(
            (final * (1 + 2.0e-6) + 2.0e-10).astype("f"), np.float32(np.inf)
        )
    return data


def digest(bank):
    h = hashlib.sha256()
    for name in sorted(bank):
        h.update(name.encode())
        h.update(bank[name].tobytes())
    return h.hexdigest()


def coefficients(index, rows):
    """Unpack only the requested tile, independently of the search kernel."""
    v = index["code"].shape[0]
    d = index["transform"].shape[0]
    if "scales" not in index:
        q = index["code"][rows]
    else:
        k = 448 if d == 640 else 704
        z = index["code"].ravel()
        a = z[: v * k // 2].reshape(v, k // 2)[rows]
        b = z[v * k // 2 :].reshape(v, (d - k) // 2)[rows]
        q = np.concatenate((a, b), axis=1)
    return unpack(q) * index["meta"][rows, :1]


def power(M, p):
    s, V = np.linalg.eigh((M + M.T) * 0.5)
    require(s[0] > 0, "positive definite factor required")
    return (V * s**p) @ V.T


def optimal(E, C):
    a = power(C, 0.5)
    b = power(C, -0.5)
    M = b @ power(a @ E @ a, 0.5) @ b
    require(
        np.linalg.norm(M @ C @ M - E, "fro") < 1e-7 * np.linalg.norm(E, "fro"), "metric equation"
    )
    return M / np.trace(M @ C)


def radius_product(E, C, G):
    """Mean square Cauchy radius under uniform row and independent calibration state."""
    M = G.T @ G
    return float(np.trace(E @ np.linalg.inv(M)) * np.trace(M @ C))


def residuals(w, index, k, block=8192):
    T = index["transform"].astype("d")
    mu = index["mean"].astype("d")
    for j in range(0, len(w), block):
        a = slice(j, j + block)
        h = coefficients(index, a)
        early = dense(w[a]).astype("d") - mu - gemm(h[:, :k], T[:k])
        yield a, early, early - gemm(h[:, k:], T[k:])


def empirical(w, index, k, C):
    """Fit both empirical metrics and represent them by one projection and diagonal weights."""
    v, d = w.shape
    require(k == (448 if d == 640 else 704), "spectral split")
    E = [np.zeros((d, d)), np.zeros((d, d))]
    for _, r1, r2 in residuals(w, index, k):
        E[0] += gemm(r1.T, r1) / v
        E[1] += gemm(r2.T, r2) / v
    P, Q = [optimal(A, C) for A in E]
    Qi = power(Q, -0.5)
    W = Qi @ P @ Qi
    scales, U = np.linalg.eigh((W + W.T) * 0.5)
    scales = scales[::-1].astype("f")
    require(scales.min() > 0, "positive diagonal")
    G = (U[:, ::-1].T @ power(Q, 0.5)).astype("f")
    g = G.astype("d")
    pair = (np.sqrt(scales.astype("d"))[:, None] * g, g)
    old = index["guard"].astype("d")
    if not old.any():
        old = index["transform"].astype("d")
    initial = (np.sqrt(index["scales"].astype("d"))[:, None] * old, old)
    info = []
    S = power(C, 0.5)
    for name, A, H, H0 in zip(("prefix", "complete"), E, pair, initial, strict=True):
        minimum = float(np.trace(power(S @ A @ S, 0.5)) ** 2)
        achieved = radius_product(A, C, H)
        before = radius_product(A, C, H0)
        require(abs(achieved / minimum - 1) < 1e-7, "metric optimum")
        info.append(dict(stage=name, initial=before, minimum=minimum, implemented=achieved))
    R1, R2 = (np.linalg.inv(a) for a in pair)
    for a, r1, r2 in residuals(w, index, k):
        for z, R, dest in [(r1, R1, index["meta"][:, 1]), (r2, R2, index["extra"])]:
            length = norms(gemm(z, R))
            dest[a] = np.nextafter(
                (length * (1 + 2.0e-6) + 2.0e-10).astype("f"), np.float32(np.inf)
            )
    index.update(guard=G, scales=scales)
    return info
