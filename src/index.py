"""Rebuild the four-bit index from the pinned Gemma checkpoint and training statistics."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
import numpy as np

V = 262144
WIDTHS = (80, 384)
MODEL_HASH = "abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5"
TOKENIZER_HASH = "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c"
CAL_HASH = "30c2b419cc6f1b398cd5eb8c7bb32c950016b1d8b0d6f0324a8acba349de5f25"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_file(path, digest):
    with open(path, "rb") as handle:
        require(
            hashlib.file_digest(handle, "sha256").hexdigest() == digest,
            f"Unexpected contents of {path}. Check the model revision and repository files.",
        )


def loadweights(base):
    """Read the fixed BF16 checkpoint directly. Gemma stores RMS gains minus one."""
    check_file(Path(base) / "model.safetensors", MODEL_HASH)
    path = Path(base) / "model.safetensors"
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        info = json.loads(f.read(n))
    backing = np.memmap(path, mode="r", dtype="<u2", offset=8 + n)

    def tensor(name):
        h = info["model." + name + ".weight"]
        a, b = h["data_offsets"]
        require(h["dtype"] == "BF16" and 0 <= a < b <= backing.nbytes, "tensor format")
        return backing[a // 2 : b // 2].reshape(*h["shape"])

    w = []
    norms = []
    for l in range(18):

        def get(q):
            return tensor(f"layers.{l}." + q)

        for k in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            w.append(get(k))
        for k in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ):
            norms.append(get(k))
    norms.append(tensor("norm"))
    return (
        w,
        [(n.astype("u4") << 16).view("f") + np.float32(1) for n in norms],
        tensor("embed_tokens"),
    )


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


def norms(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def dense(w):
    return (w.astype("u4") << 16).view("f")


def basis(raw, c):
    # Compute the centered vocabulary covariance in double precision.
    b = np.zeros((640, 640), dtype="d")
    mu = np.zeros(640, dtype="d")
    for h in np.array_split(raw, 32):
        y = dense(h).astype("d")
        b += gemm(y.T, y)
        mu += y.sum(0)
    mu /= len(raw)
    b = b / len(raw) - np.outer(mu, mu)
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


def design(raw):
    """Statistics are the upper triangle of the second moment and top-100 frequencies.
    These arrays describe the fit set only. No prompt or state is needed at runtime.
    """
    source = Path(__file__).with_name("calibration.npz")
    check_file(source, CAL_HASH)
    with np.load(source, allow_pickle=False) as fit:
        tri = np.triu_indices(640)
        c = np.empty((640, 640), "d")
        c[tri] = fit["upper"]
        c[tri[::-1]] = c[tri]
        count = fit["counts"].astype(np.int64)
    require(len(count) == V and count.sum() == 28593 * 100, "calibration coverage")
    w = dense(raw)
    gen = np.random.default_rng(493)
    strata = np.argsort(-count + gen.random(V)).reshape(32, -1)
    order = np.stack([gen.permutation(s) for s in strata]).T.ravel().astype(np.int32)
    mu, f, sigma, inv = basis(raw, c)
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
