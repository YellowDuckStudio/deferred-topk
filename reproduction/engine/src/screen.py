"""Thin interface. The model must outlive the screen. Only one caller at a time per object."""
import ctypes as ct
import hashlib, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = ct.c_void_p
I = ct.c_int
BACKEND = os.environ.get("YDS_BACKEND", "yds")
if BACKEND not in ("stock", "yds", "audit", "prefill", "move", "stockmetal"):
    raise ValueError("unknown CPU backend")
BINDIR = ROOT / "build" / BACKEND
lib = ct.CDLL(str(BINDIR / "screen.dylib"))


def bind(name, args, ret):
    func = getattr(lib, name)
    func.argtypes = args
    func.restype = ret
    return func


create = bind("yds_create", [P, I, I, I, P], P)
ready = bind("yds_ready", [P, I, I, P, P, P, P, I, I], P)
q80 = bind("yds_set_q80", [P], None)
release = bind("yds_free", [P], None)
size = bind("yds_bytes", [P], ct.c_size_t)
pick = bind("yds_pick", [P, P, I, I, I, P, P, P, P], I)


def importance(x):
    a = np.asarray(x, dtype=np.float64)
    u = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    return np.sqrt(np.mean(u * u, axis=0))


class Screen:
    def __init__(
        self,
        weights,
        d,
        v,
        bits=-4,
        energy=None,
        k=50,
        parts=48,
        dual=False,
        bank=None,
        route=1,
        quant=False,
    ):
        if energy is not None:
            energy = np.ascontiguousarray(energy, "d")
            if energy.shape != (d,) or not np.isfinite(energy).all() or (energy < 0).any():
                raise ValueError("feature profile")
        self.v = v
        if bank:
            with np.load(bank, allow_pickle=False) as f:
                if not quant:
                    rows = np.ctypeslib.as_array(
                        ct.cast(weights, ct.POINTER(ct.c_uint16)), shape=(v, d)
                    )
                if quant:
                    rows = np.ctypeslib.as_array(
                        ct.cast(weights, ct.POINTER(ct.c_uint8)), shape=(v, d // 32, 34)
                    )
                if hashlib.sha256(rows).hexdigest() != str(f["weight_sha256"]):
                    raise ValueError("bank for a different model")
                self.data = []
                for name, shape, dtype in [
                    ("code", (v, d // 2), "u1"),
                    ("meta", (v, 6), "f"),
                    ("transform", (d, d), "d"),
                    ("mean", (d,), "d"),
                ]:
                    a = f[name]
                    if name == "meta" and a.shape == (v, 4):
                        if route != 3:
                            raise ValueError("early bank has no group certificate")
                        a = np.pad(a, ((0, 0), (0, 2)))
                    if a.shape != shape or a.dtype != np.dtype(dtype) or not a.flags.c_contiguous:
                        raise ValueError(name)
                    if dtype != "u1" and not np.isfinite(a).all():
                        raise ValueError(name)
                    self.data.append(a)
                self.ctx = ready(
                    weights, d, v, *(a.ctypes.data for a in self.data), int(f["L"]), route
                )
        else:
            self.ctx = create(weights, d, v, bits, None if energy is None else energy.ctypes.data)
        if not self.ctx:
            raise ValueError((d, v, bits))
        if quant:
            q80(self.ctx)
        self.k = k
        self.parts = parts
        self.dual = dual
        self.bits = bits
        self.ids = np.empty(k, "i")
        self.values = np.empty(k, "f")
        self.counts = np.zeros(4, "i")
        self.out = (self.ids.ctypes.data, self.values.ctypes.data, self.counts.ctypes.data)
        self.nbytes = size(self.ctx)

    def __call__(self, x, upper=None):
        if upper is not None:
            if (
                upper.shape != (4 * self.v + 2,)
                or upper.dtype != np.float32
                or not upper.flags.c_contiguous
            ):
                raise ValueError("audit buffer")
            upper = upper.ctypes.data
        status = pick(self.ctx, x, self.k, self.parts, int(self.dual), *self.out, upper)
        if status:
            raise RuntimeError(f"screen failed {status}")
        return self.values, self.ids

    def free(self):
        if self.ctx:
            release(self.ctx)
            self.ctx = None
