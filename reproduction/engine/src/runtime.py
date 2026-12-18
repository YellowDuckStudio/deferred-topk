"""Batch 1. All output paths use the same tokenizer, draws, tie rule and traces."""
import ctypes as ct
import hashlib, csv, json, os, time
import numpy as np
from tokenizers import Tokenizer
from workload import CAL, sample
from screen import P, I, ROOT, Screen, bind, importance, lib, BINDIR, BACKEND

clock = time.perf_counter_ns
B = ct.CDLL(str(BINDIR / "bridge.dylib"))


def api(lib, name, args, out):
    f = getattr(lib, name)
    f.argtypes = args
    f.restype = out
    return f


libname = api(B, "yds_library", [I], ct.c_char_p)
set_threads = api(B, "set_threads", [P, I, I], None)
import pathlib

for idx in (0, 1):
    file = pathlib.Path(os.fsdecode(libname(idx))).resolve()
    if file.parent != BINDIR.resolve():
        raise RuntimeError(f"Unexpected library {file}")
api(B, "start_backend", [], None)()
load = api(B, "load_engine", [ct.c_char_p] + [I] * 6, P)
free = api(B, "free_engine", [P], None)
clear = api(B, "reset_engine", [P], None)
step = api(B, "step_engine", [P, P, I], P)
tensor = api(B, "model_tensor", [P, ct.c_char_p, I, I, I], P)
projection = api(B, "projection_ptr", [P, I, I, I], P)
top = bind("yds_top", [P, I, I, P, P], I)
cpu = ct.CDLL(str(BINDIR / "libggml-cpu.1.dylib"))
if hasattr(cpu, "yds_configure"):
    mode = api(cpu, "yds_configure", [I], ct.c_uint64)
    layout = api(cpu, "yds_set_layout", [I], None)
else:
    mode = layout = None
hook = api(cpu, "yds_bind", [P, P, I, I, P, P], None) if hasattr(cpu, "yds_bind") else None
SPECS = {
    "gemma": (640, 262144, "model", "target", 2, 1),
}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


class Engine:
    def __init__(
        self,
        name="gemma",
        dtype="bf16",
        threads=13,
        prefill=8,
        kernel=3,
        order=1,
        head=None,
        parts=32,
        dual=False,
        k=50,
        energy=None,
        flash=1,
        kv32=0,
        poll=-1,
        inline=False,
        early=False,
        sparse=0,
        extra=-1,
    ):
        self.sparse = sparse
        if sparse and (not inline or name!="gemma" or dtype!="bf16" or head not in ("seed",8)):
            raise ValueError("unsupported sparse selection")
        self.name = name
        self.dtype = dtype
        self.d, self.v, folder, prefix, self.bos, self.eos = SPECS[name]
        self.tok = Tokenizer.from_file(str(ROOT / folder / "tokenizer.json"))
        if early and (name != "gemma" or dtype != "bf16" or head != "seed" or not inline):
            raise ValueError("early bank requires Gemma inline seed selection")
        self.inline = inline
        self.head = None
        if not 1 <= k <= 64:
            raise ValueError("top-k must be between 1 and 64")
        if inline and (
            not hook
            or not kernel
            or head not in (8, -8, "group", "strict", "seed")
            or not 1 <= k <= 64
        ):
            raise ValueError("unsupported fused selection")
        self.kernel = kernel
        self.order = order
        self.activate()
        self.head = None
        self.k = k
        self.hidden = head is not None
        if self.hidden and not inline and BACKEND != "audit":
            raise ValueError("YDS_BACKEND=audit is required for direct hidden-state reads")
        if head == "seed" and not inline:
            raise ValueError("seed-only control uses the fused CPU worker")
        if not (1 <= threads <= 64 and 1 <= prefill <= 64 and -1 <= poll <= 100):
            raise ValueError("thread settings")
        self.ids = np.empty(k, "i")
        self.values = np.empty(k, "f")
        self.fwd = (self.v, k, self.ids.ctypes.data, self.values.ctypes.data)
        self.ctx = load(
            os.fsencode(ROOT / f"cache/{prefix}-{dtype}.gguf"),
            threads,
            prefill,
            flash,
            self.hidden and not inline,
            kv32,
            poll,
        )
        if not self.ctx:
            raise RuntimeError(f"load {name} {dtype}")
        quant = dtype in ("q8_0", "q4_k_m", "q4_0")
        fmt = 8 if quant else 30
        prefix = name + "_early" if early else name + "_q8" if quant else name
        self.w = tensor(self.ctx, b"output.weight", fmt, self.d, self.v) or tensor(
            self.ctx, b"token_embd.weight", fmt, self.d, self.v
        )
        self.out_ptr = projection(self.ctx, fmt, self.d, self.v)
        if self.hidden:
            if (
                not self.w
                or not self.out_ptr
                or (quant and head not in ("group", "strict", "seed"))
            ):
                self.close()
                raise ValueError("unsupported output projection")
            if head in ("group", "strict", "seed"):
                self.head = Screen(
                    self.w,
                    self.d,
                    self.v,
                    -4,
                    k=k,
                    parts=parts,
                    dual=dual,
                    bank=ROOT / f"cache/{prefix}_bank.npz",
                    route={"group": 1, "strict": 2, "seed": 3}[head],
                    quant=quant,
                )
                self.init_sparse(extra)
                return
            if head < 0 and energy is None:
                energy = np.load(ROOT / f"cache/{name}_axes.npy")
            self.head = Screen(self.w, self.d, self.v, head, energy, k=k, parts=parts, dual=dual)

            self.init_sparse(extra)

    def init_sparse(self,extra):
        if self.sparse:
            bind("yds_sparse", [P,I,I,P,P], None)(self.head.ctx,self.sparse,extra,self.ids.ctypes.data,self.values.ctypes.data)

    def activate(self):
        if self.kernel and mode is None:
            raise RuntimeError("select the direct CPU library first")
        if mode:
            mode(self.kernel)
            layout(self.order)
        if hook:
            if self.inline and self.head:
                hook(
                    self.out_ptr,
                    self.head.ctx,
                    self.k,
                    int(self.head.dual),
                    self.head.counts.ctypes.data,
                    ct.cast(lib.yds_worker, P),
                )
            else:
                hook(None, None, 0, 0, None, None)

    def close(self):
        if hook:
            hook(None, None, 0, 0, None, None)
        if self.head:
            self.head.free()
            self.head = None
        if self.ctx:
            free(self.ctx)
            self.ctx = None

    def encode(self, prompt):
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        if self.bos is not None:
            ids.insert(0, self.bos)
        if not ids or len(ids) > 128:
            raise ValueError("Prompt must contain 1 to 128 input tokens including BOS")
        return np.asarray(ids, dtype=np.int32)

    def advance(self, x):
        for i in range(0, len(x), 128):
            p = step(self.ctx, x.ctypes.data + 4 * i, min(128, len(x) - i))
            if not p:
                raise RuntimeError("llama_process failed")
        return p

    def run(self, prompt, seed, limit=24, force=None, observe=None):
        self.activate()
        rng = np.random.default_rng(seed)
        trace = []
        ids = []
        times = []
        seen = 0
        nseed = 0
        n4 = 0
        start = clock()
        clear(self.ctx)
        x = self.encode(prompt)
        plen = len(x)
        if not 1 <= limit <= 128:
            raise ValueError("Output limit must be between 1 and 128")
        for j in range(limit):
            before = clock()
            p = self.advance(x)
            mid = clock()
            if self.head:
                if self.inline:
                    if self.head.counts[0] < 0 or self.head.counts[3] != 1:
                        raise RuntimeError("top-k callback failed")
                    self.head.counts[3] = 0
                    if not self.sparse and top(p, *self.fwd):
                        raise RuntimeError("top k")
                    vals, ii = self.values, self.ids
                else:
                    vals, ii = self.head(p)
                n4 += int(self.head.counts[2])
                nseed += int(self.head.counts[0])
                seen += int(self.head.counts[1])
            else:
                if top(p, *self.fwd):
                    raise RuntimeError("top k")
                vals, ii = self.values, self.ids
                seen += self.v
            after = clock()
            token = sample(vals, ii, rng.random())
            trace.append(ii.tobytes() + vals.tobytes())
            ids.append(token)
            times.append((mid - before, after - mid))
            if observe is not None:
                observe(self, j, p, ii, vals, token)
            if force is not None:
                if j + 1 >= len(force):
                    break
                token = force[j]
            if token == self.eos:
                break
            x = np.array([token], dtype=np.int32)
        output = self.tok.decode(ids, skip_special_tokens=True)
        elapsed = clock() - start
        return (
            dict(
                plen=plen,
                tokens=len(ids),
                total_ns=elapsed,
                first_ns=times[0][0],
                cached_ns=sum(x for x, y in times[1:]),
                head_ns=sum(y for x, y in times),
                seeds=nseed,
                verified=seen,
                active4=n4,
                sha=hashlib.sha256(b"".join(trace)).hexdigest(),
                seq=" ".join(map(str, ids)),
            ),
            output,
        )


