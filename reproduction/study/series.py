"""Queue dependent positions, then check the sampled path in series with the CPU rule."""
from runtime import clock, sample, clear, hashlib
from hybrid import device
import subprocess
import sys
from pathlib import Path
from records import BASE, DATA, sha, require
from types import MethodType
import json
from runtime import np, P, I, ct, api

submit_series = api(device, "yds_series", [P, P, I, I, I, P], I)

rank_draws = api(device, "rank_draws", [P, P, I, P], I)
window = api(device, "yds_window", [P, P, I, I, I, I, I, P], I)
upload = api(device, "load_wave", [P, ct.c_char_p, ct.c_char_p, P, P], I)
pack = api(device, "yds_pack_head", [P, P], I)
install = api(device, "yds_stream_upgrade", [P, ct.c_char_p], I)
priority = api(device, "request_priority", [], I)
forecast = api(device, "set_prior", [P, P], None)


def selected(values, ids, uniform):
    # The native path defers to the reference rule within 1e-12 of a boundary.
    n = len(ids)
    out = np.empty(n, np.int32)
    if (
        ids.strides == (512, 4)
        and values.ctypes.data == ids.ctypes.data + 200
        and uniform.flags.c_contiguous
        and uniform.dtype == np.float64
        and not rank_draws(ids.ctypes.data, uniform.ctypes.data, n, out.ctypes.data)
    ):
        return out
    return reference_draws(values, ids, uniform)


def reference_draws(values, ids, uniform):
    # Rows are already sorted. Every row is evaluated in the same order as sample().
    mass = values.astype(np.float64)
    mass -= mass[:, 0:1]
    np.exp(mass, out=mass)
    np.cumsum(mass, axis=1, out=mass)
    threshold = mass[:, -1] * uniform
    idx = np.minimum(49, np.sum(mass <= threshold[:, None], axis=1))
    ans = ids[np.arange(len(ids)), idx].copy()
    # Keep the scalar reference authoritative near a sampling boundary.
    near = np.any(np.abs(mass - threshold[:, None]) <= 1.0e-12 * mass[:, -1, None], axis=1)
    for j in np.flatnonzero(near):
        ans[j] = sample(values[j], ids[j], uniform[j])
    return ans


def series(self, prompt, seed, limit):
    if not 1 <= limit <= 128:
        raise ValueError("output length")
    self.activate()
    rng = np.random.default_rng(seed)
    t0 = clock()
    clear(self.ctx)
    x = self.encode(prompt)
    n = len(x)
    if not 1 <= n <= 128:
        raise ValueError("input length")
    draws = rng.random(limit)
    f = self.frames[:limit]
    f[:, 4].view("f")[:] = draws
    times = (ct.c_uint64 * 2)()
    rc = submit_series(self.g, x.ctypes.data, n, limit, self.chain, ct.addressof(times))
    if rc < 0:
        raise RuntimeError(("GPU submission failed", rc))
    self.stats.value = times[0] + times[1]
    if not rc and not f[:, 1].any():
        tokens = selected(f[:, 78:128].view("f"), f[:, 28:78], draws)
        eos = np.flatnonzero(tokens == self.eos)
        m = int(eos[0]) + 1 if eos.size else limit
        if np.array_equal(tokens[: m - 1], f[: m - 1, 0]):
            self.pos = n + m - 1
            ids = tokens[:m].tolist()
            output = self.tok.decode(ids, skip_special_tokens=True)
            buf = f[:m, 28:128].tobytes()
            verified = (
                m * self.v
                if self.exhaustive
                else int(f[:m, 2].sum()) - m * self.seeds_per_step
            )
            peak = int(f[:m, 3].max())
            elapsed = clock() - t0
            return (
                dict(
                    plen=n,
                    tokens=m,
                    total_ns=elapsed,
                    first_ns=times[0],
                    cached_ns=times[1],
                    head_ns=0,
                    seeds=m * self.seeds_per_step,
                    verified=verified,
                    active4=0 if self.exhaustive else m * self.v,
                    sha=hashlib.sha256(buf).hexdigest(),
                    seq=" ".join(map(str, ids)),
                    redraw=0,
                    discarded=0,
                    extra_steps=limit - m,
                    peak_finalists=peak,
                ),
                output,
            )
    return recover(self, prompt, seed, limit, t0, limit, 0)


def recover(self, prompt, seed, limit, start, discarded, retries):
    """Replay from the prompt with the CPU implementation when the guard signals."""
    # Load the stock F32 backend in its own process. The GPU host process
    # already has a different ggml library and an inline selector loaded.
    request = json.dumps([prompt, int(seed), int(limit)]).encode("utf-8")
    reply = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("reference.py")), "recover"],
        input=request,
        stdout=subprocess.PIPE,
        check=True,
    )
    row, txt = json.loads(reply.stdout)
    row["total_ns"] = clock() - start
    row.update(
        redraw=retries, discarded=discarded, failures=1, peak_finalists=0, extra_steps=0
    )
    self.fallback += 1
    self.repeated += row["tokens"]
    return row, txt


def execute(self, prompt, seed, limit):
    if not 1 <= limit <= 128:
        raise ValueError("output length")
    self.activate()
    rng = np.random.default_rng(seed)
    t0 = clock()
    clear(self.ctx)
    x = self.encode(prompt)
    n = len(x)
    if not 1 <= n <= 128:
        raise ValueError("input length")
    draws = rng.random(limit)
    f = self.frames[:limit]
    f[:, 4].view("f")[:] = draws
    times = (ct.c_uint64 * 2)()
    begin = token = discarded = retries = first = cache = 0
    failures = 0
    while True:
        rc = window(
            self.g,
            x.ctypes.data,
            n,
            limit,
            begin,
            token,
            self.chain,
            ct.addressof(times),
        )
        if rc < 0:
            raise RuntimeError(("Metal execution failed", rc))
        first += times[0]
        cache += times[1]
        self.stats.value = first + cache
        if rc or f[begin:, 1].any():
            failures = max(rc, int(f[begin:, 1].max()))
            break
        tokens = selected(f[:, 78:128].view("f"), f[:, 28:78], draws)
        eos = np.flatnonzero(tokens == self.eos)
        m = int(eos[0]) + 1 if eos.size else limit
        if np.array_equal(tokens[begin : m - 1], f[begin : m - 1, 0]):
            self.pos = n + m - 1
            ids = tokens[:m].tolist()
            output = self.tok.decode(ids, skip_special_tokens=True)
            buf = f[:m, 28:128].tobytes()
            verified = (
                int(f[:m, 3].sum()) if self.deferred else int(f[:m, 2].sum()) - m * 512
            )
            peak = int(f[:m, 3].max())
            elapsed = clock() - t0
            return (
                dict(
                    plen=n,
                    tokens=m,
                    total_ns=elapsed,
                    first_ns=first,
                    cached_ns=cache,
                    head_ns=0,
                    seeds=m * self.drafts,
                    verified=verified,
                    active4=0 if self.exhaustive else m * self.v,
                    sha=hashlib.sha256(buf).hexdigest(),
                    seq=" ".join(map(str, ids)),
                    redraw=retries,
                    discarded=discarded,
                    extra_steps=limit - m,
                    peak_finalists=peak,
                    failures=0,
                ),
                output,
            )
        mismatch = np.flatnonzero(tokens[begin : m - 1] != f[begin : m - 1, 0])
        j = begin + int(mismatch[0])
        begin = j + 1
        token = int(tokens[j])
        retries += 1
        discarded += limit - begin
        if retries >= 3:
            break
    return recover(self, prompt, seed, limit, t0, limit + discarded, retries)


def enable(h, owner=None, *, deferred=False, paired=False, exhaustive=False):
    """Install one of the three schedules over the same model and weight layout."""
    require(sum((deferred, paired, exhaustive)) <= 1, "incompatible schedules")
    h.exhaustive = exhaustive
    require(pack(h.g, owner.g if owner is not None else None) == 0, "weight layout")
    src = BASE / "src"
    code = (src / ("paired.metal" if paired else "series.metal")).read_bytes()
    require(install(h.g, code) == 0, "Metal device cannot run these kernels")
    h.overlap = True
    h.packed_k = True
    h.seeds_per_step = 0 if exhaustive else 512
    h.chain = 64
    h.drafts = 512
    h.deferred = deferred
    h.run_chain = MethodType(execute if deferred or paired else series, h)
    if not deferred and not paired:
        return
    data = DATA / "draft"
    digest = json.loads((data / "digest.json").read_text())

    def checked(key, a, shape, dtype):
        a = np.ascontiguousarray(a)
        require(
            a.shape == shape and a.dtype == dtype and sha(a) == digest[key],
            ("table mismatch", key),
        )
        return a

    V = 262144
    if paired:
        prior = checked(
            "prior", np.load(data / "prior.npy", allow_pickle=False), (V, 8, 3), "f"
        )
        forecast(h.g, prior.ctypes.data)
        return
    with np.load(data / "draft.npz", allow_pickle=False) as table:
        sizes = (
            ("T", (464, 640), "f"),
            ("first", (V, 48), "u1"),
            ("second", (V, 192), "u1"),
            ("rows", (V,), "i"),
        )
        arrays = [checked(k, table[k], shape, t) for k, shape, t in sizes]
    require(np.array_equal(np.sort(arrays[-1]), np.arange(V)), "invalid permutation")
    ptr = (P * len(arrays))(*(a.ctypes.data for a in arrays))
    cfg = np.array(
        [80, 384, 4, 4, 512, V, 640, 256, 256, 1024, *(a.nbytes for a in arrays)], "i"
    )
    rc = upload(
        h.g,
        (src / "draft.metal").read_bytes(),
        (src / "check.metal").read_bytes(),
        ct.addressof(ptr),
        cfg.ctypes.data,
    )
    require(rc == 0, ("draft or verifier installation", rc))
    h.drafts = V // 512 * 4
