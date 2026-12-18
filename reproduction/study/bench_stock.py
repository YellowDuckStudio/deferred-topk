"""Sequential, warm batch-one comparisons with unmodified inference libraries."""
from contextlib import ExitStack, redirect_stdout
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
from records import BASE, cases, require, sha, stamp, write

GROUPS = {"stock": ("F", "Q"), "stockmetal": ("L", "L4"), "mlx": ("M", "M4")}
ARMS = ("F", "Q", "L", "L4", "M", "M4", "G", "D")


def input_digest(x):
    return sha(struct.pack("<" + str(len(x)) + "i", *x))


def llama(stack, kind):
    os.environ["YDS_BACKEND"] = kind
    from runtime import Engine, api, B, P

    idle = api(B, "idle_engine", [P], None)
    pool = {}
    for name in GROUPS[kind]:
        fmt = {"F": "f32", "Q": "pure", "L": "f16", "L4": "pure"}[name]
        e = Engine(
            name="gemma",
            dtype=fmt,
            kernel=0,
            threads=6 if name == "Q" else 4,
            prefill=10 if name == "Q" else 4,
            poll=30,
            flash=1,
        )
        stack.callback(e.close)
        if kind == "stockmetal":
            device = api(B, "yds_device", [P], ct.c_char_p)(e.ctx).decode()
            require(
                device.lower().startswith(("mtl", "metal")), (name, "offload", device)
            )
        idle(e.ctx)
        pool[name] = e

    def run(key, prompt, seed, limit):
        e = pool[key]
        r, text = e.run(prompt, seed, limit)
        idle(e.ctx)
        r["seq_sha"] = sha(r.pop("seq").encode())
        r["text_sha"] = sha(text.encode())
        r["input_ids_sha"] = input_digest(e.encode(prompt))
        return r

    return run


def apple(stack):
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.utils import load_model, quantize_model
    from mlx_lm.generate import generate_step, generation_stream, wired_limit
    from mlx_lm.sample_utils import make_sampler
    from tokenizers import Tokenizer

    require(mx.default_device() == mx.Device(mx.gpu, 0), "MLX GPU")
    require(
        mlx_lm.__version__ == "0.32.2" and mx.__version__ == "0.32.5", "MLX versions"
    )
    tok = Tokenizer.from_file(str(BASE / "model/tokenizer.json"))
    chooser = make_sampler(temp=1.0, top_k=50)
    pool = {}
    for key in GROUPS["mlx"]:
        net, cfg = load_model(BASE / "model", strict=True, trust_remote_code=False)
        require(
            net.tie_word_embeddings
            and net.args.hidden_size == 640
            and net.args.vocab_size == 262144
            and len(net.layers) == 18
            and net.model.embed_tokens.weight.dtype == mx.bfloat16,
            "BF16 model",
        )
        if key == "M4":
            net, cfg = quantize_model(net, cfg, 64, 4, "affine")
        net.eval()
        mx.eval(net.parameters())
        pool[key] = net
    stack.enter_context(wired_limit(pool["M"], [generation_stream]))

    def run(key, prompt, seed, limit):
        net = pool[key]
        mx.random.seed(seed)
        ids = []
        start = time.perf_counter_ns()
        x = [2] + tok.encode(prompt, add_special_tokens=False).ids
        gen = generate_step(mx.array(x), net, max_tokens=limit, sampler=chooser)
        for token, _ in gen:
            ids.append(token)
            if token == 1:
                break
        gen.close()
        mx.synchronize(generation_stream)
        text = tok.decode(ids, skip_special_tokens=True)
        elapsed = time.perf_counter_ns() - start
        return dict(
            total_ns=elapsed,
            tokens=len(ids),
            plen=len(x),
            sha="",
            seq_sha=sha(" ".join(map(str, ids)).encode()),
            text_sha=sha(text.encode()),
            input_ids_sha=input_digest(x),
        )

    return run


def worker(kind):
    # Match request_priority() on the coordinator's thread.
    qos = ct.CDLL(None).pthread_set_qos_class_self_np
    qos.argtypes = [ct.c_uint, ct.c_int]
    require(qos(0x19, 0) == 0, "worker scheduling priority")
    out = sys.stdout
    with redirect_stdout(sys.stderr), ExitStack() as stack:
        request = apple(stack) if kind == "mlx" else llama(stack, kind)
        gc.collect()
        gc.disable()
        stack.callback(gc.enable)
        print(json.dumps(list(GROUPS[kind])), file=out, flush=True)
        for line in sys.stdin:
            args = json.loads(line)
            if not args:
                break
            print(json.dumps(request(*args)), file=out, flush=True)


def launch(stack, kind):
    exe = os.environ["MLXPY"] if kind == "mlx" else sys.executable
    p = stack.enter_context(
        subprocess.Popen(
            [exe, "-B", "-u", str(Path(__file__).resolve()), "worker", kind],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
    )

    def read():
        line = p.stdout.readline()
        require(line, (kind, "worker exited", p.poll()))
        return json.loads(line)

    def request(*args):
        print(json.dumps(args), file=p.stdin, flush=True)
        return read()

    require(read() == list(GROUPS[kind]), (kind, "load"))
    print("Ready", kind, flush=True)
    return request


def bench(folder):
    from bench_series import priority, load, DENSE, run, CAL

    require(priority() == 0, "benchmark scheduling priority")
    folder.mkdir(parents=True, exist_ok=False)
    rows, texts = cases()
    rows = [c for c in rows if c["cohort"] == "original"]
    require(len(rows) == 180 and sum(int(c["tokens"]) for c in rows) == 7960, "cohort")
    saved = []
    with ExitStack() as stack:
        other = {}
        for kind, keys in GROUPS.items():
            request = launch(stack, kind)
            other.update(dict.fromkeys(keys, request))
        graphs = load(stack, False, {k: DENSE[k] for k in ("G", "D")})
        for prompt in CAL[:3]:
            for key, request in other.items():
                request(key, prompt, 2320, 12)
        gc.collect()
        gc.disable()
        stack.callback(gc.enable)
        t0 = time.monotonic()
        for rep in range(2):
            order = list(rows)
            random.Random(196923 + rep).shuffle(order)
            for j, c in enumerate(order, 1):
                idx = int(c["idx"])
                names = list(ARMS)
                random.Random(94139 + idx).shuffle(names)
                if rep:
                    names.reverse()
                args = (texts[idx], int(c["seed"]), int(c["limit"]))
                first = input_digest(graphs["D"].encode(args[0]))
                for slot, key in enumerate(names):
                    if key in graphs:
                        r = run(graphs[key], *args)
                        r["input_ids_sha"] = input_digest(graphs[key].encode(args[0]))
                    else:
                        r = other[key](key, *args)
                    require(
                        r["input_ids_sha"] == first and int(c["plen"]) == r["plen"],
                        (idx, key, "input"),
                    )
                    require(1 <= r["tokens"] <= args[2], (idx, key, "tokens"))
                    if key in ("D", "G", "F"):
                        require(stamp(r) == stamp(c), (idx, key, "reference mismatch"))
                    row = dict(rep=rep, ordinal=j, slot=slot, arm=key, idx=idx)
                    for field in (
                        "total_ns",
                        "tokens",
                        "plen",
                        "input_ids_sha",
                        "sha",
                        "seq_sha",
                        "text_sha",
                    ):
                        row[field] = r[field]
                    saved.append(row)
                if j % 10 == 0 or j == 1:
                    write(folder / "timings.csv", saved)
                    rates = {}
                    for k in ARMS:
                        group = [r for r in saved if r["arm"] == k]
                        rates[k] = round(
                            sum(r["tokens"] for r in group)
                            * 1e9
                            / sum(r["total_ns"] for r in group),
                            1,
                        )
                    print(
                        rep,
                        j,
                        rates,
                        "elapsed",
                        round(time.monotonic() - t0, 1),
                        flush=True,
                    )
    print("Completed", len(saved), "requests", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(sys.argv[2])
    elif len(sys.argv) == 2:
        bench(Path(sys.argv[1]))
    else:
        raise SystemExit("Usage: bench_stock.py OUTPUT")
