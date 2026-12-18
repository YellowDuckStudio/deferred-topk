"""Build the frozen comparison indexes. No evaluation activations are loaded."""
import sys
import time
import json
from records import DATA, require, sha, write, save
from index_math import (
    np,
    norms,
    weights,
    factors,
    coding_basis,
    build,
    empirical,
    digest,
)
from domains import subset

# Isolate the coding exponent. Both indexes use the same refinement and fitting.
INDEXES = {
    "matched_fit": dict(gamma=0.5, split=True, passes=6, fit=True),
    "proposed": dict(split=True, passes=6, fit=True),
}
WIDTH = {"gemma": 448}


def calibration(model):
    require(model == "gemma", "expected Gemma")
    core = np.load(DATA / "expanded.npy", allow_pickle=False)
    require(
        sha(core) == "34ab31e7989ae69da4de95f9df41d1168a204ce7c73bbec32a39d75341192bfc",
        "conversation training digest",
    )
    x = np.vstack((core, subset("fit")))
    require(x.shape == (28593, 640), "training coverage")
    require(np.isfinite(x).all() and np.min(norms(x)) > 0, "calibration range")
    return x


def geometry(F, sigma, B, C, k, path):
    d = len(sigma)
    rho = 0.0001 * np.trace(B @ C) / d
    regular = B + rho * np.linalg.inv(C)
    spectrum = F.T @ regular @ F
    require(np.allclose(spectrum, np.diag(sigma**2), atol=1.0e-12, rtol=1.0e-8), "spectrum")
    shared = d * float(sigma.sum()) ** 2
    stats = []
    for label, b in (("full", 0), ("staged", k)):
        A, T, G = coding_basis(F, sigma, 2 / 3, b, bool(b))
        require(np.max(abs(A @ T - np.eye(d))) < 1e-9, "factor inverse")
        f1 = float(np.trace(A.T @ regular @ A))
        f2 = float(np.linalg.norm(T @ np.linalg.inv(G), "fro") ** 2)
        f3 = float(np.trace(G @ C @ G.T))
        lower = float(np.sum(sigma ** (2 / 3)) ** 3)
        if b:
            require(
                abs(np.trace(A[:, :k].T @ regular @ A[:, :k]) - k) < 1.0e-7
                and abs(f1 - d) < 1.0e-7,
                "block budgets",
            )
            lower = (
                d
                * sum(sum(z ** (2 / 3)) ** 1.5 / np.sqrt(len(z)) for z in (sigma[:b], sigma[b:]))
                ** 2
            )
        achieved = f1 * f2 * f3
        require(abs(achieved / lower - 1) < 1.0e-8, "product optimum")
        stats.append(
            dict(
                model=label,
                weight=f1,
                link=f2,
                state=f3,
                product=achieved,
                minimum=lower,
                relative_to_shared=achieved / shared,
            )
        )
    write(path / "spectrum.csv", [dict(rank=j + 1, sigma=s) for j, s in enumerate(sigma)])
    save(
        path / "factors.json",
        dict(dimension=d, split=k, ridge=float(rho), shared=shared, checks=stats),
    )


def construct(w, z, k, settings, parts):
    mu, F, sigma, B, C = parts
    d = w.shape[1]
    width = k if settings.get("split") else 0
    A, T, G = coding_basis(
        F,
        sigma,
        settings.get("gamma", 2 / 3),
        width,
        bool(width and settings.get("normalize", True)),
    )
    if settings.get("shared"):
        G = None
    bank = build(w, mu, A, T, G, width, settings.get("passes", 0))
    metric = empirical(w, bank, width, C) if settings.get("fit") else None
    return bank, metric


def prepare(w, x):
    z = x.astype("d")
    u = z / norms(z)[:, None]
    mu, F, sigma, B, C = factors(u, w)
    return z, (mu, F[:, ::-1], sigma[::-1], B, C)


def main(model="gemma", single=False):
    root = DATA
    dest = root / ("single" if single else "banks")
    dest.mkdir(parents=True, exist_ok=True)
    x = calibration(model)
    k = WIDTH[model]
    start = time.perf_counter()
    w = weights(model)
    z, parts = prepare(w, x)
    prep = time.perf_counter() - start
    geometry(*parts[1:], k, dest)
    rows = []
    actual = {}
    jobs = ("proposed",) if single else tuple(INDEXES)
    for name in jobs:
        settings = INDEXES[name]
        t = time.perf_counter()
        inp, fac = z, parts
        bank, info = construct(w, inp, k, settings, fac)
        elapsed = time.perf_counter() - t
        if info:
            actual[name] = info
        require(all(np.isfinite(a).all() for a in bank.values()), "finite parameters")
        size = sum(a.nbytes for key, a in bank.items() if key != "guard" or np.any(a))
        hh = digest(bank)
        np.savez(dest / (name + ".npz"), **bank)
        rows.append(
            dict(
                bank=name, sha256=hh, logical_bytes=size, build_s=round(elapsed, 6), states=len(inp)
            )
        )
        print(model, name, round(elapsed, 2), hh[:12], flush=True)
        del bank
    write(dest / "index.csv", rows)
    save(
        dest / "metric.json",
        dict(
            model=model,
            states=len(x),
            calibration_sha256=sha(x),
            dimension=w.shape[1],
            vocab=w.shape[0],
            common_s=round(prep, 6),
            empirical=actual,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["gemma"], ["single"]):
        raise SystemExit("Usage: python study/fit.py [gemma|single]")
    main("gemma", "single" in sys.argv)
