"""Verify both stored error radii by direct reconstruction in the original coordinates.

The inverse only suggests a witness. Bounds are checked against the stored
matrices after rounding. This checks stored radii independently of the device search.
"""
import sys
from records import DATA, read, require, save, write
from index_math import coefficients, digest, weights, dense, gemm, norms, np


def certify(model):
    path = DATA / "banks"
    with np.load(path / "proposed.npz", allow_pickle=False) as z:
        index = dict(z)
    identity = digest(index)
    require(
        identity == next(x["sha256"] for x in read(path / "index.csv") if x["bank"] == "proposed"),
        "index digest",
    )
    w = weights(model)
    v, d = w.shape
    k = 448 if d == 640 else 704
    meta = index["meta"].astype("d")
    T = index["transform"].astype("d")
    G = index["guard"].astype("d")
    mu = index["mean"].astype("d")
    coeff = index["scales"].astype("d")
    H = np.sqrt(coeff)[:, None] * G
    full = index["extra"].astype("d")
    require(
        np.isfinite(meta).all() and np.isfinite(full).all() and meta.min() > 0 and full.min() > 0,
        "positive radii",
    )
    require(
        np.linalg.norm(T) < 1
        and np.linalg.norm(mu) < 1
        and np.linalg.norm(G) < 128
        and np.linalg.norm(H) < 128,
        "matrix norms",
    )
    require(0.125 < coeff.min() and coeff.max() < 16, "diagonal range")
    checks = []
    stages = [
        ("prefix", k, H, np.linalg.inv(H), meta[:, 1]),
        ("full", d, G, np.linalg.inv(G), full),
    ]
    for j in range(0, v, 4096):
        a = slice(j, j + 4096)
        h = coefficients(index, a)
        W = dense(w[a]).astype("d")
        require(norms(h).max() < 64 and norms(W).max() < 2, "row magnitudes")
        slack_h = float(np.min(meta[a, 2] - norms(h) * (1 + 1e-11)))
        slack_w = float(np.min(meta[a, 3] - norms(W) * (1 + 1e-11)))
        require(min(slack_h, slack_w) > 0, "code or row norm")
        entry = dict(start=j, n=len(h), code_slack=slack_h, weight_slack=slack_w)
        for label, width, guard, R, stored in stages:
            z = W - mu - gemm(h[:, :width], T[:width])
            witness = gemm(z, R)
            require(norms(witness).max() < 0.5, "witness norm")
            slack = float(np.min(stored[a] - norms(witness) * (1 + 1e-11)))
            observed = float(np.max(norms(z - gemm(witness, guard))))
            limit = observed + 1e-9
            require(slack > 0 and limit < 2e-9, "row decomposition")
            entry[label + "_slack"] = slack
            entry[label + "_error"] = limit
        checks.append(entry)
    result = dict(
        index_sha256=identity,
        rows=v,
        upper_error=max(x[j + "_error"] for x in checks for j in ("prefix", "full")),
        lower_slack=min(
            x[j + "_slack"] for x in checks for j in ("prefix", "full", "code", "weight")
        ),
        transform_norm=np.linalg.norm(T),
        guard_norm=np.linalg.norm(G),
        first_guard_norm=np.linalg.norm(H),
        mean_norm=np.linalg.norm(mu),
        min_scale=coeff.min(),
        max_scale=coeff.max(),
    )
    print(model, result, flush=True)
    write(path / "certificate.csv", checks)
    save(path / "certificate.json", result)


if __name__ == "__main__":
    for model in sys.argv[1:] or ["gemma"]:
        require(model == "gemma", "use gemma")
        certify(model)
