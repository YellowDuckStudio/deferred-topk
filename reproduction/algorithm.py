"""A small, deterministic demonstration of deferred top-k verification.

Run with Python and NumPy. Synthetic arrays make the exclusion argument easy
to inspect. The benchmark uses the full Metal implementation in engine/src.
"""
import numpy as np


def ranked(values, ids, k):
    """Reference order is decreasing logit, then increasing ID."""
    return ids[np.lexsort((ids, -values[ids]))[:k]]


def verify(scores, subset, estimate, error, k):
    """Return ordered IDs and exact scores, given a valid error envelope."""
    ids = np.unique(subset)
    if not 1 <= k <= len(ids) or ids[0] < 0 or ids[-1] >= len(scores):
        raise ValueError("Invalid shortlist")
    if np.any(np.abs(scores - estimate) > error):
        raise ValueError("The supplied bound is invalid")
    tau = scores[ranked(scores, ids, k)[-1]]
    # Keep equality. A tied row with a smaller ID can change the ranking.
    alive = np.flatnonzero(estimate + error >= tau)
    top = ranked(scores, alive, k)
    return top, scores[top], len(alive)


def draw(values, ids, uniform):
    """Apply the same supplied draw to a ranked list at temperature one."""
    masses = np.exp(values[ids].astype(np.float64) - float(values[ids[0]]))
    cdf = np.cumsum(masses)
    return ids[min(len(ids) - 1, cdf.searchsorted(cdf[-1] * uniform, side="right"))]


def demonstrate():
    # A small transition table replaces the transformer in this example.
    rng = np.random.default_rng(493)
    v, k, n = 128, 5, 12
    rows = rng.integers(-128, 128, (v, v)).astype(np.float32) / 16
    uniforms = rng.random(n)
    vocab = np.arange(v)

    def step(state, t, draft):
        scores = rows[state]
        full = ranked(scores, vocab, k)
        # Omit the winner at one position to force a genuine path correction.
        subset = full if t != 2 else ranked(scores, vocab, k + 1)[1:]
        if draft:
            return draw(scores, subset, uniforms[t]), None
        coarse = np.rint(4 * scores) / 4
        ids, values, _ = verify(scores, subset, coarse, 0.125, k)
        if ids.tobytes() != full.tobytes() or values.tobytes() != scores[full].tobytes():
            raise AssertionError("The verified ranking differs from dense scoring")
        return draw(scores, ids, uniforms[t]), (ids.tobytes(), values.tobytes())

    prefix, trace, repairs = [0], [], 0
    while len(trace) < n:
        path = prefix.copy()
        for t in range(len(trace), n):
            path.append(step(path[-1], t, True)[0])
        for t in range(len(trace), n):
            token, result = step(path[t], t, False)
            trace.append(result)
            prefix.append(token)
            if token != path[t + 1] and t + 1 < n:
                repairs += 1
                break

    state = 0
    for t in range(n):
        values = rows[state]
        ids = ranked(values, vocab, k)
        state = draw(values, ids, uniforms[t])
        if state != prefix[t + 1] or trace[t] != (ids.tobytes(), values[ids].tobytes()):
            raise AssertionError("The recovered sequence differs from the reference")
    if repairs != 1:
        raise AssertionError("Expected the example to exercise suffix correction")

    # A boundary tie that would be lost by a non-strict exclusion.
    scores = np.array([3, 4, 3, 0], dtype=np.float32)
    ids, _, _ = verify(scores, [1, 2], scores, 0, 2)
    np.testing.assert_array_equal(ids, [1, 0])
    print(f"Verified {n} positions with {repairs} suffix correction. Boundary tie passed.")


if __name__ == "__main__":
    demonstrate()
