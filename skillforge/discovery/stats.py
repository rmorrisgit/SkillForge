"""Small deterministic statistics for the specialist (counterfactual) evaluation. No LLM, no global RNG state.

Every interval is a seeded percentile bootstrap over PAIRED per-state differences (the skill branch and the reference
branch start from the identical replayed state, so the unit of analysis is the state, not the step). States taken from one
episode are strongly correlated, so the bootstrap resamples whole EPISODES (cluster bootstrap) and averages over all states of the
resampled episodes; with fewer than MIN_CLUSTERS episodes no interval is reported (the bound is None and a requirement on it
fails). The same inputs and seed always give the same interval, so a verdict can be reproduced exactly."""
MIN_CLUSTERS = 3
import numpy as np


def mean_ci(values, seed=1, n_boot=2000, confidence=0.95):
    """(mean, lower, upper): the lower and upper ends are the one-sided `confidence` bounds, i.e. the (1-confidence) and
    `confidence` percentiles of the bootstrap distribution of the mean. Empty input gives (None, None, None)."""
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    if n == 0:
        return None, None, None
    if n == 1 or float(x.min()) == float(x.max()):
        return float(x.mean()), float(x.mean()), float(x.mean())
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = max(1, min(n_boot, 4_000_000 // n))        # bound memory: chunk * n resampled values at a time
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        means[start:start + m] = x[rng.integers(0, n, size=(m, n))].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 100 * (1 - confidence))), float(np.percentile(means, 100 * confidence))


def cluster_mean_ci(values, clusters, seed=1, n_boot=2000, confidence=0.95):
    """(mean, lower, upper) with episodes (`clusters`, one id per value) as the resampling unit. The mean is the plain mean of all values;
    each bootstrap draw picks episodes with replacement and takes the mean over their states. Bounds are None below MIN_CLUSTERS episodes."""
    x = np.asarray(list(values), dtype=float)
    ids = list(clusters)
    if len(x) == 0:
        return None, None, None
    labels = sorted(set(ids), key=lambda c: (str(type(c)), c))
    k = len(labels)
    if k < MIN_CLUSTERS:
        return float(x.mean()), None, None
    index = {c: i for i, c in enumerate(labels)}
    sums, counts = np.zeros(k), np.zeros(k)
    for v, c in zip(x, ids):
        sums[index[c]] += v
        counts[index[c]] += 1
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = max(1, min(n_boot, 2_000_000 // k))
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        pick = rng.integers(0, k, size=(m, k))
        means[start:start + m] = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(x.mean()), float(np.percentile(means, 100 * (1 - confidence))), float(np.percentile(means, 100 * confidence))


def ci_dict(values, seed=1, n_boot=2000, confidence=0.95, digits=4, clusters=None):
    """{"n", "mean", "lo", "hi"}; with `clusters` (episode ids) the interval is a cluster bootstrap, otherwise a plain one."""
    values = list(values)
    m, lo, hi = cluster_mean_ci(values, clusters, seed, n_boot, confidence) if clusters is not None else mean_ci(values, seed, n_boot, confidence)
    r = lambda v: None if v is None else round(v, digits)
    return {"n": len(values), "mean": r(m), "lo": r(lo), "hi": r(hi), "episodes": len(set(clusters)) if clusters is not None else None}


def rate(values, label):
    values = list(values)
    return (sum(1 for v in values if v == label) / len(values)) if values else None
