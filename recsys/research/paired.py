"""Paired NDCG@10 comparisons with a user-clustered percentile bootstrap."""

import numpy as np

from recsys.metrics import _DISCOUNT, _IDEAL


def per_query(sizes, targets, labels, scores) -> np.ndarray:
    """Keep the original group order, including zeros for queries without targets."""
    sizes, targets = np.asarray(sizes), np.asarray(targets)
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    for counts in (sizes, targets):
        if (
            counts.ndim != 1
            or (counts.size and counts.dtype.kind not in "iu")
            or (counts < 0).any()
        ):
            raise ValueError("Expected nonnegative integer counts")
    if (
        sizes.shape != targets.shape
        or labels.shape != (sizes.sum(),)
        or scores.shape != labels.shape
    ):
        raise ValueError("Inconsistent query or candidate counts")
    if ((labels != 0) & (labels != 1)).any() or np.isnan(scores).any():
        raise ValueError("Expected binary labels and scores without NaNs")

    values = np.zeros(len(sizes))
    ends = sizes.cumsum(dtype=np.int64)
    for q in np.flatnonzero(sizes):
        rows = slice(ends[q] - int(sizes[q]), ends[q])
        truth = labels[rows]
        found = np.count_nonzero(truth)
        if found > targets[q]:
            raise ValueError("Pool contains more positives than targets")
        if found:
            order = np.argsort(-scores[rows], kind="stable")[:10]
            dcg = truth[order] @ _DISCOUNT[: len(order)]
            values[q] = dcg / _IDEAL[min(10, targets[q])]
    return values


def compare(users, before, after, *, seed=42, draws=2000) -> dict:
    """Compare aligned query scores. Filter out zero-target queries before calling."""
    users = np.asarray(users)
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if users.ndim != 1 or not users.size or users.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty vector of integer user IDs")
    if before.shape != users.shape or after.shape != users.shape:
        raise ValueError("Expected one score per query for each model")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("NDCG values must be finite")
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Expected a positive number of draws")

    diff = after - before
    _, index, counts = np.unique(users, return_inverse=True, return_counts=True)
    sums = np.bincount(index, weights=diff)
    # Resample whole buyers but give each query equal weight within a draw.
    n = len(counts)
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    batch = max(1, 1_000_000 // n)
    for start in range(0, draws, batch):
        sample = rng.integers(n, size=(min(batch, draws - start), n))
        estimates[start : start + batch] = sums[sample].sum(axis=1) / counts[
            sample
        ].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "before": float(before.mean()),
        "after": float(after.mean()),
        "delta": float(diff.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_queries": len(users),
        "n_users": n,
        "improved": int(np.count_nonzero(diff > 0)),
        "worsened": int(np.count_nonzero(diff < 0)),
    }


def key_digest(meta):
    """Fingerprint sorted (buyer, anchor, target count) rows without saving their IDs."""
    from hashlib import sha256

    keys = np.ascontiguousarray(meta[:, [0, 1, 3]], dtype="<i4")
    return sha256(keys.tobytes()).hexdigest()


def write_reference(path, meta, labels, scores):
    values = per_query(meta[:, 2], meta[:, 3], labels, scores)
    np.savez_compressed(path, keys=key_digest(meta), ndcg=values)


def paired_result(path, meta, labels, scores):
    with np.load(path, allow_pickle=False) as old:
        if str(old["keys"]) != key_digest(meta):
            raise ValueError("Reference queries or relevance counts have changed")
        values = per_query(meta[:, 2], meta[:, 3], labels, scores)
        mask = meta[:, 3] > 0
        return compare(meta[mask, 0], old["ndcg"][mask], values[mask])
