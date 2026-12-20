"""Binary-relevance ranking metrics for contiguous query groups."""

import numpy as np

_DISCOUNT = 1 / np.log2(np.arange(2, 12))
_IDEAL = np.r_[0.0, _DISCOUNT.cumsum()]


def evaluate(group_sizes, targets, labels, scores) -> dict[str, float]:
    """Macro-average over queries with at least one relevant item.

    targets counts all eligible positives, including those absent from the pool.
    labels and scores concatenate candidate rows in query order. Each item must
    appear at most once per query. Equal scores keep their original order.
    """
    sizes = np.asarray(group_sizes, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        sizes.ndim != 1
        or sizes.shape != targets.shape
        or (sizes < 0).any()
        or (targets < 0).any()
    ):
        raise ValueError("Invalid group sizes or target counts")
    if labels.shape != (sizes.sum(),) or labels.shape != scores.shape:
        raise ValueError("Candidate arrays must match the sum of group sizes")
    if ((labels != 0) & (labels != 1)).any() or np.isnan(scores).any():
        raise ValueError("Expected binary labels and scores without NaNs")

    ends = sizes.cumsum()
    active = np.flatnonzero(targets)
    ndcg = recall = pool = oracle = hits = 0.0
    for q in active:
        if not sizes[q]:
            continue  # Zero contribution, still counted in the denominator.
        rows = slice(ends[q] - sizes[q], ends[q])
        truth = labels[rows]
        total = int(targets[q])
        found = np.count_nonzero(truth)
        if found > total:
            raise ValueError("Pool contains more positives than targets")
        if not found:
            continue
        order = np.argsort(-scores[rows], kind="stable")[:100]
        ranked = truth[order]
        top = ranked[:10]
        ideal = _IDEAL[min(10, total)]
        ndcg += (top @ _DISCOUNT[: len(top)]) / ideal
        recall += np.count_nonzero(ranked) / total
        pool += found / total
        oracle += _IDEAL[min(10, found)] / ideal
        hits += bool(np.count_nonzero(top))

    n = max(1, len(active))
    return {
        "ndcg10": float(ndcg / n),
        "recall100": float(recall / n),
        "recall_pool": float(pool / n),
        "oracle10": float(oracle / n),
        "hit10": hits / n,
    }
