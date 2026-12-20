"""Две части поиска ALS на момент 0 — векторы запросов и top-60 внутри рынка."""

import argparse
import time

import numpy as np
from threadpoolctl import threadpool_limits

from recsys.inference.index import ROOT, connect, spans
from recsys.retrieval.factors import ROOT as TRAINING_DIR
from recsys.retrieval.latent import lookup, norm


def read_models(db):
    catalog = db.execute(
        f"select market,i from '{ROOT}/items.parquet' order by market,i"
    ).fetchnumpy()
    markets = db.execute(
        f"select distinct cat,market from '{ROOT}/requests.parquet'"
    ).fetchall()
    models = {}
    pools = {}
    for cat, market in markets:
        if cat not in models:
            with np.load(TRAINING_DIR / f"als0/cat={cat}.npz") as f:
                models[cat] = dict(f)
        m = models[cat]
        a, b = np.searchsorted(catalog["market"], [market, market + 1])
        ids = catalog["i"][a:b]
        indices = np.searchsorted(m["items"], ids).clip(max=len(m["items"]) - 1)
        valid = ids == m["items"][indices]
        pools[market] = (ids[valid], norm(m["item"][indices[valid]]))
    return models, pools


def best_items(query, markets, pools, blocked):
    # Держим в памяти только матрицу для конкретного региона и категории.
    ids = np.zeros((len(query), 60), dtype="i4")
    lengths = np.zeros(len(query), dtype="i4")
    groups = np.argsort(markets, kind="stable")
    for group in np.split(groups, np.flatnonzero(np.diff(markets[groups])) + 1):
        cand, vectors = pools[markets[group[0]]]
        if len(cand) == 0:
            continue
        for start in range(0, len(group), 64):
            block = group[start : start + 64]
            scores = query[block] @ vectors.T
            for q, row in zip(block, scores):
                if not np.any(query[q]):
                    continue
                count = min(len(row), 60 + len(blocked[q]))
                # Как в latent.top_for_region, разрешаем равенство на границе по ID.
                threshold = np.partition(row, len(row) - count)[len(row) - count]
                ix = np.flatnonzero(row >= threshold)
                ordered = cand[ix[np.argsort(-row[ix], kind="stable")]]
                for i in ordered:
                    if i not in blocked[q]:
                        ids[q, lengths[q]] = i
                        lengths[q] += 1
                        if lengths[q] == 60:
                            break
    return ids, lengths


def retrieve(db, lo, models, pools):
    path = ROOT / str(lo)
    f = db.execute(f"from '{path}/focus.parquet' order by qid").fetchnumpy()
    blocked = [{i} for i in f["anchor"]]
    for q, i in db.execute(f"select qid,i from '{path}/personal.parquet'").fetchall():
        blocked[q].add(i)
    with np.load(path / "events.npz") as data:
        ids, seq, mask = data["ids"], data["seq"], data["mask"]
    buyer = np.zeros((len(blocked), 48), "f4")
    anchor = np.zeros_like(buyer)
    events = np.zeros((*ids.shape, 48), "f4")
    for c in np.unique(f["cat"]):
        take = np.flatnonzero(f["cat"] == c)
        m = models[c]
        buyer[take] = lookup(m["users"], m["buyer"], f["u"][take])
        anchor[take] = lookup(m["items"], m["item"], f["anchor"][take])
        events[take] = (
            norm(lookup(m["items"], m["item"], ids[take])) * mask[take, :, None]
        )
    w = (1 + seq[:, :, 1] + seq[:, :, 2] + seq[:, :, 3]) / (
        1 + np.exp(7 * seq[:, :, 0]) / 240
    )
    context = norm((events * w[:, :, None]).sum(1))
    query = norm(buyer) + 0.4 * norm(anchor) + 0.7 * context
    extra, lengths = best_items(query, f["market"], pools, blocked)
    np.savez(
        path / "queries.npz",
        seq=seq,
        mask=mask,
        seq_vec=events,
        buyer=buyer,
        anchor=anchor,
        context=context,
        extra=extra,
        lengths=lengths,
        cat=f["cat"],
    )
    print(lo, int(lengths.sum()), time.strftime("%T"), flush=True)


def build(small_only=False):
    with connect() as db, threadpool_limits(limits=1, user_api="blas"):
        models, pools = read_models(db)
        for lo, hi in spans(small_only):
            retrieve(db, lo, models, pools)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-only", action="store_true")
    build(parser.parse_args().small_only)
