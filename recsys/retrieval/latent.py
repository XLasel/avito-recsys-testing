"""Поиск векторов в своей категории, признаки сходства и входы нейросети."""

import argparse
import time

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from recsys.retrieval.factors import ROOT

N_RECENT = 32


def norm(v):
    return v / np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))


def lookup(keys, vectors, ids):
    idx = np.searchsorted(keys, ids).clip(0, len(keys) - 1)
    return vectors[idx] * (keys[idx] == ids)[..., None]


def recent(db, n):
    events = db.execute(f"""
        select qid,i,age,kind,coalesce(same_reg,false) in_reg,
               row_number() over(partition by qid order by age,kind desc,i)-1 pos
        from mine where same_cat qualify pos<{N_RECENT}
    """).fetchnumpy()
    ix = (events["qid"], events["pos"])
    seq = np.zeros((n, N_RECENT, 4), dtype="f4")
    ids = np.zeros((n, N_RECENT), dtype="i4")
    ids[ix] = events["i"]
    seq[ix] = np.column_stack(
        [
            np.log1p(events["age"]) / 14,
            events["kind"] == 2,
            events["kind"] == 3,
            events["in_reg"],
        ]
    )
    mask = np.zeros(ids.shape, bool)
    mask[ix] = True
    return ids, seq, mask


def top_for_region(qids, queries, ids, vectors, blocked, limit=60):
    # Матрица ограничена одним регионом, одной категорией и 64 запросами.
    for start in range(0, len(qids), 64):
        batch = qids[start : start + 64]
        scores = queries[batch] @ vectors.T
        for q, score in zip(batch, scores):
            if not np.any(queries[q]):
                continue
            k = min(len(ids), limit + len(blocked[q]))
            ix = np.argpartition(-score, k - 1)[:k]
            # Включаем равенства на границе и разрешаем их по ID.
            ix = np.flatnonzero(score >= score[ix].min())
            ix = ix[np.argsort(-score[ix], kind="stable")]
            best = [ids[j] for j in ix if ids[j] not in blocked[q]][:limit]
            yield from ((q, i, r) for r, i in enumerate(best, 1))


def retrieve(db, day):
    path = ROOT / f"day{day}"
    focus = db.execute("select * from focus order by qid").fetchnumpy()
    n = len(focus["qid"])
    blocked = [{i} for i in focus["anchor"]]
    for q, i in db.execute("select qid,i from personal").fetchall():
        blocked[q].add(i)
    ids, seq, mask = recent(db, n)
    seq_vec = np.zeros((n, N_RECENT, 48), "f4")
    buyer = np.zeros((n, 48), "f4")
    anchor = np.zeros_like(buyer)
    results = []
    # Каталог читаем один раз, даже если категорий много.
    cat = db.execute("""select item_id i,microcat_id cat,region_id reg
        from 'data/catalog.parquet' where region_id is not null""").fetchnumpy()
    contexts = np.zeros_like(buyer)
    for c in np.unique(focus["cat"]):
        file = ROOT / f"als{day}/cat={c}.npz"
        if not file.exists():
            continue
        with np.load(file) as data:
            which = np.flatnonzero(focus["cat"] == c)
            keys, item = data["items"], data["item"]
            buyer[which] = lookup(data["users"], data["buyer"], focus["u"][which])
            anchor[which] = lookup(keys, item, focus["anchor"][which])
            vec = norm(lookup(keys, item, ids[which])) * mask[which, :, None]
            seq_vec[which] = vec
            s = seq[which]
            w = (1 + s[:, :, 1] + s[:, :, 2] + s[:, :, 3]) / (
                1 + np.exp(7 * s[:, :, 0]) / 240
            )
            context = norm((vec * w[:, :, None]).sum(1))
            contexts[which] = context
            query = norm(buyer) + 0.4 * norm(anchor) + 0.7 * contexts
            keep = cat["cat"] == c
            cand, ix, loc = np.intersect1d(
                keys, cat["i"][keep], assume_unique=True, return_indices=True
            )
            reg = cat["reg"][keep][loc]
            unit = norm(item[ix])
            for market in np.unique(focus["reg"][which]):
                q = which[focus["reg"][which] == market]
                ok = reg == market
                if ok.any():
                    results.extend(
                        top_for_region(q, query, cand[ok], unit[ok], blocked)
                    )
    als = pd.DataFrame(results, columns=["qid", "i", "als_rank"], dtype="int32")
    db.register("extra", als)
    db.execute(f"copy extra to '{path}/extra.parquet' (format parquet)")
    np.savez(
        path / "queries.npz",
        seq=seq,
        seq_vec=seq_vec,
        mask=mask,
        buyer=buyer,
        anchor=anchor,
        context=contexts,
        cat=focus["cat"],
    )


def add_vectors(day, meta, ids):
    path = ROOT / f"day{day}"
    with np.load(path / "queries.npz") as file:
        data = dict(file)
    qid = np.repeat(np.arange(len(meta), dtype="i4"), meta[:, 2])
    cats = data["cat"][qid]
    vectors = np.zeros((len(ids), 48), "f4")
    for cat in np.unique(cats):
        file = ROOT / f"als{day}/cat={cat}.npz"
        if file.exists():
            ix = np.flatnonzero(cats == cat)
            with np.load(file) as model:
                vectors[ix] = lookup(model["items"], model["item"], ids[ix])
    lengths = np.linalg.norm(vectors, axis=1)
    products = {}
    for key in ["buyer", "anchor", "context"]:
        v = data[key]
        dot = np.einsum("ij,ij->i", v[qid], vectors)
        products[key + "_dot"] = dot
        if key != "context":
            products[key + "_norm"] = np.linalg.norm(v, axis=1)[qid]
        products[key + "_cos"] = dot / np.maximum(
            1e-8, np.linalg.norm(v, axis=1)[qid] * lengths
        )
    products["item_norm"] = lengths
    vectors /= np.maximum(1e-8, lengths[:, None])
    np.save(path / "vectors.npy", vectors.astype("f2"))
    return products


def run(day):
    if not any((ROOT / f"als{day}").glob("cat=*.npz")):
        raise FileNotFoundError(
            f"Сначала запустите python -m recsys.retrieval.factors {day}"
        )
    start = time.monotonic()
    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        for name in ["mine", "focus", "personal"]:
            db.execute(f"create view {name} as from '{ROOT}/day{day}/{name}.parquet'")
        retrieve(db, day)
    print(day, "retrieval", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("days", type=int, nargs="+")
    with threadpool_limits(limits=1, user_api="blas"):
        for day in parser.parse_args().days:
            run(day)
