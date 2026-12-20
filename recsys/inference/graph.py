"""Пакетная версия graph.graph на NumPy. Numba ускоряет обход списков соседей."""

import argparse
import time

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads

from recsys.inference.index import ROOT, connect, spans

COLUMNS = [
    "peers",
    "peer_msg",
    "overlap",
    "sim_sum",
    "sim_max",
    "via_anchor",
    "broad",
    "session",
    "direct",
    "direct_msg",
    "next20",
    "next60",
    "next360",
    "msg20",
    "msg60",
    "msg360",
    "closest",
    "peer_latest",
    "pos",
    "trans_pos",
]


def read_arrays(prefix, cols):
    return tuple(
        np.load(ROOT / f"{prefix}_{name}.npy", mmap_mode="r") for name in cols.split()
    )


def indices():
    (users,) = read_arrays("users", "u")
    links = read_arrays("links", "i pid age ev view_age")
    pid, *b = read_arrays("basket", "pid i market age ev visits view_age msg_age n")
    offsets = np.searchsorted(pid, np.arange(len(users) + 1, dtype="i4"))
    return users, links, (offsets, *b)


@njit(cache=True)
def order_by_score(ids, values):
    # При равенстве оценок, как и в SQL, сначала идёт меньший ID.
    order = np.argsort(-values)
    a = 0
    while a < len(order):
        b = a + 1
        while b < len(order) and values[order[b]] == values[order[a]]:
            b += 1
        if b > a + 1:
            block = order[a:b]
            order[a:b] = block[np.argsort(ids[block])]
        a = b
    return order


@njit(cache=True)
def neighbors(start, end, uid, seeds, links, limit):
    _, pid, age, ev, view = links
    item, sc, anchor, dt, kind, num, first, last = seeds
    cap = 0
    for j in range(start, end):
        cap += last[j] - first[j]
    people = np.empty(cap, np.int32)
    weights = np.zeros(cap, np.float64)
    hits = np.zeros(cap, np.int32)
    via = np.full(cap, np.nan, np.float32)
    viewed = np.full((cap, 4), -1, np.int32)
    reference = np.empty(4, np.int32)
    seen = {}
    size = 0
    for j in range(start, end):
        if first[j] == last[j]:
            continue
        v = 1 + 0.35 * (kind[j] - 1) + 0.9 * anchor[j]
        c = (1.0 if sc[j] else 0.55) / (
            (4 + last[j] - first[j]) ** 0.42 * (1 + np.sqrt(dt[j] / 86400.0))
        )
        if num[j] <= 4:
            reference[num[j] - 1] = item[j]
        for k in range(first[j], last[j]):
            p = pid[k]
            if p == uid:
                continue
            if p not in seen:
                people[size] = p
                seen[p] = size
                size += 1
            r = seen[p]
            w = np.float32(
                c
                * (v + 0.4 * (ev[k] - 1))
                / (1 + np.sqrt(abs(age[k] - dt[j]) / 86400.0))
            )
            weights[r] += w
            hits[r] += 1
            if anchor[j]:
                via[r] = w
            if num[j] <= 4:
                viewed[r, num[j] - 1] = view[k]
    sim = weights[:size].astype(np.float32)
    top = order_by_score(people[:size], sim)[:limit]
    return people[top], sim[top], hits[top], via[top], viewed[top], reference


@njit(cache=True)
def votes(market, anchor, blocked, peers, basket):
    people, sim, hits, via, viewed, reference = peers
    offsets, items, markets, age, ev, visits, view, msg, count = basket
    out = np.empty((len(people) * 160, 20), np.float64)
    ids = np.empty(len(out), np.int32)
    positions = {}
    size = 0
    for j, p in enumerate(people):
        a, b = offsets[p], offsets[p + 1]
        a += np.searchsorted(markets[a:b], market)
        for k in range(a, b):
            if markets[k] != market:
                break
            i = items[k]
            if i == anchor or (len(blocked) > 0 and i in blocked):
                continue
            if i not in positions:
                positions[i] = size
                ids[size] = i
                out[size, :] = 0.0
                out[size, 5] = np.nan
                out[size, 10:16] = np.nan
                out[size, 16:18] = np.inf
                size += 1
            r = positions[i]
            z = out[r]
            strength = sim[j] / np.sqrt(6.0 + count[k])
            w = (
                strength
                * (1 + 0.8 * (ev[k] - 1))
                * (1 + 0.22 * np.log(visits[k]))
                / (1 + np.sqrt(age[k] / 86400.0))
            )
            z[0] += 1
            z[1] += ev[k] == 3
            z[2] = max(z[2], hits[j])
            z[3] += strength
            z[4] = max(z[4], strength)
            if np.isfinite(via[j]):
                z[5] = np.nan_to_num(z[5]) + via[j]
            z[6] += w
            z[17] = min(z[17], age[k])
            gap = fw = mg = 1_000_000_000
            for t in range(4):
                at = viewed[j, t]
                if at < 0:
                    continue
                if view[k] >= 0:
                    if i != reference[t]:
                        gap = min(gap, abs(at - view[k]))
                    if at > view[k]:
                        fw = min(fw, at - view[k])
                if msg[k] >= 0 and at > msg[k]:
                    mg = min(mg, at - msg[k])
            if gap < 1_000_000_000:
                z[7] += w / (1 + np.sqrt(gap / 600.0))
                z[16] = min(z[16], gap)
            # DuckDB countif(NULL) возвращает NULL, если не было ни одного перехода.
            if fw < 1_000_000_000 and np.isnan(z[10]):
                z[10:13] = 0
            if mg < 1_000_000_000 and np.isnan(z[13]):
                z[13:16] = 0
            if fw <= 21600:
                z[8] += w / (1 + np.sqrt(fw / 600.0))
                z[10] += fw <= 1200
                z[11] += fw <= 3600
                z[12] += 1
            if mg <= 21600:
                z[9] += w / (1 + np.sqrt(mg / 600.0))
                z[13] += mg <= 1200
                z[14] += mg <= 3600
                z[15] += 1
    return ids[:size], out[:size].astype(np.float32)


@njit(cache=True)
def rank_votes(ids, x, limit, out_ids, out_x):
    if not len(ids):
        return 0
    pos = order_by_score(ids, x[:, 6] + x[:, 7])
    strength = x[:, 8] + np.float32(2) * x[:, 9]
    nonzero = np.flatnonzero(strength > 0)
    direct = nonzero[order_by_score(ids[nonzero], strength[nonzero])]
    x[:, 19] = np.nan
    for j, idx in enumerate(direct):
        x[idx, 19] = j + 1
    n = 0
    for j, idx in enumerate(pos):
        if j >= limit and not x[idx, 19] <= 40:
            continue
        x[idx, 18] = j + 1
        for col in range(7, 10):
            if x[idx, col] == 0:
                x[idx, col] = np.nan
        if np.isinf(x[idx, 16]):
            x[idx, 16] = np.nan
        out_ids[n] = ids[idx]
        out_x[n, :] = x[idx, :]
        n += 1
    return n


@njit(cache=True, parallel=True)
def batch(users, markets, anchors, contacts, ptr, split, seeds, links, basket):
    n = len(users)
    ids = np.empty((n, 320), np.int32)
    x = np.empty((n, 320, 20), np.float32)
    lengths = np.empty((n, 2), np.int32)
    for q in prange(n):
        for side in range(2):
            s = q * 2 + side
            peers = neighbors(
                split[s],
                split[s + 1],
                users[q],
                seeds,
                links,
                220 if side == 0 else 110,
            )
            cand, values = votes(
                markets[q], anchors[q], contacts[ptr[q] : ptr[q + 1]], peers, basket
            )
            offset = side * 210
            lengths[q, side] = rank_votes(
                cand, values, 170 if side == 0 else 70, ids[q, offset:], x[q, offset:]
            )
    return ids, x, lengths


def compute(db, index):
    users, links, basket = index
    f = db.execute("select u,anchor,market from focus order by qid").fetchnumpy()
    n = len(f["u"])
    uid = np.searchsorted(users, f["u"])
    if not np.array_equal(users[uid], f["u"]):
        raise ValueError("Нет истории покупателя")
    contacts = db.execute(
        "select qid,i from personal where contacted>0 order by qid,i"
    ).fetchnumpy()
    ptr = np.searchsorted(contacts["qid"], np.arange(n + 1))
    s = db.execute("""select qid*2+(not in_market)::int side,i,coalesce(same_cat,false)::int sc,
             is_anchor::int anchor,age,strength,idx from seeds order by side,idx""").fetchnumpy()
    split = np.searchsorted(s["side"], np.arange(2 * n + 1))
    lo = np.searchsorted(links[0], s["i"])
    hi = np.searchsorted(links[0], s["i"], side="right")
    seeds = tuple(s[k] for k in ["i", "sc", "anchor", "age", "strength", "idx"]) + (
        lo,
        hi,
    )
    ids, x, size = batch(
        uid, f["market"], f["anchor"], contacts["i"], ptr, split, seeds, links, basket
    )
    k = np.arange(320)
    q, j = np.nonzero(
        (k < size[:, 0, None]) | ((k >= 210) & (k < 210 + size[:, 1, None]))
    )
    frame = pd.DataFrame(x[q, j], columns=COLUMNS)
    frame.insert(0, "in_market", j < 210)
    frame.insert(0, "i", ids[q, j])
    frame.insert(0, "qid", q.astype("i4"))
    return frame


def views(db, lo):
    for name in ["focus", "personal", "seeds"]:
        db.execute(
            f"create or replace temp view {name} as from '{ROOT}/{lo}/{name}.parquet'"
        )


def build(small_only=False):
    set_num_threads(4)
    index = indices()
    with connect() as db:
        for lo, hi in spans(small_only):
            views(db, lo)
            frame = compute(db, index)
            db.register("edges", frame)
            db.execute(f"copy edges to '{ROOT}/{lo}/graph.parquet' (format parquet)")
            db.unregister("edges")
            print(lo, len(frame), time.strftime("%T"), flush=True)
            del frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-only", action="store_true")
    build(parser.parse_args().small_only)
