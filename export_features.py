"""Сбор тех же признаков, что в prepare.py, по частям без записи больших матриц."""

import numpy as np
from numba import njit, prange

from export_index import ROOT
from factors import ROOT as LAB
from prepare import summarize_history


@njit(cache=True, parallel=True)
def positions(markets, ptr, keys, qid, ids):
    idx = np.empty(len(ids), np.int32)
    for r in prange(len(ids)):
        m = markets[qid[r]]
        a, b = ptr[m], ptr[m + 1]
        j = a + np.searchsorted(keys[a:b], ids[r])
        idx[r] = j if j < b and keys[j] == ids[r] else -1
    return idx


def catalog(db):
    # Все источники, включая ALS, используют объявления хотя бы с одним событием.
    df = db.execute(f"""select i,market,loc,heat,city_pos,region_pos,d.* exclude(i,market,loc)
        from '{ROOT}/items.parquet' d left join '{ROOT}/trends.parquet' using(market,i,loc)
        where actions>0 order by market,i""").fetchdf()
    ids = df.pop("i").to_numpy("i4")
    markets = df.pop("market").to_numpy("i4")
    loc = df.pop("loc").to_numpy("i4")
    ptr = np.searchsorted(markets, np.arange(markets.max() + 2))
    names = list(df.columns)
    features = np.ascontiguousarray(df.to_numpy("f4", na_value=np.nan))
    del df
    # Для каждого индекса сохраняем номер вектора в своей микрокатегории.
    vec_index = np.zeros(len(ids), dtype="i4")
    vectors = [np.zeros((1, 48), "f4")]
    count = 1
    lookup = db.execute(
        f"select distinct cat,market from '{ROOT}/requests.parquet' order by cat,market"
    ).fetchall()
    for c in sorted({c for c, m in lookup}):
        with np.load(LAB / f"als0/cat={c}.npz") as f:
            keys, vec = f["items"], f["item"]
        for cat, m in lookup:
            if c != cat or m + 1 >= len(ptr):
                continue
            start, end = ptr[m : m + 2]
            part = ids[start:end]
            ix = np.searchsorted(keys, part).clip(max=len(keys) - 1)
            ok = keys[ix] == part
            vec_index[start:end][ok] = np.arange(count, count + ok.sum())
            vectors.append(vec[ix[ok]])
            count += int(ok.sum())
    return ids, ptr, loc, names, features, vec_index, np.vstack(vectors)


def block(db, lo, hi):
    path = ROOT / str(lo)
    for t in ["focus", "personal", "graph"]:
        db.execute(f"create or replace temp view {t} as from '{path}/{t}.parquet'")
    db.execute("drop table if exists summary")
    db.execute("drop table if exists places")
    summarize_history(db)
    with np.load(path / "queries.npz") as f:
        data = dict(f)
    data.update(
        db.execute(
            "select request_id,market,u,anchor anchor_id from focus order by qid"
        ).fetchnumpy()
    )
    data["summary"] = db.execute(
        "select * exclude(qid,home) from summary order by qid"
    ).fetchdf()
    data["history"] = db.execute(
        f"select * from '{path}/intent.parquet' order by qid"
    ).fetchdf()
    if not np.array_equal(data["history"].pop("qid"), np.arange(hi - lo)):
        raise ValueError("Порядок профилей расходится с запросами")
    if len(data["summary"]) != hi - lo:
        raise ValueError("Нет истории для опоры")
    db.execute(
        f"""create or replace temp view trends as from '{ROOT}/trends.parquet'"""
    )
    db.execute("""create or replace temp table popular as
        with hot as (
           select qid,i from focus join trends using(market) where region_pos<=45
           union all select qid,i from focus join summary using(qid) join trends using(market)
           where loc=home and city_pos<=25
        )
        select h.qid,h.i from hot h anti join personal p on h.qid=p.qid and h.i=p.i""")
    return data


def keys(q, i):
    # Из старших битов восстанавливаем номер запроса, из младших — знаковый ID.
    return (np.asarray(q, dtype="i8") << 32) + np.asarray(i, dtype="i8")


def split_keys(k):
    return ((k + 2**31) >> 32).astype("i4"), k.astype("i4")


def combine(db, data, lo, hi):
    condition = f"qid>={lo} and qid<{hi}"
    own = db.execute(f"""select qid,i,* exclude(qid,i,cat,reg,loc,is_anchor,contacted,loc_count,n_seen)
        from personal where contacted=0 and not is_anchor and {condition}""").fetchdf()
    graph = db.execute(f"select * from graph where {condition}").fetchdf()
    hot = db.execute(f"select qid,i from popular where {condition}").fetchnumpy()
    q, r = np.nonzero(np.arange(60) < data["lengths"][lo:hi, None])
    q += lo
    p = keys(own.pop("qid"), own.pop("i"))
    g = keys(graph.pop("qid"), graph.pop("i"))
    active = graph.pop("in_market").to_numpy()
    a = keys(q, data["extra"][q, r])
    h = keys(hot["qid"], hot["i"])
    pool = np.unique(np.concatenate([p, g, a, h]))
    qid, ids = split_keys(pool)
    ext = [
        "broad",
        "session",
        "peers",
        "pos",
        "direct",
        "via_anchor",
        "sim_max",
        "peer_msg",
        "overlap",
        "trans_pos",
    ]
    sources = [
        (
            list(own.columns),
            np.searchsorted(pool, p),
            own.to_numpy("f4", na_value=np.nan),
        ),
        (
            list(graph.columns),
            np.searchsorted(pool, g[active]),
            graph[active].to_numpy("f4", na_value=np.nan),
        ),
        (
            [
                "ext_broad",
                "ext_session",
                "ext_peers",
                "ext_pos",
                "ext_direct",
                "ext_anchor",
                "ext_max",
                "ext_msg",
                "ext_overlap",
                "ext_trans",
            ],
            np.searchsorted(pool, g[~active]),
            graph[~active][ext].to_numpy("f4", na_value=np.nan),
        ),
        (["als_rank"], np.searchsorted(pool, a), r[:, None] + 1),
    ]
    return qid, ids, sources


@njit(cache=True, parallel=True)
def derive(x):
    # Порядок столбцов сверяется со схемой моделей. Формулы соответствуют SELECT в prepare.matrix.
    for j in prange(len(x)):
        v = x[j]
        v["contact_rate"] = v["messages"] / (v["actions"] + 5)
        v["favorite_rate"] = v["favorites"] / (v["actions"] + 5)
        v["conversion_24h"] = v["messages_24h"] / (v["recent"] + 4)
        v["fresh"] = (1 + v["recent"]) / (5 + v["actions"])
        v["surge"] = (1 + v["hour1"]) / (2 + v["recent"])
        v["per_day"] = v["actions"] / (1 + v["oldest"] / 86400.0)
        v["overlap_ratio"] = v["peers"] / (v["actions"] + 1)
        v["rarity"] = v["broad"] / np.sqrt(v["actions"] + 2)
        v["peer_rate"] = v["peer_msg"] / (1 + v["peers"])
        v["msg_share"] = v["peer_msg"] / (1 + v["messages"])
        v["session_ratio"] = v["session"] / (0.00001 + v["broad"])
        v["best_share"] = v["sim_max"] / v["sim_sum"]
        v["next_ratio"] = v["next20"] / (1 + v["peers"])
        v["ext_ratio"] = v["ext_peers"] / (1 + v["actions"])
        v["loc_share"] = v["loc_items"] / v["history_length"]
        v["loc_freq"] = v["loc_actions"] / v["total_touches"]
        v["dwell_share"] = v["dwell_total"] / (v["total_dwell"] + 1)
        v["gap_to_anchor"] = v["since_last"] - v["anchor_age"]
        v["after_save"] = v["since_save"] - v["last_view"]
        v["gap_contact"] = v["since_last"] - v["since_contact"]
        v["view_share"] = v["touches"] / v["total_touches"]
        v["recency_ratio"] = v["since_last"] / (1 + v["prev_age"])
        v["save_share"] = v["saves"] / (v["n_saved"] + 1)
        v["visit_frac"] = v["visit_rank"] / v["history_length"]


def matrix(db, data, cat, lo, hi, names):
    q, ids, sources = combine(db, data, lo, hi)
    keys_i, ptr, locations, cols, features, index, all_vec = cat
    ix = positions(data["market"], ptr, keys_i, q, ids)
    if np.any(ix < 0):
        raise ValueError("Кандидат отсутствует в своём сегменте каталога")
    loc = locations[ix]
    x = np.full((len(q), len(names)), np.nan, "f4")

    def fill(columns, rows, values):
        i = names.index(columns[0])
        if names[i : i + len(columns)] != columns:
            raise ValueError(f"Другая схема признаков {columns}")
        x[rows, i : i + len(columns)] = values

    for columns, rows, values in sources:
        fill(columns, rows, values)
    summary = data["summary"]
    fill(list(summary.columns), slice(None), summary.to_numpy("f4", na_value=np.nan)[q])
    fill(cols, slice(None), features[ix])
    places = db.execute(f"""select p.*,s.home from places p join summary s using(qid)
            where qid>={lo} and qid<{hi} order by qid,loc""").fetchdf()
    kp = keys(places.pop("qid"), places.pop("loc"))
    home = places.pop("home").to_numpy("i4")
    k = keys(q, loc)
    j = np.searchsorted(kp, k).clip(max=len(kp) - 1)
    ok = kp[j] == k
    fill(list(places.columns), ok, places.to_numpy("f4", na_value=np.nan)[j[ok]])
    match = names.index("local_match")
    x[:, match] = 0
    x[ok, match] = home[j[ok]] == loc[ok]
    # Именованное представление той же матрицы без копирования.
    records = x.view(np.dtype([(col, "f4") for col in names])).reshape(-1)
    derive(records)
    vectors = all_vec[index[ix]]
    lengths = np.linalg.norm(vectors, axis=1)
    scores = {}
    for name in ["buyer", "anchor", "context"]:
        v = data[name]
        dot = np.einsum("ij,ij->i", v[q], vectors)
        scores[name + "_dot"] = dot
        size = np.linalg.norm(v, axis=1)[q]
        if name != "context":
            scores[name + "_norm"] = size
        scores[name + "_cos"] = dot / np.maximum(1e-8, size * lengths)
    scores["item_norm"] = lengths
    fill(list(scores), slice(None), np.column_stack(list(scores.values())))
    vectors /= np.maximum(1e-8, lengths[:, None])
    return np.bincount(q - lo, minlength=hi - lo), ids, x, vectors.astype("f2")
