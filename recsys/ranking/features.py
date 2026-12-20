"""Матрица признаков для нового поиска. Группы без совпадений остаются в оценке."""

import argparse
import time

import duckdb
import numpy as np

from recsys.retrieval.candidates import DAY
from recsys.retrieval.factors import ROOT
from recsys.retrieval.latent import add_vectors


def summarize_history(db):
    db.execute("""
        create temp table summary as
        select qid, max(loc) filter(is_anchor) home, max(since_last) filter(is_anchor) anchor_age,
            max(touches) filter(is_anchor) anchor_views,max(saves) filter(is_anchor) anchor_saves,
            count(*) history_length,countif(saves>0) n_saved,sum(contacted) n_contacts,
            min(since_last) filter(contacted>0) since_contact,sum(dwell_total) total_dwell,
            min(since_last) filter(not is_anchor) prev_age,
            countif(since_last<=3600) seen_1h,countif(since_last<=86400) seen_24h,
            sum(touches) total_touches
        from personal group by qid
    """)
    db.execute("""
        create temp table places as
        select qid,loc,count(*) loc_items,sum(touches) loc_actions,
            min(since_last) loc_recent,sum(saves) loc_saves,sum(contacted) loc_contacts
        from personal group by qid,loc
    """)


def collect_pool(db, day):
    cut = -DAY * day
    for name in ["mine", "focus", "personal", "graph", "extra", "truth"]:
        db.execute(f"create view {name} as from '{ROOT}/day{day}/{name}.parquet'")
    db.execute("""create view catalog as select item_id i,microcat_id cat,region_id reg,
               location_id loc from 'data/catalog.parquet' where region_id is not null""")
    db.execute(f"""create view past as select item_id i,event_type kind,
                ({cut}-event_time_offset_us//1000000)::int age
               from 'data/history.parquet' where event_time_offset_us<{cut * 1000000}""")
    summarize_history(db)
    # Свежие и популярные объявления, в том числе для запросов без соседей.
    db.execute("""
        create temp table trends as
        with hot as (
            select i,sum((case kind when 'favorite' then 2 when 'view' then 1 else 5 end)/
                    (1+sqrt(age/3600.0)))::float heat
            from past where age<=86400 group by i
        ), ranked as (
            select i,cat,reg,loc,heat,
                row_number() over(partition by cat,reg order by heat desc,i) region_pos,
                row_number() over(partition by cat,reg,loc order by heat desc,i) city_pos
            from hot join catalog using(i)
        )
        select * from ranked where region_pos<=45 or city_pos<=25
    """)
    db.execute("""
        create temp table pool as
        with all_items as (
            select qid,i from personal where contacted=0 and not is_anchor
            union all select qid,i from graph
            union all select qid,i from extra
            union all select qid,i from focus join trends using(cat,reg) where region_pos<=45
            union all select qid,i from focus join summary using(qid) join trends using(cat,reg)
                 where loc=home and city_pos<=25
        ), unique_items as (select distinct qid,i from all_items)
        select p.qid,p.i,c.loc from unique_items p join focus q using(qid)
        join catalog c on p.i=c.i and q.reg=c.reg and q.cat=c.cat
        anti join (select qid,i from personal where contacted>0) x on p.qid=x.qid and p.i=x.i
        where p.i<>q.anchor
    """)
    db.execute("""
        create temp table demand as
        select i,count(*) actions,max(age) oldest,min(age) latest,
            countif(age<=3600) hour1,countif(age<=21600) hour6,countif(age<=86400) recent,
            countif(age<=259200) days3,countif(kind='favorite') favorites,
            countif(kind='first_text_message') messages,
            countif(kind='first_text_message' and age<=86400) messages_24h,
            countif(kind='favorite' and age<=86400) saves_24h,
            min(age) filter(kind='first_text_message') last_msg,
            min(age) filter(kind='favorite') last_save
        from past semi join (select distinct i from pool) using(i) group by i
    """)


def matrix(db):
    groups = db.execute("select u,anchor,goals from focus order by qid").fetchnumpy()
    n = len(groups["u"])
    total = db.execute("select count(*) from pool").fetchone()[0]
    # Небольшие порции экономят память при соединении широких таблиц.
    ids = np.empty(total, "i4")
    y = np.empty(total, "i1")
    sizes = np.zeros(n, "i4")
    offset = 0
    for lo in range(0, n, 1600):
        hi = lo + 1600
        frame = db.execute(f"""
            select p.qid,p.i,(t.i is not null)::int as label,
                a.* exclude(qid,i,cat,reg,loc,is_anchor,contacted,loc_count,n_seen),
                s.* exclude(qid,home),l.* exclude(qid,loc), (s.home=p.loc)::int local_match,
                g.* exclude(qid,i,in_market),
                e.broad ext_broad,e.session ext_session,e.peers ext_peers,e.pos ext_pos,
                e.direct ext_direct,e.via_anchor ext_anchor,e.sim_max ext_max,e.peer_msg ext_msg,
                e.overlap ext_overlap,e.trans_pos ext_trans,z.als_rank,
                h.heat,h.city_pos,h.region_pos,d.* exclude(i),
                d.messages/(d.actions+5) contact_rate,d.favorites/(d.actions+5) favorite_rate,
                d.messages_24h/(d.recent+4) conversion_24h,
                (1+d.recent)/(5+d.actions) fresh,(1+d.hour1)/(2+d.recent) surge,
                d.actions/(1+d.oldest/86400.0) per_day,
                g.peers/(d.actions+1) overlap_ratio,g.broad/sqrt(d.actions+2) rarity,
                g.peer_msg/(1+g.peers) peer_rate,g.peer_msg/(1+d.messages) msg_share,
                g.session/(0.00001+g.broad) session_ratio,g.sim_max/g.sim_sum best_share,
                g.next20/(1+g.peers) next_ratio,e.peers/(1+d.actions) ext_ratio,
                l.loc_items/s.history_length loc_share,l.loc_actions/s.total_touches loc_freq,
                a.dwell_total/(s.total_dwell+1) dwell_share,
                a.since_last-s.anchor_age gap_to_anchor,a.since_save-a.last_view after_save,
                a.since_last-s.since_contact gap_contact,a.touches/s.total_touches view_share,
                a.since_last/(1+s.prev_age) recency_ratio,a.saves/(s.n_saved+1) save_share,
                a.visit_rank/s.history_length visit_frac
            from pool p join focus q using(qid) join summary s using(qid)
            left join personal a using(qid,i)
            left join places l on l.qid=p.qid and l.loc=p.loc
            left join graph g on g.qid=p.qid and g.i=p.i and g.in_market
            left join graph e on e.qid=p.qid and e.i=p.i and not e.in_market
            left join extra z on z.qid=p.qid and z.i=p.i
            left join trends h on h.i=p.i
            left join demand d on d.i=p.i
            left join truth t on t.u=q.u and t.anchor=q.anchor and t.i=p.i
            where p.qid>={lo} and p.qid<{hi} order by p.qid,p.i
        """).fetchdf()
        rows = slice(offset, offset + len(frame))
        sizes += np.bincount(frame.pop("qid"), minlength=n).astype("i4")
        ids[rows] = frame.pop("i")
        y[rows] = frame.pop("label")
        if lo == 0:
            names = list(frame.columns)
            x = np.empty((total, len(names)), dtype="f4")
        x[rows] = frame.to_numpy(dtype="f4", na_value=np.nan)
        offset += len(frame)
        del frame
    if offset != total or int(sizes.sum()) != total:
        raise ValueError("Количество кандидатов изменилось после соединения таблиц")
    ends = sizes.cumsum()
    if len(np.setdiff1d(np.flatnonzero(ids[1:] <= ids[:-1]) + 1, ends)):
        raise ValueError("Повтор объявления или неверный порядок кандидатов")
    meta = np.column_stack([groups["u"], groups["anchor"], sizes, groups["goals"]])
    return meta, ids, y, x, names


def run(day):
    start = time.monotonic()
    path = ROOT / f"day{day}"
    with duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "3GB",
            "temp_directory": str(path / "temp"),
            "preserve_insertion_order": False,
        }
    ) as db:
        collect_pool(db, day)
        print(day, "pool", round(time.monotonic() - start, 1), flush=True)
        meta, ids, y, x, names = matrix(db)
    np.save(path / "features.npy", x)
    del x
    scores = add_vectors(day, meta, ids)
    np.savez(
        path / "data.npz",
        meta=meta,
        ids=ids,
        y=y,
        names=np.array(names),
        latent=np.column_stack(list(scores.values())),
        latent_names=np.array(list(scores)),
    )
    print(
        day, len(y), y.sum(), len(names), round(time.monotonic() - start, 1), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("days", type=int, nargs="+")
    for day in parser.parse_args().days:
        run(day)
