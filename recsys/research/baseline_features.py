"""Сбор признаков на один день. Новый запуск пересчитывает весь срез из Parquet."""

from pathlib import Path

import duckdb
import numpy as np

from recsys.retrieval.candidates import DAY, build_candidates


def collect(db, day):
    build_candidates(db, day)
    cut = -day * DAY
    db.execute(f"""
        create temp view past as
        select user_id as u, item_id as i, event_type as kind,
               ({cut} - event_time_offset_us // 1000000)::int as age
        from 'data/history.parquet' where event_time_offset_us < {cut * 1000000}
    """)
    # Просмотренные и сохранённые предложения, кроме опоры и состоявшихся контактов.
    db.execute("""
        create temp table own as
        select q.qid,h.i,count(*) touches, countif(h.kind='favorite') saves,
               min(age) since_last,max(age)-min(age) span,
               min(age) filter(h.kind='favorite') since_save
        from past h join focus q on h.u=q.u and q.anchor<>h.i
        join catalog c on c.i=h.i and c.cat=q.cat and c.reg=q.reg
        group by q.qid,h.i
        having countif(h.kind='first_text_message')=0
    """)

    # Две группы соседей. Похожие интересы можно обнаружить и по исчезнувшим карточкам.
    db.execute("""
        create temp table candidates as
        with peer_list as (
          select *, row_number() over(partition by qid,absent order by affinity desc,i) pos
          from votes
        ), peers as (
          select qid,i,
             max(affinity) filter(not absent) active_score, max(affinity) filter(absent) archive_score,
             min(pos) filter(not absent) active_rank, min(pos) filter(absent) archive_rank,
             sum(n) peer_count, sum(ses) close_visits, sum(later) next_event
          from peer_list where pos<=100 group by qid,i
        )
        select * from own full join peers using (qid,i)
    """)

    # Для популярных объявлений даже случайных совпадений бывает много.
    db.execute("""
        create temp table demand as
        select i,count(*) actions,max(age) oldest,min(age) latest,
               countif(age<=86400) recent,countif(kind='favorite') favorites,
               countif(kind='first_text_message') messages
        from past semi join (select distinct i from candidates) using(i)
        group by i
    """)

    # Метка и номер запроса никогда не попадают в признаки модели.
    frame = db.execute("""
        select p.qid, p.i as item_id, (t.i is not null)::int as label,
               p.* exclude(qid,i),d.* exclude(i),
               (a.loc=c.loc)::int local_match,
               d.messages/(d.actions+5) contact_rate,
               p.peer_count/(d.actions+1) overlap_ratio,
               p.active_score/sqrt(d.actions+2) rarity,
               case when p.touches>0 then rank() over(partition by p.qid order by since_last nulls last) end visit_rank,
               count(p.touches) over(partition by p.qid) history_length
        from candidates p join focus q using(qid)
        join catalog c on c.i=p.i and c.cat=q.cat and c.reg=q.reg
        join catalog a on a.i=q.anchor
        join demand d on d.i=p.i
        left join truth t on t.u=q.u and t.anchor=q.anchor and t.i=p.i
        order by p.qid,p.i
    """).fetchdf()
    groups = db.execute("select u,anchor,goals from focus order by qid").fetchnumpy()
    sizes = np.bincount(frame.pop("qid"), minlength=len(groups["goals"]))
    ids = frame.pop("item_id").to_numpy(dtype=np.int32)
    y = frame.pop("label").to_numpy(dtype=np.int8)
    # Отдельные массивы для меток и ключей исключают их случайное использование в модели.
    return {
        "meta": np.column_stack(
            [groups["u"], groups["anchor"], sizes, groups["goals"]]
        ),
        "ids": ids,
        "names": np.asarray(frame.columns.tolist()),
        "x": frame.to_numpy(dtype=np.float32, na_value=np.nan),
        "y": y,
    }


def dataset(day, reuse=False):
    path = Path(f"work/day{day}.npz")
    if reuse and path.is_file():
        with np.load(path, allow_pickle=False) as cache:
            return dict(cache)
    path.parent.mkdir(exist_ok=True)
    with duckdb.connect(
        config={"threads": 4, "memory_limit": "4GB", "preserve_insertion_order": False}
    ) as db:
        data = collect(db, day)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(
        f"День {day} · {len(data['meta']):,} запросов · {len(data['y']):,} пар · {len(data['names'])} признаков",
        flush=True,
    )
    return data
