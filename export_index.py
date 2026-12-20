"""Индексы для пакетного расчёта на момент 0. Все входы читаются из data/."""

import argparse
import hashlib
import time
from pathlib import Path

import duckdb
import numpy as np

from graph import history
from latent import recent

ROOT = Path("work/export")
SIZE = 8000


def prediction_folder(root=Path(".")):
    # При смене весов нельзя дозаполнять папку со старыми рекомендациями.
    digest = hashlib.sha256()
    for path in sorted(Path("models").iterdir()):
        if path.suffix in (".pt", ".cbm", ".json"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return root / ROOT / "predictions" / digest.hexdigest()[:16]


def connect():
    ROOT.mkdir(exist_ok=True, parents=True)
    return duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "4GB",
            "temp_directory": str(ROOT / "tmp"),
            "preserve_insertion_order": False,
        }
    )


def save(db, name, query):
    data = db.execute(query).fetchnumpy()
    for col, arr in data.items():
        if np.ma.isMaskedArray(arr):
            arr = arr.filled(-1)
        np.save(ROOT / f"{name}_{col}.npy", arr)
    print(name, len(arr), time.strftime("%T"), flush=True)


def inputs(db):
    db.execute("""create view log as
        select user_id as u,item_id as i, microcat_id as cat, region_id as reg,
               (event_time_offset_us//1000000)::int as t,
               case event_type when 'view' then 1 when 'favorite' then 2 else 3 end as kind
        from 'data/history.parquet' where event_time_offset_us<0""")
    db.execute("""create view catalog as select item_id i,microcat_id cat,region_id reg,
               location_id loc from 'data/catalog.parquet' where region_id is not null""")
    db.execute("""create temp table markets as
            select *, (row_number() over(order by cat,reg)-1)::int as market
            from (select distinct cat,reg from catalog)""")
    db.execute("""create temp table requests as
        with req as (
            select r.request_id,r.user_id u,r.anchor_item_id anchor,c.cat,c.reg,m.market,
                (a.request_id is not null) as small
            from 'data/requests_extra.parquet' r
            left join 'data/requests.parquet' a using(request_id)
            join catalog c on r.anchor_item_id=c.i join markets m using(cat,reg)
        )
        select *, (row_number() over(order by small desc,u,anchor)-1)::int rid from req""")
    n, small, unique = db.execute(
        "select count(*),countif(small),count(distinct request_id) from requests"
    ).fetchone()
    if (n, small, unique) != (539098, 31038, 539098):
        raise ValueError(
            f"Проверить исходные запросы и каталог: {n}, {small}, {unique}"
        )
    db.execute(
        f"copy (from requests order by rid) to '{ROOT}/requests.parquet' (format parquet)"
    )


def graph_index(db):
    db.execute("""create temp table pairs as
        select u,i,(-max(t))::int age,max(kind)::int ev,count(*)::int visits,
            (-max(t) filter(kind=1))::int view_age,(-max(t) filter(kind=3))::int msg_age
        from log where t>=-1209600 group by u,i""")
    db.execute("""create temp table users as select u,(row_number() over(order by u)-1)::int pid
               from (select distinct u from pairs)""")
    save(db, "users", "select u from users order by pid")
    save(
        db,
        "links",
        """select i,pid,age,ev,view_age from pairs join users using(u)
         qualify count(*) over(partition by i) between 2 and 1000 order by i,pid""",
    )
    save(
        db,
        "basket",
        """
         with b as (select pid,i,market,age,ev,visits,view_age,msg_age,
                   count(*) over(partition by pid,market)::int n
            from pairs join users using(u) join catalog using(i) join markets using(cat,reg)
            qualify row_number() over(partition by pid,market order by age,i)<=160)
         select * from b order by pid,market,age,i""",
    )
    db.execute("drop table pairs")
    db.execute("drop table users")


def item_index(db):
    # Статистика спроса не зависит от запроса, считаем один раз.
    db.execute("""
        create temp table demand as
        with past as (select i,kind,-t age from log)
        select i,count(*)::int actions,max(age) oldest,min(age) latest,
            countif(age<=3600)::int hour1,countif(age<=21600)::int hour6,countif(age<=86400)::int recent,
            countif(age<=259200)::int days3,countif(kind=2)::int favorites,
            countif(kind=3)::int messages,
            countif(kind=3 and age<=86400)::int messages_24h,
            countif(kind=2 and age<=86400)::int saves_24h,
            min(age) filter(kind=3) last_msg,min(age) filter(kind=2) last_save,
            sum((case kind when 2 then 2 when 1 then 1 else 5 end)/
                    (1+sqrt(age/3600.0))) filter(age<=86400)::float heat
        from past group by i
    """)
    db.execute("""
        create temp table items as select i,market,loc,d.* exclude(i)
        from catalog join markets using(cat,reg) left join demand d using(i)
    """)
    db.execute("drop table demand")
    db.execute(f"""copy (select * exclude(heat) from items order by market,i)
        to '{ROOT}/items.parquet' (format parquet)""")
    db.execute(f"""copy (with ranked as (
         select i,market,loc,heat,
                row_number() over(partition by market order by heat desc,i) region_pos,
                row_number() over(partition by market,loc order by heat desc,i) city_pos
            from items where heat is not null)
         select * from ranked where region_pos<=45 or city_pos<=25 order by market,i)
        to '{ROOT}/trends.parquet' (format parquet)""")
    db.execute("drop table items")
    print("items", time.strftime("%T"), flush=True)


def spans(small_only=False):
    for start, end in [(0, 31038), (31038, 539098)]:
        for lo in range(start, end, SIZE):
            yield lo, min(end, lo + SIZE)
        if small_only:
            break


def save_profile(db, path):
    from intent import profile

    frame = profile(db)
    frame.insert(0, "qid", np.arange(len(frame), dtype="i4"))
    db.register("profiles", frame)
    db.execute(f"copy profiles to '{path}/intent.parquet' (format parquet)")
    db.unregister("profiles")


def profiles(db, small_only=False):
    # Запросы отсортированы по покупателям. Границы блока помогают читать только нужную историю.
    db.execute(
        """create temp table buyers as select * from log semi join requests using(u) order by u"""
    )
    db.execute("drop view log")
    for lo, hi in spans(small_only):
        path = ROOT / str(lo)
        path.mkdir(exist_ok=True)
        db.execute(
            f"create temp table focus as select *,rid-{lo} qid from requests where rid>={lo} and rid<{hi}"
        )
        start, end = db.execute("select min(u),max(u) from focus").fetchone()
        db.execute(
            f"create temp view log as select * from buyers where u between {start} and {end}"
        )
        history(db, 0)
        save_profile(db, path)
        ids, seq, mask = recent(db, hi - lo)
        np.savez(path / "events.npz", ids=ids, seq=seq, mask=mask)
        for t in ["focus", "personal", "seeds"]:
            db.execute(f"copy {t} to '{path}/{t}.parquet' (format parquet)")
            db.execute(f"drop table {t}")
        db.execute("drop table mine")
        db.execute("drop view log")
        print(lo, "profiles", time.strftime("%T"), flush=True)


def build(small_only=False):
    with connect() as db:
        inputs(db)
        graph_index(db)
        item_index(db)
        profiles(db, small_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-only", action="store_true")
    build(parser.parse_args().small_only)
