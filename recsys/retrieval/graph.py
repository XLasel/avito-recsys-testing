"""Два источника соседей, направленные переходы и личная история до среза."""

import argparse
import time

import duckdb

from recsys.retrieval.candidates import DAY, prepare_queries
from recsys.retrieval.factors import ROOT


def history(db, cut):
    # Интервал до следующего действия — приближение времени изучения карточки.
    db.execute(f"""
        create temp table mine as
        with h as (
            select u,i,cat,reg,kind,t,
                lead(t) over(partition by u order by t,kind,i)-t as pause,
                lag(t) over(partition by u order by t,kind,i) as prev
            from log semi join focus using(u) where t<{cut}
        )
        select q.qid,h.i,h.cat=q.cat same_cat,h.reg=q.reg same_reg,h.kind,
            h.i=q.anchor is_anchor,{cut}-h.t age,h.t-h.prev before_gap,
            if(pause<=600,pause,null) as dwell
        from h join focus q using(u)
    """)
    db.execute("""
        create temp table personal as
        with agg as (
            select qid,i,count(*) touches, countif(kind=2) saves,
                min(age) since_last,max(age)-min(age) span,
                min(age) filter(kind=2) since_save, min(age) filter(kind=1) last_view,
                max(age) filter(kind=1) first_view,
                sum(dwell) filter(kind=1) dwell_total, max(dwell) filter(kind=1) dwell_max,
                first(dwell order by age,kind) filter(kind=1) dwell_last,
                min(before_gap) filter(kind=1) entry_gap,
                countif(age<=3600) touches_1h,countif(age<=86400) touches_24h,
                count(distinct age//86400) days_seen, countif(kind=3) contacted
            from mine group by qid,i
        )
        select a.*, c.cat,c.reg,c.loc,q.anchor=a.i is_anchor,
            row_number() over(partition by qid order by since_last,a.i) visit_rank,
            if(saves>0,row_number() over(partition by qid order by since_save nulls last,a.i),null) save_rank,
            rank() over(partition by qid order by dwell_total desc nulls last) dwell_rank,
            count(*) over(partition by qid,loc) loc_count,
            count(*) over(partition by qid) n_seen
        from agg a join focus q using(qid) join catalog c on a.i=c.i and q.cat=c.cat and q.reg=c.reg
    """)
    db.execute("""
        create temp table seeds as
        with items as (
            select qid,i,is_anchor,same_cat, coalesce(same_cat and same_reg,false) in_market,
                 min(age) age,max(kind) strength,min(age) filter(kind=1) view_age
            from mine where age<=1209600 group by all
        )
        select *,row_number() over(partition by qid,in_market order by is_anchor desc,
                same_cat desc,age,i) idx
        from items qualify idx<=40
    """)


def graph(db, cut):
    # Снятые объявления допустимы только как связующее звено.
    db.execute(f"""
        create temp table other as
        select u peer,i,({cut}-max(t))::int age,max(kind) ev,
               ({cut}-max(t) filter(kind=1))::int view_age
        from log semi join seeds using(i)
        where t>={cut - 14 * DAY} and t<{cut} group by all
    """)
    db.execute("""
        create temp table links as
        with degree as (select i,count(*) audience from other group by i having count(*) between 2 and 1000)
        select s.qid,h.peer,s.in_market,h.i,h.view_age,s.idx,s.is_anchor,
            ((1+0.35*(s.strength-1)+0.4*(h.ev-1)+0.9*s.is_anchor::int) * if(s.same_cat,1.0,0.55) /
            (power(4+d.audience,0.42)*(1+sqrt(s.age/86400.0))*
              (1+sqrt(abs(h.age-s.age)/86400.0))))::float weight
        from seeds s join other h using(i) join degree d using(i) join focus q using(qid)
        where q.u<>h.peer
    """)
    db.execute("""
        create temp table shortlist as
        select qid,peer,in_market,sum(weight::double)::float sim,count(*) common,
               max(weight) filter(is_anchor) anchor_sim
        from links group by qid,peer,in_market
        qualify row_number() over(partition by qid,in_market order by sim desc,peer)<=if(in_market,220,110)
    """)
    db.execute(f"""
        create temp table acts as
        select h.u as peer,h.i,c.cat,c.reg,({cut}-h.t)::int age,h.kind
        from log h semi join shortlist s on h.u=s.peer join catalog c using(i)
        where h.t>={cut - 14 * DAY} and h.t<{cut}
    """)
    db.execute("""
        create temp table baskets as
        with items as (
            select peer,i,cat,reg,min(age) age,max(kind) ev,count(*) visits,
                   min(age) filter(kind=1) view_age, min(age) filter(kind=3) msg_age
            from acts group by all
        )
        select *,count(*) over(partition by peer,cat,reg) basket_size from items
        qualify row_number() over(partition by peer,cat,reg order by age,i)<=160
    """)
    # Сравниваем с четырьмя свежими опорами. Повторы одного соседа дают ровно один голос.
    db.execute("""
        create temp table edges as
        with times as (
            select qid,peer,in_market,list(i order by idx) items,list(view_age order by idx) ages
            from links where idx<=4 and view_age is not null group by all
        )
        select s.qid,b.i,s.in_market,b.age,b.ev,b.visits,s.common,
            s.sim/sqrt(6+b.basket_size) as sim,s.anchor_sim,
            list_min(list_transform(list_filter(range(1,len(t.items)+1),lambda k: t.items[k]<>b.i),
                lambda k: abs(t.ages[k]-b.view_age))) gap,
            list_min(list_filter(list_transform(t.ages,lambda x: x-b.view_age),lambda x: x>0)) forward_gap,
            list_min(list_filter(list_transform(t.ages,lambda x: x-b.msg_age),lambda x: x>0)) message_gap
        from shortlist s join focus q using(qid) join baskets b
          on s.peer=b.peer and b.cat=q.cat and b.reg=q.reg and b.i<>q.anchor
        left join times t on t.qid=s.qid and t.peer=s.peer and s.in_market=t.in_market
        anti join (select qid,i from personal where contacted>0) p on p.qid=s.qid and p.i=b.i
    """)
    db.execute("""
        create temp table scores as
        with votes as (
           select *,sim*(1+0.8*(ev-1))*(1+0.22*ln(visits))/(1+sqrt(age/86400.0)) w
           from edges
        )
        select qid,i,in_market,count(*) peers,countif(ev=3) peer_msg,max(common) overlap,
            sum(sim)::float sim_sum,max(sim)::float sim_max,sum(anchor_sim)::float via_anchor,
            sum(w)::float broad, sum(w/(1+sqrt(gap/600.0)))::float session,
            sum(w/(1+sqrt(forward_gap/600.0))) filter(forward_gap<=21600)::float direct,
            sum(w/(1+sqrt(message_gap/600.0))) filter(message_gap<=21600)::float direct_msg,
            countif(forward_gap<=1200) next20,countif(forward_gap<=3600) next60,
            countif(forward_gap<=21600) next360,countif(message_gap<=1200) msg20,
            countif(message_gap<=3600) msg60,countif(message_gap<=21600) msg360,
            min(gap) closest, min(age) peer_latest
        from votes group by all
    """)
    db.execute("""
        create temp table graph as
        with ranks as (
            select *,
             row_number() over(partition by qid,in_market order by broad+coalesce(session,0) desc,i) pos,
             if(direct is not null or direct_msg is not null,
                row_number() over(partition by qid,in_market order by
                    coalesce(direct,0)+2*coalesce(direct_msg,0) desc,i),null) trans_pos
            from scores
        )
        select * from ranks where pos<=if(in_market,170,70) or trans_pos<=40
    """)


def build(day):
    start = time.monotonic()
    out = ROOT / f"day{day}"
    out.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(
        config={"threads": 4, "memory_limit": "4GB", "preserve_insertion_order": False}
    ) as db:
        prepare_queries(db, day)
        history(db, -day * DAY)
        print(day, "history", round(time.monotonic() - start, 1), flush=True)
        graph(db, -day * DAY)
        for table in ["graph", "personal", "mine", "focus", "truth"]:
            db.execute(f"copy {table} to '{out}/{table}.parquet' (format parquet)")
            print(
                day,
                table,
                db.execute(f"select count(*) from {table}").fetchone()[0],
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("days", type=int, nargs="+")
    for day in parser.parse_args().days:
        build(day)
