"""Поиск соседей по общей истории. В кандидаты попадают только доступные карточки."""

DAY = 86400


def prepare_queries(db, day):
    """Построить запросы и разметку в рамках одного временного среза."""
    if not 1 <= day <= 14:
        raise ValueError("Для эксперимента нужны 14 дней истории и сутки разметки")
    cut = -day * DAY

    # Отдельное соединение на каждый день. SQL всегда выполняется заново.
    def make(name, sql):
        db.execute(f"create temp table {name} as " + sql)

    db.execute("""create temp view log as
        select user_id as u,item_id as i, microcat_id as cat, region_id as reg,
               (event_time_offset_us//1000000)::int as t,
               case event_type when 'view' then 1 when 'favorite' then 2 else 3 end as kind
        from 'data/history.parquet' """)
    db.execute(
        "create temp view catalog as select item_id as i,microcat_id as cat,region_id as reg,location_id as loc from 'data/catalog.parquet' where region_id is not null"
    )
    make(
        "queries",
        f"""with a as (
        select h.u,c.cat,c.reg,h.i,h.t from log h join catalog c using(i)
        where h.t>={cut - 21600} and h.t<{cut} and h.kind=1)
        select u,cat,reg,first(i order by t desc, i) as anchor from a group by all""",
    )
    # События после среза нужны для разметки и выбора запросов для оценки.
    make(
        "truth",
        f"""with possible as (
          select distinct q.u,q.anchor,q.cat,q.reg,h.i from log h join catalog c using(i) join queries q
          on h.u=q.u and q.cat=c.cat and q.reg=c.reg and q.anchor<>h.i
          where h.t>={cut} and h.t<{cut + DAY} and h.kind=3)
          select p.* from possible p anti join (select u,i from log where t<{cut} and kind=3) b using(u,i)""",
    )
    make(
        "focus",
        """select row_number() over(order by u,anchor)-1 qid,* from (select u,anchor,cat,reg,count(*) goals from truth group by all)""",
    )


def build_candidates(db, day):
    prepare_queries(db, day)
    cut = -day * DAY

    def make(name, sql):
        db.execute(f"create temp table {name} as " + sql)

    # Для локальной оценки достаточно запросов с целями. В признаках используем только прошлое.
    # Берём историю по всей микрокатегории. Снятая карточка тоже полезна для поиска соседей.
    make(
        "source",
        f"""select q.qid,h.i,max(h.t) as last_t, max(kind) as strength,
               coalesce(bool_or(h.i=q.anchor),false) as is_anchor
         from focus q join log h on q.u=h.u and q.cat=h.cat
         where h.t<{cut} and h.t>={cut - 14 * DAY} group by all""",
    )
    # Не более 40 опор отдельно для доступных и отсутствующих в каталоге карточек.
    make(
        "seed",
        """select s.*,c.i is null as absent from source s left join catalog c using(i)
        qualify row_number() over(partition by qid,c.i is null order by is_anchor desc,last_t desc,s.i)<=40""",
    )
    # Оставляем других покупателей, которые успели открыть те же объявления до среза.
    make(
        "shared",
        f"""select h.u as peer,h.i,min(h.t) t,max(kind) ev from log h semi join seed s using(i)
         where h.t<{cut} and h.t>={cut - 14 * DAY} group by all""",
    )
    make("degrees", """select i,count(*) audience from shared group by i""")
    # Снижаем вес популярных объявлений и совпадений, далёких по времени.
    make(
        "neighbors",
        f"""with hits as (
         select q.qid,h.peer,s.absent,h.i,h.t,s.strength,h.ev,s.is_anchor,
               (1+0.35*(s.strength-1)+0.3*(h.ev-1)+0.6*s.is_anchor::int) /
               (power(4+d.audience,0.44)*(1+sqrt(({cut}-s.last_t)/86400.0))*(1+sqrt(abs(h.t-s.last_t)/86400.0))) weight
         from seed s join shared h using(i) join degrees d using(i) join focus q using(qid)
         where q.u<>h.peer and d.audience between 2 and 600)
         select *,sum(weight) over(partition by qid,peer,absent) affinity from hits""",
    )
    # От каждого соседа берём действия с допустимыми объявлениями в пределах шести часов.
    make(
        "events",
        f"""select h.u as peer, h.i, c.cat,c.reg,h.t,h.kind from log h
         semi join (select distinct peer from neighbors) n on h.u=n.peer
         join catalog c using(i) where h.t<{cut} and h.t>={cut - 14 * DAY} """,
    )
    # По 90 соседей для каждой из двух групп опор. Исключаем контакты за всю историю.
    make(
        "votes",
        f"""with short as (
         select qid, peer, absent, max(affinity) sim from neighbors group by qid,peer,absent
         qualify row_number() over(partition by qid,absent order by sim desc,peer)<=90),
         act as (
          select s.qid, s.peer,s.absent,s.sim,h.i,h.kind,h.t from short s
          join focus q using(qid) join events h on h.peer=s.peer and h.cat=q.cat and h.reg=q.reg and h.i<>q.anchor
          anti join (select u,i from log where t<{cut} and kind=3) b on q.u=b.u and h.i=b.i
         ), by_peer as (
           select a.qid,a.absent,a.peer,a.i,max(a.sim) sim, max(kind) intent, min(abs(a.t-n.t)) gap,
           max(a.t) most_recent, min(case when a.t>n.t then a.t-n.t end) forward_gap
           from act a join neighbors n on a.qid=n.qid and a.absent=n.absent and a.peer=n.peer
           where a.i<>n.i and abs(a.t-n.t)<=21600 group by all)
         select qid,i,absent,count(*) n,
           sum(sim*(1+0.8*(intent-1))/(1+sqrt(gap/1800.0))/(1+sqrt(({cut}-most_recent)/86400.0))) affinity,
           sum(if(gap<=1200,sim*(1+0.9*(intent-1))/(1+sqrt(gap/300.0)),0)) ses,
           sum(if(forward_gap<=3600,sim*(1+1.25*(intent-1))/(1+sqrt(forward_gap/600.0)),0)) later
           from by_peer group by all""",
    )
