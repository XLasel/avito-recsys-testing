"""Факторизация по микрокатегориям. Один независимый набор векторов на дату."""

import argparse
import time
from pathlib import Path

import duckdb
import implicit
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from recsys.retrieval.candidates import DAY

ROOT = Path("work/training")


def fit_category(rows):
    users, ui = np.unique(rows["u"], return_inverse=True)
    items, ii = np.unique(rows["i"], return_inverse=True)
    value = (1 + 1.9 * np.log1p(rows["cnt"]) + 1.75 * (rows["intent"] - 1)) / np.sqrt(
        1 + rows["age"] / (5 * DAY)
    )
    x = sparse.csr_matrix(
        (value.astype("f4"), (ui, ii)), shape=(len(users), len(items))
    )
    model = implicit.als.AlternatingLeastSquares(
        factors=48,
        iterations=7,
        regularization=0.12,
        alpha=3.0,
        random_state=734,
        num_threads=4,
        use_gpu=False,
    )
    model.fit(x, show_progress=False)
    return {
        "users": users,
        "items": items,
        "buyer": model.user_factors,
        "item": model.item_factors,
    }


def fit_day(day):
    if not 0 <= day <= 14:
        raise ValueError(day)
    start = time.monotonic()
    out = ROOT / f"als{day}"
    out.mkdir(exist_ok=True, parents=True)
    cut = -DAY * day
    with duckdb.connect(
        config={"threads": 4, "memory_limit": "4GB", "preserve_insertion_order": False}
    ) as db:
        db.execute(f"""copy (
             select user_id u,item_id i,microcat_id cat,
               ({cut}-max(event_time_offset_us//1000000))::int age,
               count(*)::int cnt, max(case event_type when 'view' then 1 when 'favorite' then 3 else 5 end) as intent
             from 'data/history.parquet'
             where event_time_offset_us>={(cut - 10 * DAY) * 1000000} and event_time_offset_us<{cut * 1000000}
             group by user_id,item_id,microcat_id
             ) to '{out}/parts' (format parquet, partition_by (cat), overwrite)""")
        for part in sorted((out / "parts").glob("cat=*")):
            rows = db.execute(f"""with eligible as (
                 select i from '{part}/*.parquet' group by i having count(*)>=2)
                 select u,i,cnt,intent,age from '{part}/*.parquet' semi join eligible using(i)
                 qualify count(*) over(partition by u)>=2 order by u,i""").fetchnumpy()
            if len(rows["i"]):
                np.savez(out / f"{part.name}.npz", **fit_category(rows))
            print(
                day,
                part.name,
                len(rows["i"]),
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("days", type=int, nargs="+")
    with threadpool_limits(limits=1, user_api="blas"):
        for day in parser.parse_args().days:
            fit_day(day)
