"""Одна полная проверка от parquet до парного сравнения с исходным CatBoost."""

import argparse
import time

from threadpoolctl import threadpool_limits

import baseline
import compare_models
import factors
import graph
import latent
import neural
import prepare
import rank


def run(test, reuse=False, reuse_models=False):
    if not 1 <= test <= 11:
        raise ValueError("Для трёх дат обучения нужно 1 ≤ test ≤ 11")
    start = time.monotonic()
    days = [test + 1, test + 2, test + 3]
    if not reuse and not reuse_models:
        # Каждый день получает независимую историю, граф и пространство ALS.
        for day in [*days, test]:
            graph.build(day)
            with threadpool_limits(limits=1, user_api="blas"):
                factors.fit_day(day)
                latent.run(day)
            prepare.run(day)
    baseline.run(test + 1, test, reuse or reuse_models)
    rank.run(days, test, reuse_model=reuse_models)
    for gru in [False, True]:
        if not reuse_models:
            neural.fit(days, test, 10, 42, gru)
        neural.check(days, test, 42, gru)
    compare_models.summarize(days, test, weight=0.6, gru=True)
    print(f"Всего {time.monotonic() - start:.1f} с")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--reuse",
        action="store_true",
        help="Взять готовые срезы и заново обучить модели",
    )
    group.add_argument(
        "--reuse-models", action="store_true", help="Загрузить срезы и модели из work"
    )
    args = parser.parse_args()
    run(args.test, args.reuse, args.reuse_models)
