"""Одна полная проверка от parquet до парного сравнения с исходным CatBoost."""

import time

from threadpoolctl import threadpool_limits

from recsys.ranking import features, neural, trees
from recsys.research import baseline, compare
from recsys.retrieval import factors, graph, latent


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
            features.run(day)
    baseline.run(test + 1, test, reuse or reuse_models)
    trees.run(days, test, reuse_model=reuse_models)
    for gru in [False, True]:
        if not reuse_models:
            neural.fit(days, test, 10, 42, gru)
        neural.check(days, test, 42, gru)
    compare.summarize(days, test, weight=0.6, gru=True)
    print(f"Всего {time.monotonic() - start:.1f} с")
