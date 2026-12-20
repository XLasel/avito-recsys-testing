"""Обучить четыре модели для границы 0 на трёх последних размеченных днях."""

from threadpoolctl import threadpool_limits

from recsys.ranking import features, neural, trees
from recsys.retrieval import factors, graph, latent

DAYS = [1, 2, 3]


def train(reuse=False):
    if not reuse:
        for day in DAYS:
            graph.build(day)
            with threadpool_limits(limits=1, user_api="blas"):
                factors.fit_day(day)
                latent.run(day)
            features.run(day)

    out = trees.folder(DAYS, 0)
    for method in ["clf", "soft"]:
        model = trees.learn(DAYS, method)
        model.save_model(str(out / f"{method}.cbm"))
    for gru in [False, True]:
        neural.fit(DAYS, 0, 10, 42, gru)
    print(f"Модели сохранены в {out}")
