"""Обучить четыре модели для границы 0 на трёх последних размеченных днях."""

import argparse

from threadpoolctl import threadpool_limits

import factors
import graph
import latent
import neural
import prepare
import rank

DAYS = [1, 2, 3]


def train(reuse=False):
    if not reuse:
        for day in DAYS:
            graph.build(day)
            with threadpool_limits(limits=1, user_api="blas"):
                factors.fit_day(day)
                latent.run(day)
            prepare.run(day)

    out = rank.folder(DAYS, 0)
    for method in ["clf", "soft"]:
        model = rank.learn(DAYS, method)
        model.save_model(str(out / f"{method}.cbm"))
    for gru in [False, True]:
        neural.fit(DAYS, 0, 10, 42, gru)
    print(f"Модели сохранены в {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Использовать признаки готовых дней 1, 2, 3",
    )
    train(parser.parse_args().reuse)
