"""Обучение для финального ответа и проверка на отложенных сутках."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

import blend
import factors
import graph
import gru
import intent
import latent
import neural
import prepare
import rank
from paired import compare, per_query

# Дни считаются от конца истории. У большего номера более ранняя дата.
# Для каждого прогноза обе поправки учатся только на прошлом.
INTENT_DAYS = {0: [2, 1], 1: [3, 2], 2: [3], 3: [4], 4: [5], 5: [6]}
BLEND_DAYS = {0: [2, 1], 1: [4, 2], 2: [4], 3: [4], 4: [5]}


def earlier(day, count):
    return list(range(day + 1, day + count + 1))


def base_models(day):
    days = earlier(day, 3)
    out = rank.folder(days, day)
    if day == 0:
        for method in ("clf", "soft"):
            rank.learn(days, method).save_model(str(out / f"{method}.cbm"))
    else:
        rank.run(days, day)
    for recurrent in (False, True):
        neural.fit(days, day, 10, 42, recurrent)
        if day:
            neural.check(days, day, 42, recurrent)
    if day:
        scores = components(out)
        np.save(out / "final.npy", blend.base_score(*scores))
    return out


def components(directory):
    return [np.load(directory / (name + ".npy")) for name in blend.COLUMNS[:4]]


def design(day, directory, five):
    """Прогнозы предыдущих моделей в исходном порядке пар запроса и объявления."""
    data = rank.Data(day)
    base = components(directory)
    score = blend.base_score(*base)
    np.testing.assert_array_equal(score, np.load(directory / "final.npy"))
    shift = intent.Intent(directory).offset(
        intent.day_profile(day), data.sizes, data.x, data.names, score
    )
    return blend.features(*base, five, shift)


def coefficients(day, predictions):
    days = BLEND_DAYS[day]
    if min(days) <= day:
        raise ValueError("Для подбора весов нужны более ранние прогнозы")
    samples = []
    for d in days:
        with np.load(factors.ROOT / f"day{d}" / "data.npz") as data:
            sizes, targets = data["meta"][:, 2:].T
            samples.append(blend.example(predictions[d], sizes, targets, data["y"]))
    return blend.fit(samples)


def validate(predictions):
    report = {}
    rows = []
    for day in (4, 3, 2, 1):
        weights = coefficients(day, predictions)
        x = predictions[day]
        score = x @ weights
        data = rank.Data(day)
        groups = data.sizes, data.targets, data.y
        before = per_query(*groups, blend.base_score(*x[:, :4].T))
        after = per_query(*groups, score)
        rows.append((data.meta[:, 0], before, after))
        report[day] = dict(
            queries=len(data.meta),
            baseline=float(before.mean()),
            weights=dict(zip(blend.COLUMNS, weights.tolist(), strict=True)),
            **data.metrics(score),
        )
        print(day, report[day], flush=True)
    report["pooled"] = compare(*(np.concatenate(v) for v in zip(*rows, strict=True)))
    print(report["pooled"])
    file = factors.ROOT / "validation.json"
    file.write_text(json.dumps(report, indent=2) + "\n")


def train(reuse=False, check=False):
    # При обычном запуске достаточно шести срезов. Для проверки нужны ещё три.
    first = 6 if check else 3
    if not reuse:
        for day in range(1, first + 4):
            graph.build(day)
            with threadpool_limits(limits=1, user_api="blas"):
                factors.fit_day(day)
                latent.run(day)
            prepare.run(day)

    predictions = {}
    last = 1 if check else 0
    for day in range(first, last - 1, -1):
        out = base_models(day)
        if day == first:
            # От самой ранней даты нужны только оценки для моделей намерения.
            continue
        if min(INTENT_DAYS[day]) <= day:
            raise ValueError("Проверьте даты обучения моделей намерения")
        intent.train(INTENT_DAYS[day], out)
        gru.train(earlier(day, 4), out)
        if day:
            predictions[day] = design(day, out, gru.predict(day, out))
        else:
            weights = coefficients(0, predictions)
            blend.save(out, BLEND_DAYS[0], weights)
            print(f"Модели сохранены в {out}")
    if check:
        validate(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse", action="store_true", help="Использовать готовые признаки по дням"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Проверить четыре даты без обучения финальных моделей",
    )
    args = parser.parse_args()
    train(args.reuse, args.validate)
