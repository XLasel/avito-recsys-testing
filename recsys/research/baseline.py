"""Обучение на более раннем дне и оценка на следующем временном срезе."""

import argparse
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from recsys.metrics import evaluate
from recsys.research.baseline_features import dataset


def train(data):
    sizes, targets = data["meta"][:, 2:].T
    # Для запроса с большим числом целей вес каждой строки меньше.
    ideal = np.r_[0, (1 / np.log2(np.arange(2, 12))).cumsum()]
    w = np.repeat(1 / ideal[np.minimum(targets, 10)], sizes)
    y = data["y"]
    keep = (y > 0) | (np.random.default_rng(42).random(len(y)) < 0.2)
    model = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.13,
        random_seed=42,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(data["x"][keep], y[keep], sample_weight=w[keep])
    return model


def run(train_day, eval_day, reuse):
    if not 1 <= eval_day < train_day <= 14:
        raise ValueError(
            "День обучения должен предшествовать дню оценки. Допустимо 1 ≤ eval < train ≤ 14."
        )
    fit_data = dataset(train_day, reuse)
    schema = fit_data["names"]
    model = train(fit_data)
    del fit_data

    test = dataset(eval_day, reuse)
    if not np.array_equal(schema, test["names"]):
        raise ValueError(
            "Признаки обучения и проверки различаются. Пересоберите оба среза."
        )
    scores = model.predict(test["x"], prediction_type="RawFormulaVal", thread_count=4)
    sizes, targets = test["meta"][:, 2:].T
    result = evaluate(sizes, targets, test["y"], scores)
    report = dict(
        train_day=train_day,
        eval_day=eval_day,
        queries=len(targets),
        targets=int(targets.sum()),
        candidates=len(scores),
        **result,
    )
    path = Path(f"work/baseline_{train_day}_{eval_day}")
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(path.with_suffix(".npy"), scores)
    print(report, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-day", type=int, default=2)
    parser.add_argument("--eval-day", type=int, default=1)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Использовать сохранённые массивы признаков",
    )
    args = parser.parse_args()
    run(args.train_day, args.eval_day, args.reuse)
