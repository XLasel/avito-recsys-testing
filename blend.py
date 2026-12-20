"""Как объединить прогнозы моделей по примерам из предыдущих суток."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from metrics import _IDEAL

COLUMNS = ("clf", "soft", "choice42", "choicegru42", "five_gru", "intent")
START = np.array([0.16, 0.24, 0.20, 0.20, 0.20, 1.0])
PENALTY = np.array([0.04] * 5 + [0.008])


def base_score(clf, soft, choice, recurrent):
    # Две модели намерения обучены на оценках исходного ансамбля.
    return 0.4 * (0.4 * clf + 0.6 * soft) + 0.6 * (0.5 * (choice + recurrent))


def features(clf, soft, choice, recurrent, five, offset):
    x = np.column_stack((clf, soft, choice, recurrent, five, offset)).astype("f4")
    if not np.isfinite(x).all():
        raise ValueError("Проверьте баллы моделей")
    return x


def example(x, sizes, targets, labels):
    """Каждое сообщение учитываем с поправкой на идеальный DCG запроса."""
    if (sizes <= 0).any() or (targets <= 0).any() or sizes.sum() != len(x):
        raise ValueError("Для обучения нужны непустые группы и цели")
    starts = sizes.cumsum() - sizes
    hits = labels * np.repeat(1 / _IDEAL[np.minimum(targets, 10)], sizes)
    # Если поиск не нашёл ни одной цели, для обучения порядка нет сигнала.
    weights = np.add.reduceat(hits, starts)
    return x.astype(float), sizes, starts, weights, hits


def objective(coef, samples):
    """Минимизируем отрицательный логарифм вероятности выбора внутри запроса."""
    loss, total = 0.0, 0.0
    grad = np.zeros_like(coef)
    for x, sizes, starts, weights, hits in samples:
        score = x @ coef
        diff = score - np.repeat(np.maximum.reduceat(score, starts), sizes)
        prob = np.exp(diff)
        denom = np.add.reduceat(prob, starts)
        loss += weights @ np.log(denom) - hits @ diff
        grad += x.T @ (prob * np.repeat(weights / denom, sizes) - hits)
        total += weights.sum()
    if not total:
        raise ValueError("Не нашлось сообщений среди кандидатов")
    delta = coef - START
    loss = loss / total + 0.5 * PENALTY @ (delta**2)
    return loss, grad / total + PENALTY * delta


def fit(samples):
    with threadpool_limits(1, user_api="blas"):
        result = minimize(
            objective,
            START,
            args=(samples,),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1.0)] * 5 + [(0.0, 1.5)],
            options={"maxiter": 80},
        )
    if not result.success:
        raise ValueError(result.message)
    return result.x


def save(directory, days, coef):
    info = {
        "days": list(days),
        "weights": dict(zip(COLUMNS, coef.tolist(), strict=True)),
    }
    (Path(directory) / "blend.json").write_text(json.dumps(info, indent=2) + "\n")


def load(directory):
    info = json.loads((Path(directory) / "blend.json").read_text())
    weights = info["weights"]
    if set(weights) != set(COLUMNS):
        raise ValueError("Набор коэффициентов не соответствует моделям")
    coef = np.array([weights[k] for k in COLUMNS], dtype=float)
    if not np.isfinite(coef).all() or (coef <= 0).all() or (coef < 0).any():
        raise ValueError("Некорректные коэффициенты")
    return coef
