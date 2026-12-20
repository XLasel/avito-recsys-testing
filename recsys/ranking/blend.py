"""Объединение оценок четырёх моделей внутри каждого запроса."""

import numpy as np


def blend(clf, soft, choice, gru, sizes):
    """Сначала нормируем оценки каждой модели, затем смешиваем распределения."""
    sizes = np.asarray(sizes)
    if sizes.ndim != 1 or np.any(sizes < 0):
        raise ValueError("Некорректные размеры групп")
    count = int(sizes.sum())
    if any(v.shape != (count,) for v in (clf, soft, choice, gru)):
        raise ValueError("Число оценок не совпадает с числом кандидатов")
    if not count:
        return np.empty(0, dtype=float)

    # У пустых групп нет элементов для reduceat.
    lengths = sizes[sizes > 0]
    starts = lengths.cumsum() - lengths

    def probabilities(values):
        z = values.astype(float)
        peaks = np.maximum.reduceat(z, starts)
        e = np.exp(z - np.repeat(peaks, lengths))
        return e / np.repeat(np.add.reduceat(e, starts), lengths)

    return (
        0.16 * probabilities(clf)
        + 0.24 * probabilities(soft)
        + 0.30 * probabilities(choice)
        + 0.30 * probabilities(gru)
    )
