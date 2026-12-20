"""Пять GRU с одинаковыми обучающими примерами и разными начальными весами."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import neural
import rank

SEEDS = (73, 101, 211, 307, 419)
SAMPLE_SEED = 73


def _network(names, seed):
    torch.manual_seed(seed)
    net = neural.Choice(names, True)
    # В опыте с тремя целями первый выход отвечал за сообщение.
    # Оставляем ту же инициализацию и обучаем только этот выход.
    net.head[-1] = torch.nn.Linear(32, 3)
    return net


def _fit(net, batches, rng):
    batches = batches.copy()
    rng = deepcopy(rng)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    for epoch in range(10):
        rng.shuffle(batches)
        if epoch == 8:
            opt.param_groups[0]["lr"] = 0.001
        for group, q in batches:
            args, ix = group.inputs(q)
            tower, heads = net(*args)
            y = group.labels[ix]
            ok = args[-1]
            new = ok & (args[0][:, :, net.unseen] > 0)
            w = group.weights[q]
            loss = neural.loss(heads[:, :, 0], y, ok, w) + neural.loss(tower, y, new, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()


def _message_weights(net):
    weights = net.state_dict()
    for key in ("head.2.weight", "head.2.bias"):
        weights[key] = weights[key][:1].clone()
    return weights


def train(days, directory):
    """Для финальной модели days = [1, 2, 3, 4], для проверки сдвигаем окно назад."""
    torch.set_num_threads(3)
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    days = list(days)
    if not days or len(set(days)) != len(days) or min(days) < 1:
        raise ValueError("Нужны разные дни с известными целями")
    stats = neural.scale(days)
    rng = np.random.default_rng(SAMPLE_SEED)
    batches = []
    for day in days:
        data = neural.BatchData(day, stats, rng)
        batches.extend(data.batches(96))
    names = list(map(str, data.names))
    if any(group.names != names for group, _ in batches):
        raise ValueError("Разные признаки по дням")
    _network(names, SAMPLE_SEED)
    dropout_state = torch.get_rng_state()
    for seed in SEEDS:
        print(f"GRU {seed}, дни {days}", flush=True)
        net = _network(names, seed)
        # Для каждого запуска повторяем порядок примеров и маски dropout.
        torch.set_rng_state(dropout_state)
        _fit(net, batches, rng)
        state = {
            "days": days,
            "weights": _message_weights(net),
            "names": names,
            "mean": torch.tensor(stats[0]),
            "std": torch.tensor(stats[1]),
            "seed": seed,
        }
        path = directory / f"gru{seed}.pt"
        torch.save(state, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)


def load(directory, names, day=0):
    """Все пять сетей работают с одними признаками и общей нормировкой."""
    nets = []
    for seed in SEEDS:
        path = Path(directory) / f"gru{seed}.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["seed"] != seed or state["names"] != names:
            raise ValueError(f"{path}: не совпали начальные веса или признаки")
        if not nets:
            days = state["days"]
            if not days or min(days) <= day:
                raise ValueError("Все дни обучения должны предшествовать прогнозу")
            mean, std = state["mean"], state["std"]
        elif (
            state["days"] != days
            or not torch.equal(mean, state["mean"])
            or not torch.equal(std, state["std"])
        ):
            raise ValueError(f"{path}: другая выборка или нормировка")
        net = neural.Choice(names, True)
        net.load_state_dict(state["weights"])
        nets.append(net.eval())
    return nets, mean, std


@torch.inference_mode()
def predict(day, directory):
    """Средний балл пяти сетей в порядке пар проверочного дня."""
    torch.set_num_threads(3)
    with np.load(rank.ROOT / f"day{day}" / "data.npz") as f:
        names = list(f["names"]) + list(f["latent_names"])
    nets, mean, std = load(directory, names, day)
    data = neural.BatchData(day, (mean.numpy(), std.numpy()))
    scores = np.full(len(data.data.y), np.nan)
    for group, q in data.batches(48):
        args, ix = group.inputs(q)
        ok = args[-1].numpy()
        logits = [net(*args)[1].numpy() for net in nets]
        scores[ix[ok]] = np.mean(logits, axis=0, dtype=np.float64)[ok]
    if not np.isfinite(scores).all():
        raise ValueError("Не для всех кандидатов удалось получить оценку")
    return scores
