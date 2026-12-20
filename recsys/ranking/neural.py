"""Две башни и нейронное сравнение кандидатов внутри запроса."""

import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from recsys.metrics import _IDEAL
from recsys.ranking.trees import Data, folder
from recsys.retrieval.latent import norm

BUYER = [
    "anchor_age",
    "anchor_views",
    "anchor_saves",
    "history_length",
    "n_saved",
    "n_contacts",
    "since_contact",
    "total_dwell",
    "prev_age",
    "seen_1h",
    "seen_24h",
    "total_touches",
    "buyer_norm",
    "anchor_norm",
]
ITEM = [
    "actions",
    "oldest",
    "latest",
    "hour1",
    "hour6",
    "recent",
    "days3",
    "favorites",
    "messages",
    "messages_24h",
    "saves_24h",
    "last_msg",
    "last_save",
    "contact_rate",
    "favorite_rate",
    "conversion_24h",
    "fresh",
    "surge",
    "per_day",
    "item_norm",
]


def transform(x):
    # Возраст в секундах, малые веса графа и счётчики имеют разные масштабы.
    return np.sign(x) * np.log1p(100 * np.abs(x))


def scale(days):
    rng = np.random.default_rng(42)
    samples = []
    for day in days:
        data = Data(day)
        rows = np.sort(rng.choice(len(data.y), min(len(data.y), 50000), replace=False))
        samples.append(transform(data.features(rows, True)))
    values = np.concatenate(samples)
    return (
        np.nan_to_num(np.nanmean(values, axis=0)),
        np.maximum(0.1, np.nan_to_num(np.nanstd(values, axis=0))),
    )


def normalize(x, stats):
    mean, std = stats
    z = ((transform(x) - mean) / std).clip(-5, 5)
    return np.column_stack([np.nan_to_num(z), np.isnan(x)])


def training_rows(sizes, labels, rng, limit=64):
    # Все цели остаются положительными. Отрицательные только из того же запроса.
    rows = []
    start = 0
    for size in sizes:
        y = labels[start : start + size]
        pos = np.flatnonzero(y)
        if len(pos) and len(pos) < size:
            neg = np.flatnonzero(y == 0)
            if len(neg) > limit:
                neg = rng.choice(neg, limit, replace=False)
            rows.append(np.sort(np.r_[pos, neg]) + start)
        start += size
    return np.concatenate(rows)


class BatchData:
    def __init__(self, day, stats, rng=None):
        data = Data(day)
        self.names = data.names + data.als_names
        self.train = rng is not None
        self.stats = stats
        with np.load(data.path / "queries.npz") as f:
            self.seq = torch.from_numpy(f["seq"])
            self.events = torch.from_numpy(f["seq_vec"])
            self.mask = torch.from_numpy(f["mask"])
            self.buyer = torch.from_numpy(norm(f["buyer"]))
            self.anchor = torch.from_numpy(norm(f["anchor"]))
        vectors = np.load(data.path / "vectors.npy", mmap_mode="r")
        if self.train:
            rows = training_rows(data.sizes, data.y, rng)
            self.x = torch.from_numpy(normalize(data.features(rows, True), stats))
            self.vectors = torch.from_numpy(vectors[rows].astype("f4"))
            self.sizes = np.bincount(data.q[rows], minlength=len(data.meta))
            self.labels = torch.from_numpy(data.y[rows].astype("f4"))
            self.weights = torch.tensor(
                1 / _IDEAL[np.minimum(data.targets, 10)], dtype=torch.float32
            )
        else:
            self.data = data
            self.vectors = vectors
            self.sizes = data.sizes
        self.starts = self.sizes.cumsum() - self.sizes

    def batches(self, batch_size):
        # Близкие длины в одной порции сокращают число пустых позиций.
        order = np.argsort(self.sizes, kind="stable")
        order = order[self.sizes[order] > 0]
        return [
            (self, order[i : i + batch_size]) for i in range(0, len(order), batch_size)
        ]

    def inputs(self, query):
        width = int(self.sizes[query].max())
        k = np.arange(width)
        ok = k < self.sizes[query, None]
        ix = self.starts[query, None] + np.where(ok, k, 0)
        if self.train:
            x, v = self.x[ix], self.vectors[ix]
        else:
            x = normalize(self.data.features(ix.ravel(), True), self.stats)
            x = torch.from_numpy(x.reshape(len(query), width, -1))
            v = torch.from_numpy(self.vectors[ix].astype("f4"))
        return (
            x,
            v,
            self.seq[query],
            self.events[query],
            self.mask[query],
            self.buyer[query],
            self.anchor[query],
            torch.from_numpy(ok),
        ), ix


class Choice(nn.Module):
    def __init__(self, names, gru=False):
        super().__init__()
        self.b = [names.index(k) for k in BUYER]
        self.i = [names.index(k) for k in ITEM]
        self.unseen = names.index("touches") + len(names)
        self.n = len(names)
        self.recurrent = gru
        if gru:
            self.rnn = nn.GRU(6, 16, batch_first=True)
            self.gate = nn.Linear(16, 2)
        self.age = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        self.user = nn.Sequential(
            nn.Linear(len(self.b), 32), nn.SiLU(), nn.Linear(32, 19)
        )
        self.item = nn.Sequential(
            nn.Linear(len(self.i), 32), nn.SiLU(), nn.Linear(32, 17)
        )
        # Общий контекст нужен только второму этапу ранжирования.
        self.encoder = nn.Sequential(
            nn.Linear(2 * self.n + (6 if gru else 2), 64),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, v, seq, events, mask, buyer, anchor, ok):
        logits = self.age(seq).squeeze(-1) - 3 * seq[:, :, 0]
        if self.recurrent:
            # Признаки не зависят от ориентации пространства ALS.
            inputs = torch.cat(
                [
                    seq,
                    (events * anchor[:, None, :]).sum(2, keepdim=True),
                    (events * buyer[:, None, :]).sum(2, keepdim=True),
                ],
                2,
            )
            steps, _ = self.rnn(inputs.flip(1))
            hidden = self.gate(steps.flip(1))
            logits = logits + hidden[:, :, 0]
        w = logits.masked_fill(~mask, -1e5).softmax(-1) * mask
        context = F.normalize((events * w.unsqueeze(-1)).sum(1), dim=1)
        u = self.user(x[:, 0, self.b])
        # Базис ALS у каждой даты свой. Смешиваем целые векторы скалярами,
        # поэтому совместный поворот покупателя и объявлений не меняет ответ.
        mix = F.softplus(u[:, :3]) + 0.1
        query = mix[:, 0:1] * buyer + mix[:, 1:2] * anchor + mix[:, 2:3] * context
        item = self.item(x[:, :, self.i])
        tower = (
            3 * (v * query[:, None, :]).sum(-1)
            + (item[:, :, :16] * u[:, None, 3:]).sum(-1)
            + item[:, :, 16]
        )
        affinity = (v * context[:, None, :]).sum(-1)
        extra = [tower.detach(), affinity.detach()]
        if self.recurrent:
            similarity = torch.bmm(v, events.transpose(1, 2))
            other = similarity.masked_fill(
                (similarity > 0.9999) | ~mask[:, None, :], 0.0
            )
            preference = hidden[:, :, 1].masked_fill(~mask, -1e5).softmax(-1)
            extra += [
                other.amax(2),
                other[:, :, :5].amax(2),
                (other * preference[:, None, :]).sum(2),
                (other * w[:, None, :]).sum(2),
            ]
        h = self.encoder(torch.cat([x, torch.stack(extra, dim=2)], 2))
        mean = (h * ok.unsqueeze(-1)).sum(1, keepdim=True) / ok.sum(
            1, keepdim=True
        ).unsqueeze(-1)
        best = h.masked_fill(~ok.unsqueeze(-1), -1e5).amax(1, keepdim=True)
        score = self.head(torch.cat([h, h - mean, h - best], 2)).squeeze(-1)
        return tower, score


def loss(scores, y, ok, w):
    logp = F.log_softmax(scores.masked_fill(~ok, -1e5), dim=-1)
    return -((logp * y * ok).sum(1) * w).sum() / len(w)


@torch.no_grad()
def predict(model, data):
    model.eval()
    out = np.zeros((2, len(data.data.y)), dtype="f4")
    for group, query in data.batches(48):
        args, ix = group.inputs(query)
        ok = args[-1].numpy()
        scores = model(*args)
        for j, s in enumerate(scores):
            out[j, ix[ok]] = s.numpy()[ok]
    return out


def fit(days, test, epochs, seed, gru=False):
    tag = f"gru{seed}" if gru else str(seed)
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = folder(days, test)
    stats = scale(days)
    batches = []
    for day in days:
        tr = BatchData(day, stats, rng)
        batches.extend(tr.batches(96))
    if any(group.names != tr.names for group, _ in batches):
        raise ValueError("Разные признаки по дням")
    model = Choice(tr.names, gru)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    print("batches", len(batches), round(time.monotonic() - start, 1), flush=True)
    for epoch in range(epochs):
        model.train()
        rng.shuffle(batches)
        if epoch == epochs - 2:
            opt.param_groups[0]["lr"] = 0.001
        for group, q in batches:
            args, ix = group.inputs(q)
            tower, score = model(*args)
            y = group.labels[ix]
            ok = args[-1]
            new = ok & (args[0][:, :, model.unseen] > 0)
            w = group.weights[q]
            objective = loss(score, y, ok, w) + loss(tower, y, new, w)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
        print("epoch", epoch + 1, round(time.monotonic() - start, 1), flush=True)
    torch.save(
        {
            "weights": model.state_dict(),
            "names": list(map(str, tr.names)),
            "mean": torch.tensor(stats[0]),
            "std": torch.tensor(stats[1]),
        },
        out / f"net{tag}.pt",
    )


def check(days, test, seed, gru=False):
    tag = f"gru{seed}" if gru else str(seed)
    start = time.monotonic()
    torch.set_num_threads(3)
    out = folder(days, test)
    saved = torch.load(out / f"net{tag}.pt", weights_only=True, map_location="cpu")
    val = BatchData(test, (saved["mean"].numpy(), saved["std"].numpy()))
    if saved["names"] != val.names:
        raise ValueError("Схема проверки не совпадает с обучением")
    model = Choice(val.names, gru)
    model.load_state_dict(saved["weights"])
    tower, choice = predict(model, val)
    np.save(out / f"tower{tag}.npy", tower)
    np.save(out / f"choice{tag}.npy", choice)
    print(
        "choice",
        val.data.metrics(choice),
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, nargs="+", required=True)
    parser.add_argument("--test", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gru", action="store_true")
    parser.add_argument("--reuse-model", action="store_true")
    args = parser.parse_args()
    if not args.reuse_model:
        fit(args.train, args.test, args.epochs, args.seed, args.gru)
    check(args.train, args.test, args.seed, args.gru)
