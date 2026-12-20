"""Два способа ранжирования одних и тех же альтернатив и их смесь."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from recsys.metrics import _IDEAL, evaluate
from recsys.retrieval.factors import ROOT


class Data:
    def __init__(self, day):
        self.path = ROOT / f"day{day}"
        with np.load(self.path / "data.npz") as f:
            self.meta, self.ids, self.y = f["meta"], f["ids"], f["y"]
            self.names = list(f["names"])
            self.als_names = list(f["latent_names"])
            self.als = f["latent"]
        self.x = np.load(self.path / "features.npy", mmap_mode="r")
        self.sizes, self.targets = self.meta[:, 2:].T
        self.q = np.repeat(np.arange(len(self.sizes), dtype="i4"), self.sizes)
        if (
            self.x.shape != (len(self.y), len(self.names))
            or self.als.shape != (len(self.y), len(self.als_names))
            or len(self.q) != len(self.y)
            or len(self.ids) != len(self.y)
        ):
            raise ValueError("Разные версии признаков и разметки")

    def get(self, name):
        if name in self.names:
            return self.x[:, self.names.index(name)]
        return self.als[:, self.als_names.index(name)]

    def features(self, rows, with_als):
        if with_als:
            return np.column_stack([self.x[rows], self.als[rows]])
        return self.x[rows]

    def metrics(self, score):
        return evaluate(self.sizes, self.targets, self.y, score)


def sample(data, method, seed):
    rng = np.random.default_rng(seed)
    q, y = data.q, data.y
    valid = np.bincount(q, weights=y, minlength=len(data.meta)) > 0
    if method == "clf":
        hard = (
            np.isfinite(data.get("touches"))
            | (data.get("pos") <= 15)
            | (data.get("ext_pos") <= 12)
        )
        prob = np.where(y > 0, 1.0, np.where(hard, 0.42, 0.055))
        rows = np.flatnonzero(rng.random(len(q)) < prob)
        w = 1 / (_IDEAL[np.minimum(data.targets[q[rows]], 10)] * prob[rows])
    elif method == "soft":
        rows = np.flatnonzero(valid[q] & ((y > 0) | (rng.random(len(q)) < 0.065)))
        w = np.ones(len(rows))
    else:
        raise ValueError(method)
    return rows, w


def learn(days, method, with_als=True, seed=42):
    blocks, labels, groups, weights = [], [], [], []
    offset = 0
    schema = None
    for d in days:
        data = Data(d)
        names = data.names + (data.als_names if with_als else [])
        if schema is not None and schema != names:
            raise ValueError("Разные признаки по дням")
        schema = names
        rows, w = sample(data, method, seed + d)
        blocks.append(data.features(rows, with_als))
        labels.append(data.y[rows])
        groups.append(offset + data.q[rows])
        weights.append(w)
        offset += len(data.meta)
        del data
    x = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
    del blocks
    pool = Pool(
        x,
        label=np.concatenate(labels),
        group_id=np.concatenate(groups),
        feature_names=schema,
        weight=np.concatenate(weights),
        thread_count=4,
    )
    del x
    params = {
        "iterations": 210,
        "depth": 6,
        "learning_rate": 0.105,
        "thread_count": 4,
        "allow_writing_files": False,
        "verbose": False,
        "random_seed": seed,
        "border_count": 64,
        "l2_leaf_reg": 2,
        "rsm": 0.7,
    }
    if method == "soft":
        model = CatBoostRanker(loss_function="QuerySoftMax", **params)
    else:
        model = CatBoostClassifier(**params)
    model.fit(pool)
    return model


def predict(data, model, method, with_als=True):
    names = data.names + (data.als_names if with_als else [])
    if names != model.feature_names_:
        raise ValueError("Порядок признаков обучения и проверки различается")
    scores = np.empty(len(data.y), "f4")
    kwargs = {"prediction_type": "RawFormulaVal"} if method == "clf" else {}
    for start in range(0, len(scores), 100000):
        rows = slice(start, start + 100000)
        scores[rows] = model.predict(
            data.features(rows, with_als), thread_count=4, **kwargs
        )
    return scores


def folder(days, test):
    if not days or min(days) <= test or len(set(days)) != len(days):
        raise ValueError("Проверьте даты обучения и оценки")
    out = ROOT / ("train_" + "_".join(map(str, days)) + f"_eval_{test}")
    out.mkdir(exist_ok=True, parents=True)
    return out


def run(days, test, with_als=True, reuse_model=False):
    out = folder(days, test)
    tag = "" if with_als else "_no_vectors"
    start = time.monotonic()
    scores = {}
    for method in ["clf", "soft"]:
        file = str(out / f"{method}{tag}.cbm")
        if reuse_model:
            model = CatBoostClassifier() if method == "clf" else CatBoostRanker()
            model.load_model(file)
        else:
            model = learn(days, method, with_als)
            model.save_model(file)
        data = Data(test)
        score = predict(data, model, method, with_als)
        scores[method] = score
        print(
            days,
            test,
            method,
            tag,
            data.metrics(score),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        np.save(out / f"{method}{tag}.npy", score)
        del data
    score = 0.4 * scores["clf"] + 0.6 * scores["soft"]
    np.save(out / f"mix{tag}.npy", score)
    print(
        days,
        test,
        "mix",
        tag,
        Data(test).metrics(score),
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, nargs="+", required=True)
    parser.add_argument("--test", type=int, required=True)
    parser.add_argument("--no-vectors", action="store_true")
    parser.add_argument("--reuse-model", action="store_true")
    args = parser.parse_args()
    run(args.train, args.test, not args.no_vectors, args.reuse_model)
