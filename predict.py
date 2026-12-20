"""Итоговая сортировка кандидатов и формирование пар ответов."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRanker
from numba import set_num_threads

import blend
import gru
from export_features import block, catalog, matrix
from export_index import ROOT, connect, prediction_folder, spans
from intent import Intent
from latent import norm
from neural import Choice

MODELS = Path("models")


class Ensemble:
    def __init__(self):
        self.clf = CatBoostClassifier()
        self.clf.load_model(str(MODELS / "clf.cbm"))
        self.soft = CatBoostRanker()
        self.soft.load_model(str(MODELS / "soft.cbm"))
        self.names = self.clf.feature_names_
        if self.names != self.soft.feature_names_:
            raise ValueError("Разные признаки двух CatBoost")
        self.nets = []
        for name, recurrent in [("net42", False), ("netgru42", True)]:
            weights = torch.load(
                MODELS / f"{name}.pt", weights_only=True, map_location="cpu"
            )
            if weights["names"] != self.names:
                raise ValueError("Разные признаки CatBoost и нейросети")
            net = Choice(self.names, recurrent)
            net.load_state_dict(weights["weights"])
            self.nets.append(net.eval())
            if recurrent and (
                not torch.equal(self.mean, weights["mean"])
                or not torch.equal(self.std, weights["std"])
            ):
                raise ValueError("Разная нормировка обучающих данных")
            self.mean, self.std = weights["mean"], weights["std"]
        self.extra, self.extra_mean, self.extra_std = gru.load(MODELS, self.names)
        self.intent = Intent(MODELS)
        self.coef = blend.load(MODELS)

    @torch.inference_mode()
    def score(self, data, start, sizes, x, vectors):
        if not len(x):
            return np.empty(0, dtype="f4")
        a = self.clf.predict(x, prediction_type="RawFormulaVal", thread_count=4).astype(
            "f4"
        )
        b = self.soft.predict(x, thread_count=4).astype("f4")
        choice = np.empty_like(a)
        recurrent = np.empty_like(a)
        five = np.empty_like(a)
        offsets = sizes.cumsum() - sizes
        order = np.argsort(sizes, kind="stable")
        order = order[sizes[order] > 0]
        for lo in range(0, len(order), 48):
            take = order[lo : lo + 48]
            q = start + take
            k = np.arange(sizes[take].max())
            ok = k < sizes[take, None]
            ix = offsets[take, None] + np.where(ok, k, 0)
            raw = torch.from_numpy(x[ix])
            z = raw.sign() * torch.log1p(100 * raw.abs())
            missing = raw.isnan()
            args = (
                torch.from_numpy(vectors[ix]).float(),
                torch.from_numpy(data["seq"][q]),
                torch.from_numpy(data["seq_vec"][q]),
                torch.from_numpy(data["mask"][q]),
                torch.from_numpy(norm(data["buyer"][q])),
                torch.from_numpy(norm(data["anchor"][q])),
                torch.from_numpy(ok),
            )
            # У первых сетей три дня обучения, у остальных четыре.
            # Поэтому одну и ту же матрицу нормируем двумя способами.
            original = ((z - self.mean) / self.std).clamp_(-5, 5)
            features = torch.cat([torch.nan_to_num(original), missing], dim=2)
            rows = ix[ok]
            choice[rows] = self.nets[0](features, *args)[1].numpy()[ok]
            recurrent[rows] = self.nets[1](features, *args)[1].numpy()[ok]
            extra = ((z - self.extra_mean) / self.extra_std).clamp_(-5, 5)
            features = torch.cat([torch.nan_to_num(extra), missing], dim=2)
            logits = [net(features, *args)[1].numpy() for net in self.extra]
            five[rows] = np.mean(logits, axis=0, dtype=np.float64)[ok]
        base = blend.base_score(a, b, choice, recurrent)
        history = data["history"].iloc[start : start + len(sizes)]
        change = self.intent.offset(history, sizes, x, self.names, base)
        score = blend.features(a, b, choice, recurrent, five, change) @ self.coef
        if not np.all(np.isfinite(score)):
            raise ValueError("Некорректная оценка модели")
        return score


def select(sizes, ids, score):
    result = []
    cursor = 0
    for size in sizes:
        take = slice(cursor, cursor + size)
        order = np.argsort(-score[take], kind="stable")[:10]
        result.append(ids[take][order].tolist())
        cursor += size
    if cursor != len(ids) or cursor != len(score):
        raise ValueError("Число кандидатов не совпало с числом оценок")
    return result


def complete(db, rows):
    short = [q for q, r in enumerate(rows) if len(r) < 10]
    if not short:
        return
    # Для коротких списков выбираем недостающие варианты из того же сегмента.
    df = pd.DataFrame({"qid": short})
    db.register("shortlist", df)
    more = db.execute(f"""
        select q.qid,d.i from focus q join shortlist using(qid)
        join summary s using(qid) join '{ROOT}/items.parquet' d using(market)
        anti join (select qid,i from personal where contacted>0) p on q.qid=p.qid and d.i=p.i
        where d.i<>q.anchor
        qualify row_number() over(partition by q.qid order by (d.loc=s.home) desc,
             d.recent desc nulls last,d.messages desc nulls last,d.i)<=10
        order by q.qid,(d.loc=s.home) desc,d.recent desc nulls last,d.messages desc nulls last,d.i
    """).fetchall()
    db.unregister("shortlist")
    for q, i in more:
        if len(rows[q]) < 10 and i not in rows[q]:
            rows[q].append(i)


def rank_block(db, cat, model, lo, hi, out):
    data = block(db, lo, hi)
    rows = []
    pairs = 0
    ft = rt = 0.0
    for j in range(0, hi - lo, 1000):
        before = time.monotonic()
        sizes, ids, x, vec = matrix(
            db, data, cat, j, min(j + 1000, hi - lo), model.names
        )
        t = time.monotonic()
        ft += t - before
        score = model.score(data, j, sizes, x, vec)
        rows.extend(select(sizes, ids, score))
        rt += time.monotonic() - t
        pairs += len(ids)
        del x, vec
    complete(db, rows)
    if len(rows) != hi - lo:
        raise ValueError("Пропущенные запросы")
    tmp = out / f"{lo}.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        for req, items in zip(data["request_id"], rows, strict=True):
            f.write(f"{req}," + " ".join(map(str, items)) + "\n")
    tmp.replace(out / f"{lo}.csv")
    print(lo, hi, pairs, round(ft, 2), round(rt, 2), time.strftime("%T"), flush=True)


def predict(small_only=False, resume=False, out=None):
    if out is None:
        out = prediction_folder()
    torch.set_num_threads(4)
    set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    model = Ensemble()
    with connect() as db:
        cat = catalog(db)
        print("start end pairs features_s ranking_s clock", flush=True)
        for lo, hi in spans(small_only):
            if resume and (out / f"{lo}.csv").exists():
                continue
            rank_block(db, cat, model, lo, hi, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    predict(args.small_only, args.resume, args.out)
