"""Поправка для новых, просмотренных и сохранённых объявлений."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from factors import ROOT
from metrics import _IDEAL

QUESTIONS = ("known", "favorite")
FIELDS = (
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
)


def profile(db):
    """Одна строка на запрос. В mine только события до момента прогноза."""
    events = db.execute("""select qid,
                min(age) last_any, min(age) filter(same_cat) last_cat,
                min(age) filter(not same_cat) last_other, min(age) filter(kind=3) last_contact,
                min(age) filter(same_cat and kind=3) last_cat_contact,
                min(age) filter(same_cat and kind=2) last_save,
                min(age) filter(is_anchor and kind=1) last_view_anchor,
                first(kind order by age,kind desc,i) last_kind,
                first(same_cat::int order by age,kind desc,i) last_same,
                count(*) n_active,
                countif(age<=3600) n_last_hour, countif(age<=3600 and same_cat) n_cat_hour,
                countif(age<=3600 and kind=2) saved_hour,countif(age<=3600 and kind=3) contacts_hour,
                countif(age<=86400 and kind=3) contacts_day,countif(age<=86400 and kind=2) saves_day,
                countif(age<=86400) n_day, countif(age<=86400 and same_cat) n_cat_day,
                countif(kind=1) views,countif(kind=2) saves,countif(kind=3) contacts,
                countif(kind=1 and same_cat) views_cat, countif(kind=2 and same_cat) saves_cat,
                countif(kind=3 and same_cat) contacts_cat,
                countif(kind=1 and same_cat and before_gap>1800) sessions,
                countif(is_anchor and kind=3) contact_anchor,
                countif(is_anchor and kind=2) save_anchor,
                countif(age<=3600 and kind=1 and before_gap>1800) sessions_hour,
                views_cat/(views+1) category_share,
                contacts/(views+4) conversion,
                saves/(views+4) saving,
                contacts_cat/(views_cat+4) conversion_cat,
                saves_cat/(views_cat+4) saving_cat,
                contacts_day/(n_day+4) conversion_day,
                saves_day/(n_day+4) saving_day,
                contacts_hour/(n_last_hour+4) conversion_hour,
                saves_day/(saves+2) recent_saves,
                n_cat_hour/(n_last_hour+2) recent_focus,
                last_view_anchor-last_any time_after_anchor,
                last_view_anchor-last_cat_contact time_until_contact
            from mine group by qid order by qid""").fetchdf()
    # Для каждого старого контакта учитываем только действия раньше его времени.
    visits = """with contacts as (
                select qid,i,max(age) msg_age,bool_or(same_cat) cat
                from mine where kind=3 group by qid,i),
    path as (
           select c.qid,c.i,c.msg_age,c.cat,
             countif(m.kind=1) as seen,
             countif(m.kind=2) as saved,
             max(m.age-c.msg_age) filter(m.kind=1) as lag,
             min(m.age-c.msg_age) filter(m.kind=1) as last_lag,
             max(m.age-c.msg_age) filter(m.kind=2) as saved_lag
           from contacts c left join mine m on c.qid=m.qid and c.i=m.i and m.age>c.msg_age
           group by c.qid,c.i,c.msg_age,c.cat) """
    columns = []
    for name, cond in [
        ("all", "true"),
        ("cat", "cat"),
        ("week", "msg_age<=604800"),
    ]:
        columns.append(f"countif({cond}) as n_{name}")
        for field, case in [
            ("now", "lag<90"),
            ("return", "lag>=1800"),
            ("overnight", "lag>=21600"),
            ("delay", "lag>=86400"),
            ("any_save", "saved>0"),
            ("late_save", "saved_lag>=1800"),
            ("multi", "seen>1"),
            ("by_return", "last_lag>=1800"),
        ]:
            columns.append(
                f"countif({cond} and {case})/(countif({cond})+2) as {field}_{name}"
            )
        for field in ("lag", "last_lag", "saved_lag"):
            columns.append(f"median({field}) filter({cond}) as med_{field}_{name}")
    paths = db.execute(
        visits
        + "select qid,"
        + ",".join(columns)
        + " from path group by qid order by qid"
    ).fetchdf()
    cats = db.execute("select qid,cat from focus order by qid").fetchdf()
    result = cats.merge(events, how="left", on="qid", validate="one_to_one").merge(
        paths, how="left", on="qid", validate="one_to_one"
    )
    np.testing.assert_array_equal(result.pop("qid"), np.arange(len(result)))
    return result


def _context(history, sizes, x, names):
    # Строки запроса имеют одни и те же признаки опоры и покупателя.
    names = list(names)
    starts = sizes.cumsum() - sizes
    history = history.reset_index(drop=True)
    for name in FIELDS:
        values = np.full(len(sizes), np.nan, "f4")
        values[sizes > 0] = x[starts[sizes > 0], names.index(name)]
        history[name] = values
    known = np.isfinite(x[:, names.index("touches")])
    saved = x[:, names.index("saves")] > 0
    if np.any(saved & ~known):
        raise ValueError("В избранном есть объявление без действий")
    group = known.astype("i1") + saved
    q = np.repeat(np.arange(len(sizes), dtype="i4"), sizes)
    return history, q, group


def _summarize(score, q, n, mask):
    rows = q[mask]
    s = score[mask]
    count = np.bincount(rows, minlength=n)
    peak = np.full(n, -np.inf)
    np.maximum.at(peak, rows, s)
    # Вычитаем максимум, чтобы безопасно вычислить логарифм суммы экспонент.
    part = np.bincount(rows, weights=np.exp(s - peak[rows]), minlength=n)
    part = np.maximum(part, 1)
    return {
        "count": count,
        "peak": peak,
        "total": peak + np.log(part),
        "concentration": 1 / part,
    }


def _groups(which, group):
    if which == "known":
        return group > 0, group == 0
    return group == 2, group == 1


def _compare(score, q, n, masks):
    a, b = [_summarize(score, q, n, mask) for mask in masks]
    valid = (a["count"] > 0) & (b["count"] > 0)
    logit = np.zeros(n)
    logit[valid] = a["total"][valid] - b["total"][valid]
    features = {"logit": logit}
    for key in a:
        pos = np.where(valid, a[key], 0)
        neg = np.where(valid, b[key], 0)
        features["pos_" + key] = pos
        features["neg_" + key] = neg
        features["diff_" + key] = pos - neg
    return pd.DataFrame(features), valid


def _frame(stats, history, categories):
    cats = pd.DataFrame(
        {
            f"cat_{j}": (history["cat"] == key).astype("i1")
            for j, key in enumerate(categories)
        }
    )
    return pd.concat([stats, history.drop(columns="cat"), cats], axis=1)


def day_profile(day):
    path = ROOT / f"day{day}"
    with duckdb.connect(config={"threads": 2, "memory_limit": "620MB"}) as db:
        for name in ("mine", "focus"):
            db.execute(f"create view {name} as select * from '{path}/{name}.parquet'")
        return profile(db)


def _training_data(day, base):
    path = ROOT / f"day{day}"
    history = day_profile(day)
    with np.load(path / "data.npz") as data:
        sizes, targets = data["meta"][:, 2:].T
        labels = data["y"]
        names = data["names"]
    if (
        len(history) != len(sizes)
        or base.shape != labels.shape
        or not np.isfinite(base).all()
    ):
        raise ValueError("Проверьте соответствие прогнозов и запросов")
    x = np.load(path / "features.npy", mmap_mode="r")
    history, q, group = _context(history, sizes, x, names)
    weight = 1 / _IDEAL[np.minimum(targets, 10)]
    samples = {}
    for which in QUESTIONS:
        masks = _groups(which, group)
        stats, valid = _compare(base, q, len(sizes), masks)
        # За каждый контакт даём вес, обратно пропорциональный идеальному DCG.
        hits = [
            np.bincount(q[m], weights=labels[m], minlength=len(sizes)) * weight
            for m in masks
        ]
        samples[which] = stats, valid, hits
    return history, samples


def _learn(examples, which, categories):
    frames, labels, weights = [], [], []
    for history, samples in examples:
        stats, valid, hits = samples[which]
        x = _frame(stats, history, categories)
        for label, count in zip((1, 0), hits):
            take = valid & (count > 0)
            frames.append(x[take])
            labels.append(np.full(take.sum(), label, dtype="i1"))
            weights.append(count[take])
    features = pd.concat(frames, ignore_index=True)
    pool = Pool(
        features,
        label=np.concatenate(labels),
        baseline=features["logit"].to_numpy(),
        weight=np.concatenate(weights),
        thread_count=2,
    )
    model = CatBoostClassifier(
        iterations=85,
        depth=4,
        learning_rate=0.055,
        l2_leaf_reg=12,
        border_count=32,
        loss_function="Logloss",
        allow_writing_files=False,
        random_seed=42,
        thread_count=2,
        verbose=False,
    )
    model.fit(pool)
    return model


def _save(examples, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    categories = sorted({int(cat) for history, _ in examples for cat in history.cat})
    for which in QUESTIONS:
        model = _learn(examples, which, categories)
        model.save_model(str(directory / f"intent_{which}.cbm"))
    (directory / "intent.json").write_text(
        json.dumps({"categories": categories}) + "\n"
    )


def train(days, directory):
    """Для каждого дня берём прогнозы, полученные только по более ранней истории."""
    examples = []
    for d in days:
        path = ROOT / f"train_{d + 1}_{d + 2}_{d + 3}_eval_{d}"
        examples.append(_training_data(d, np.load(path / "final.npy")))
    _save(examples, directory)


def _split(logit, delta):
    # Меняем отношение долей внутри пары, сохраняя их суммарный вес.
    shift = np.logaddexp(0.0, logit) - np.logaddexp(0.0, logit + delta)
    return shift, shift + delta


class Intent:
    def __init__(self, directory):
        directory = Path(directory)
        self.categories = json.loads((directory / "intent.json").read_text())[
            "categories"
        ]
        self.models = {}
        for which in QUESTIONS:
            model = CatBoostClassifier()
            model.load_model(str(directory / f"intent_{which}.cbm"))
            self.models[which] = model

    def offset(self, history, sizes, x, names, base):
        """Сначала сравниваем знакомые карточки с новыми, затем выделяем избранное."""
        sizes = np.asarray(sizes)
        if (
            len(history) != len(sizes)
            or sizes.sum() != len(base)
            or len(x) != len(base)
        ):
            raise ValueError("Несовпадение числа запросов или кандидатов")
        if not len(base):
            return np.empty(0)
        history, q, group = _context(history, sizes, x, names)
        changes = {}
        for which in QUESTIONS:
            stats, valid = _compare(base, q, len(sizes), _groups(which, group))
            features = _frame(stats, history, self.categories)
            delta = self.models[which].predict(
                features, prediction_type="RawFormulaVal", thread_count=2
            )
            changes[which] = _split(
                stats["logit"].to_numpy(), np.where(valid, 0.5 * delta, 0.0)
            )
        new, known = changes["known"]
        viewed, saved = changes["favorite"]
        return np.column_stack([new, known + viewed, known + saved])[q, group]
