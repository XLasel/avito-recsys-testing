"""Сравнение на совпадающих запросах, с учётом пропусков кандидатов."""

import argparse
import json

import numpy as np

from recsys.metrics import evaluate
from recsys.ranking.blend import blend
from recsys.ranking.trees import Data, folder
from recsys.research.paired import compare, key_digest, per_query


def top1(meta, y, scores):
    first = np.zeros(len(meta), bool)
    ends = meta[:, 2].cumsum()
    for q in np.flatnonzero(meta[:, 2]):
        start = ends[q] - meta[q, 2]
        first[q] = bool(y[start + np.argmax(scores[start : ends[q]])])
    return first


def paired(old, y_old, s_old, new, y_new, s_new):
    if key_digest(old) != key_digest(new):
        raise ValueError("Разные запросы или цели")
    before = per_query(*old[:, 2:].T, y_old, s_old)
    after = per_query(*new[:, 2:].T, y_new, s_new)
    result = compare(new[:, 0], before, after)
    a = top1(old, y_old, s_old)
    b = top1(new, y_new, s_new)
    result.update(top1_gained=int((~a & b).sum()), top1_lost=int((a & ~b).sum()))
    return result


def unseen(data, score):
    new = np.isnan(data.get("touches"))
    sizes = np.bincount(data.q[new], minlength=len(data.meta))
    known = np.bincount(data.q[(~new) & (data.y > 0)], minlength=len(data.meta))
    return evaluate(sizes, data.targets - known, data.y[new], score[new])


def summarize(days, test, weight=0.6, gru=False):
    out = folder(days, test)
    data = Data(test)
    with np.load(f"work/day{test}.npz") as base:
        old, y_old, old_ids = base["meta"], base["y"], base["ids"]
    scores = np.load(f"work/baseline_{test + 1}_{test}.npy")
    mix = np.load(out / "mix.npy")
    choice = np.load(out / "choice42.npy")
    tower = np.load(out / "tower42.npy")
    if gru:
        recurrent = np.load(out / "choicegru42.npy")
        combined = 0.5 * (choice + recurrent)
    else:
        combined = choice
    linear = (1 - weight) * mix + weight * combined
    final = linear
    if gru and weight == 0.6:
        final = blend(
            np.load(out / "clf.npy"),
            np.load(out / "soft.npy"),
            choice,
            recurrent,
            data.sizes,
        )
    np.save(out / "final.npy", final)
    report = {
        "train": days,
        "test": test,
        "choice_weight": weight,
        "queries": len(old),
        "targets": int(data.targets.sum()),
        "pairs": len(data.y),
        "found": int(data.y.sum()),
        "old_found": int(y_old.sum()),
    }
    rows = np.flatnonzero(data.y)
    before = set(
        zip(np.repeat(np.arange(len(old)), old[:, 2])[y_old > 0], old_ids[y_old > 0])
    )
    after = set(zip(data.q[rows], data.ids[rows]))
    report.update(gained=len(after - before), lost=len(before - after))
    report["metrics"] = {"base": evaluate(*old[:, 2:].T, y_old, scores)}
    for name in ["clf", "soft", "mix", "choice42", "mix_no_vectors", "final"]:
        if (out / f"{name}.npy").exists():
            report["metrics"][name] = data.metrics(np.load(out / f"{name}.npy"))
    als = (
        data.get("buyer_cos")
        + 0.4 * data.get("anchor_cos")
        + 0.7 * data.get("context_cos")
    )
    report["unseen"] = {
        name: unseen(data, s)
        for name, s in [
            ("als", als),
            ("tower", tower),
            ("mix", mix),
            ("choice", choice),
            ("final", final),
        ]
    }
    if gru:
        report["metrics"]["gru"] = data.metrics(recurrent)
        report["metrics"]["both_networks"] = data.metrics(combined)
        report["unseen"]["gru_tower"] = unseen(data, np.load(out / "towergru42.npy"))
        without = (1 - weight) * mix + weight * choice
        report["metrics"]["without_gru"] = data.metrics(without)
        report["vs_without_gru"] = paired(
            data.meta, data.y, without, data.meta, data.y, linear
        )
        report["metrics"]["linear"] = data.metrics(linear)
        if weight == 0.6:
            report["vs_linear"] = paired(
                data.meta, data.y, linear, data.meta, data.y, final
            )
    report["vs_base"] = paired(old, y_old, scores, data.meta, data.y, final)
    report["vs_mix"] = paired(data.meta, data.y, mix, data.meta, data.y, final)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, nargs="+", required=True)
    parser.add_argument("--test", type=int, required=True)
    parser.add_argument("--weight", type=float, default=0.6)
    parser.add_argument("--gru", action="store_true")
    args = parser.parse_args()
    summarize(args.train, args.test, args.weight, args.gru)
