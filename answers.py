"""Сборка ответов в исходном порядке запросов и проверка воспроизводимости."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from check_answers import check_answers

BASE = Path(__file__).resolve().parent


def collect(scratch, small):
    from export_index import prediction_folder, spans

    predictions = {}
    folder = prediction_folder(scratch)
    for lo, hi in spans(small):
        path = folder / f"{lo}.csv"
        with path.open(encoding="utf-8") as f:
            for row in f:
                req, ids = row.rstrip("\n").split(",")
                if req in predictions:
                    raise ValueError(f"Дубль {req}")
                predictions[req] = ids
        if len(predictions) != hi:
            raise ValueError(f"Неполный блок {lo}")
    return predictions


def write_file(predictions, suffix, directory):
    with duckdb.connect(config={"threads": 2}) as db:
        rows = db.execute(f"""select request_id from read_parquet('data/requests{suffix}.parquet',
            file_row_number=true) order by file_row_number""")
        target = directory / f"answer{suffix}.csv"
        with target.open("w", encoding="utf-8", newline="") as out:
            out.write("request_id,item_ids\n")
            while batch := rows.fetchmany(8192):
                for (req,) in batch:
                    out.write(f"{req},{predictions[req]}\n")
        if suffix == "" and target.stat().st_size > 5_000_000:
            raise ValueError("answer.csv больше 5 МБ")
    return target


def assemble(scratch, verify=False):
    predictions = collect(scratch, verify)
    with TemporaryDirectory(dir=".") as name:
        tmp = Path(name)
        small = write_file(predictions, "", tmp)
        if verify:
            if small.read_bytes() != Path("answer.csv").read_bytes():
                raise ValueError("Прогнозы не совпали с answer.csv")
            print(f"Все {len(predictions)} строк answer.csv воспроизведены")
            return
        full = write_file(predictions, "_extra", tmp)
        stats = check_answers(output_dir=tmp)
        for path in (small, full):
            print(path.name, path.stat().st_size, stats[path.name])
            path.replace(path.name)


def calculate(scratch, verify):
    for folder in ["data", "models"]:
        (scratch / folder).symlink_to(Path(folder).resolve(), target_is_directory=True)
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
    )
    flags = ["--small-only"] if verify else []
    # Отдельные процессы освобождают память между большими индексами и ранжированием.
    for script, args in [
        ("factors.py", ["0"]),
        ("export_index.py", flags),
        ("export_graph.py", flags),
        ("export_als.py", flags),
        ("predict.py", flags),
    ]:
        subprocess.run(
            [sys.executable, str(BASE / script), *args],
            check=True,
            cwd=scratch,
            env=env,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Пересобрать только малую выборку и сравнить побайтно",
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="Взять рассчитанные блоки из work/export/predictions",
    )
    args = parser.parse_args()
    start = time.monotonic()
    if args.assemble:
        assemble(Path("."), args.verify)
    else:
        Path("work").mkdir(exist_ok=True)
        with TemporaryDirectory(dir="work") as tmp:
            calculate(Path(tmp), args.verify)
            assemble(Path(tmp), args.verify)
    print(f"Готово за {time.monotonic() - start:.1f} с")


if __name__ == "__main__":
    main()
