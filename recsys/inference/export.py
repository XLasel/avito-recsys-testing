"""Сборка ответов в исходном порядке запросов и проверка воспроизводимости."""

import filecmp
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from recsys.inference.checks import check_answers


def collect(scratch, small):
    from recsys.inference.index import spans

    predictions = {}
    for lo, hi in spans(small):
        path = scratch / "work/export/predictions" / f"{lo}.csv"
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


def calculate(scratch: Path, small: bool) -> None:
    """Изолируем индексы запуска и освобождаем память между стадиями."""
    for name in ("data", "models"):
        (scratch / name).symlink_to(Path(name).resolve(), target_is_directory=True)
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
    )
    flags = ["--small-only"] if small else []
    stages = [
        ("recsys.retrieval.factors", ["0"]),
        ("recsys.inference.index", flags),
        ("recsys.inference.graph", flags),
        ("recsys.inference.als", flags),
        ("recsys.inference.predict", flags),
    ]
    for module, args in stages:
        subprocess.run(
            [sys.executable, "-m", module, *args], cwd=scratch, env=env, check=True
        )


def assemble(scratch: Path, *, small: bool, output_dir: Path | None = None) -> None:
    """Без выходного каталога проверяем эталонные файлы и ничего не заменяем."""
    predictions = collect(scratch, small)
    suffixes = ("",) if small else ("", "_extra")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir or scratch) as tmp:
        files = [write_file(predictions, suffix, Path(tmp)) for suffix in suffixes]
        if not small:
            check_answers(output_dir=Path(tmp))
        for path in files:
            if output_dir is None:
                if not filecmp.cmp(path, Path(path.name), shallow=False):
                    raise ValueError(f"{path.name} отличается от эталона")
                print(f"{path.name} совпадает побайтно")
            else:
                target = output_dir / path.name
                path.replace(target)
                print(f"Сохранён {target}")


def run(*, small: bool, output_dir: Path | None = None) -> None:
    start = time.monotonic()
    Path("work").mkdir(exist_ok=True)
    with TemporaryDirectory(dir="work") as tmp:
        scratch = Path(tmp)
        calculate(scratch, small)
        assemble(scratch, small=small, output_dir=output_dir)
    print(f"Готово за {time.monotonic() - start:.1f} с")
