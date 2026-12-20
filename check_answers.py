"""Проверка двух CSV на исходных данных, независимо от модели и её кеша."""

import argparse
from pathlib import Path

import duckdb


def _reject(db, query, message):
    example = db.execute(query + " LIMIT 1").fetchone()
    if example is not None:
        raise ValueError(f"{message}. Пример: {example}")


def _read_answer(db, output_dir, suffix):
    name = f"answer{suffix}"
    path = output_dir / f"{name}.csv"
    if not suffix and path.stat().st_size > 5_000_000:
        raise ValueError("answer.csv больше 5 МБ")
    with path.open("rb") as stream:
        if stream.readline(100).rstrip(b"\r\n") != b"request_id,item_ids":
            raise ValueError(f"{path}: нужен заголовок request_id,item_ids")
        # DuckDB допускает пустые строки и лишнюю запятую в конце записи.
        for line_num, row in enumerate(stream, 2):
            if row.count(b",") != 1:
                raise ValueError(f"{path}:{line_num}: ожидается два поля")

    # Пустое поле item_ids соответствует запросу без рекомендаций.
    db.execute(
        f"""
        CREATE TEMP TABLE {name} AS
        SELECT request_id, coalesce(item_ids, '') AS raw_ids,
               IF(item_ids IS NULL, []::INTEGER[],
                  try_cast(string_split(item_ids, ' ') AS INTEGER[])) AS ids
        FROM read_csv(?, header=true, auto_detect=false, strict_mode=true,
                      columns={{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}})
        """,
        [str(path)],
    )
    _reject(
        db,
        f"""SELECT request_id, raw_ids FROM {name}
            WHERE array_to_string(ids, ' ') IS DISTINCT FROM raw_ids
               OR len(ids) > 10 OR list_unique(ids) <> len(ids)""",
        f"{path}: нужно до 10 разных целых item_id через один пробел",
    )
    _reject(
        db,
        f"""SELECT request_id FROM {name} GROUP BY request_id HAVING count(*) > 1""",
        f"{path}: повторный request_id",
    )
    _reject(
        db,
        f"""SELECT coalesce(r.request_id, a.request_id)
            FROM requests{suffix} r FULL JOIN {name} a USING (request_id)
            WHERE r.request_id IS NULL OR a.request_id IS NULL""",
        f"{path}: лишний или пропущенный запрос",
    )
    counts = db.execute(f"SELECT len(ids), count(*) FROM {name} GROUP BY 1 ORDER BY 1")
    return dict(counts.fetchall())


def _check_items(db, allow_short):
    db.execute("""
        CREATE TEMP TABLE ranked AS
        SELECT r.request_id, r.user_id, r.anchor_item_id, c.microcat_id, c.region_id, a.ids
        FROM requests_extra r
        JOIN answer_extra a USING (request_id)
        LEFT JOIN catalog c ON c.item_id = r.anchor_item_id
    """)
    _reject(
        db,
        "SELECT request_id FROM ranked WHERE microcat_id IS NULL OR region_id IS NULL",
        "Для опорного объявления нет категории или региона в каталоге",
    )
    db.execute("""
        CREATE TEMP TABLE contacted AS
        SELECT DISTINCT user_id, item_id FROM history WHERE event_type = 'first_text_message'
    """)
    _reject(
        db,
        """
        WITH predictions AS (SELECT *, unnest(ids) AS item_id FROM ranked)
        SELECT p.request_id, p.item_id,
               CASE WHEN p.item_id = p.anchor_item_id THEN 'опорное объявление'
                    WHEN c.item_id IS NULL THEN 'нет в каталоге'
                    WHEN c.microcat_id IS DISTINCT FROM p.microcat_id THEN 'другая микрокатегория'
                    WHEN c.region_id IS DISTINCT FROM p.region_id THEN 'другой регион'
                    WHEN h.item_id IS NOT NULL THEN 'уже писал продавцу'
               END AS reason
        FROM predictions p
        LEFT JOIN catalog c ON c.item_id = p.item_id
        LEFT JOIN contacted h ON h.user_id = p.user_id AND h.item_id = p.item_id
        WHERE reason IS NOT NULL
        """,
        "Недопустимая рекомендация",
    )
    if allow_short:
        return
    # Проверяем полноту без перебора всех пар «запрос — объявление».
    _reject(
        db,
        """
        WITH sizes AS (
            SELECT microcat_id, region_id, count(*) AS n FROM catalog GROUP BY ALL
        ), excluded AS (
            SELECT r.request_id, count(*) AS n
            FROM ranked r
            JOIN contacted h ON h.user_id = r.user_id AND h.item_id <> r.anchor_item_id
            JOIN catalog c ON c.item_id = h.item_id AND c.region_id = r.region_id
                          AND c.microcat_id = r.microcat_id
            WHERE len(r.ids) < 10 GROUP BY r.request_id
        )
        SELECT request_id, len(r.ids), s.n - 1 - coalesce(e.n, 0) AS available
        FROM ranked r JOIN sizes s USING (microcat_id, region_id)
        LEFT JOIN excluded e USING (request_id)
        WHERE len(r.ids) < 10 AND len(r.ids) < available
        """,
        "Выдачу можно дополнить (запрос, выдано, доступно)",
    )


def check_answers(data_dir=Path("data"), output_dir=Path("."), *, allow_short=False):
    """Вернуть для каждого CSV количество запросов по длине выдачи."""
    with duckdb.connect(config={"threads": 4, "memory_limit": "5GB"}) as db:
        for table in ("catalog", "history", "requests", "requests_extra"):
            db.read_parquet(str(Path(data_dir) / f"{table}.parquet")).create_view(table)
        stats = {
            f"answer{suffix}.csv": _read_answer(db, Path(output_dir), suffix)
            for suffix in ("", "_extra")
        }
        # После сверки общей части достаточно проверить ограничения на полном наборе.
        _reject(
            db,
            """SELECT a.request_id FROM answer a
               LEFT JOIN answer_extra b USING (request_id)
               WHERE a.ids IS DISTINCT FROM b.ids""",
            "Рекомендации или их порядок не совпали между файлами",
        )
        _check_items(db, allow_short)
        return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--allow-short", action="store_true", help="разрешить незаполненные позиции"
    )
    args = parser.parse_args()
    try:
        stats = check_answers(
            args.data_dir, args.output_dir, allow_short=args.allow_short
        )
    except (ValueError, OSError, duckdb.Error) as error:
        parser.exit(1, f"Ошибка проверки: {error}\n")
    for name, counts in stats.items():
        print(
            f"{name} OK, {sum(counts.values())} запросов, длина → число запросов: {counts}"
        )


if __name__ == "__main__":
    main()
