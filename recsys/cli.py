"""Команды для проверки решения, расчёта рекомендаций и обучения."""

import argparse
import subprocess
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="recsys", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True, metavar="команда")

    check = commands.add_parser("check", help="проверить оба CSV по исходным данным")
    check.add_argument("--output-dir", type=Path, default=Path("."), help="папка с CSV")

    verify = commands.add_parser(
        "verify", help="воспроизвести и сравнить ответ побайтно"
    )
    verify.add_argument(
        "--full", action="store_true", help="проверить также answer_extra.csv"
    )

    infer = commands.add_parser("infer", help="рассчитать и сохранить оба CSV")
    infer.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work/predictions"),
        help="папка для результатов (по умолчанию work/predictions)",
    )

    validate = commands.add_parser("validate", help="провести временную валидацию")
    validate.add_argument(
        "--day",
        type=int,
        default=1,
        choices=range(1, 12),
        help="день проверки, 1 — последний размеченный",
    )
    commands.add_parser("train", help="обучить четыре модели и сохранить их в work/")
    return root


def run(args: argparse.Namespace) -> None:
    if args.command == "check":
        from recsys.inference.checks import check_answers

        for name, counts in check_answers(output_dir=args.output_dir).items():
            print(f"{name} OK, {sum(counts.values())} запросов")
    elif args.command in ("verify", "infer"):
        from recsys.inference import export

        if args.command == "verify":
            export.run(small=not args.full)
        else:
            export.run(small=False, output_dir=args.output_dir)
    elif args.command == "validate":
        from recsys.research.experiment import run as validate

        validate(args.day)
    elif args.command == "train":
        from recsys.research.train import train

        train()


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    import duckdb

    try:
        run(args)
    except (ValueError, OSError, duckdb.Error, subprocess.CalledProcessError) as error:
        cli.exit(1, f"Ошибка выполнения: {error}\n")
