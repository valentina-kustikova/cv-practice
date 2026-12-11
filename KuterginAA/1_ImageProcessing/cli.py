import argparse


def cli_argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Приложение для применения фильтров к изображениям."
    )

    parser.add_argument(
        "-i",
        "--input",
        required=True,
        type=str,
        help="Путь к входному изображению",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=str,
        help="Путь для сохранения результата",
    )
    parser.add_argument(
        "-f",
        "--filter",
        required=True,
        type=str,
        choices=[
            "resize",
            "gray",
            "antique",
            "fade",
            "infrared",
            "matte",
            "OldPhoto",
            "old_photo",
            "neon",
        ],
        help="Тип применяемого фильтра",
    )

    # Дополнительные параметры
    parser.add_argument(
        "--width",
        type=int,
        default=300,
        help="Ширина для фильтра resize",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=300,
        help="Высота для фильтра resize",
    )
    parser.add_argument(
        "--factor",
        type=float,
        default=0.5,
        help="Коэффициент выцветания (fade)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.06,
        help="Интенсивность зерна (OldPhoto)",
    )
    parser.add_argument(
        "--scratches",
        type=int,
        default=15,
        help="Количество царапин (OldPhoto)",
    )
    parser.add_argument(
        "--dust",
        type=int,
        default=300,
        help="Количество пятен пыли (OldPhoto)",
    )
    parser.add_argument(
        "--sepia",
        type=float,
        default=0.8,
        help="Интенсивность сепии (OldPhoto)",
    )
    parser.add_argument(
        "--vignette",
        type=float,
        default=0.5,
        help="Интенсивность затемнения по краям (OldPhoto)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Количество групп складок (OldPhoto)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Начальное значение генератора случайных чисел (OldPhoto)",
    )

    parser.add_argument(
        "--line-width",
        type=float,
        default=1.0,
        help="Ширина светлого контура (neon)",
    )
    parser.add_argument(
        "--glow-strength",
        type=float,
        default=1.0,
        help="Сила свечения вокруг контура (neon)",
    )

    return parser.parse_args()