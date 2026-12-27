"""Консольное приложение: аргументы → чтение → фильтрация → сохранение."""

from __future__ import annotations  # Отложенная обработка аннотаций типов.

import argparse  # Стандартный модуль разбора аргументов командной строки.
from pathlib import Path  # Удобная работа с файловыми путями Windows и Linux.
import sys  # Доступ к потоку ошибок stderr и к коду завершения программы.

import cv2  # OpenCV используется только для файлового ввода/вывода изображений.
import numpy as np  # Нужен для аннотации типа массива изображения.

# Импортируем общий интерфейс и реестр; конкретные классы создаёт фабрика.
from image_filters import FILTER_REGISTRY, ImageFilter

# Список допустимых фильтров получается из реестра, чтобы имена в CLI
# и фабричном методе не расходились при добавлении нового фильтра.
FILTER_NAMES = list(FILTER_REGISTRY)


def cli_argument_parser(argv: list[str] | None = None) -> argparse.Namespace:
    """Настраивает и разбирает аргументы командной строки.

    argv=None: argparse читает аргументы из sys.argv[1:] (без имени скрипта).
    Можно передать список строк явно, например в автоматическом тесте.
    Namespace — объект, поля которого доступны как args.input, args.filter и т. д.
    """
    # ArgumentParser автоматически формирует справку --help и проверяет ввод.
    parser = argparse.ArgumentParser(
        description="Применение учебных фильтров к изображению с использованием OpenCV и NumPy."
    )
    # required=True: без обязательного параметра разбор завершится с ошибкой.
    # Пути читаются как строки, по умолчанию type=str.
    parser.add_argument("--input", required=True, help="Путь к входному изображению")
    parser.add_argument("--output", required=True, help="Путь для сохранения результата")
    # choices ограничивает набор допустимых строк именами из реестра.
    parser.add_argument(
        "--filter", required=True, choices=FILTER_NAMES,
        help="Фильтр: resize, grayscale, antique, fade, film, matte, scratches или neon",
    )
    # type=int автоматически преобразует строку в целое число.
    # Если параметр не указан, значение None; для resize его проверит build_filter.
    parser.add_argument("--width", type=int, help="Новая ширина (для resize)")
    parser.add_argument("--height", type=int, help="Новая высота (для resize)")
    # default задаёт значение, если пользователь не передал параметр.
    parser.add_argument(
        "--interpolation", choices=["nearest", "bilinear"], default="bilinear",
        help="Способ масштабирования: nearest или bilinear (по умолчанию bilinear)",
    )
    # float допускает дробные числа; допустимый диапазон проверяет конструктор.
    parser.add_argument(
        "--strength", type=float, default=0.8,
        help="Сила эффекта от 0 до 1 (для antique, fade, film, matte и neon)",
    )
    # Независимая регулировка тёмной виньетки для Antique.
    parser.add_argument(
        "--vignette", type=float, default=0.68,
        help="Максимальная сила затемнения краёв для antique (от 0 до 1)",
    )
    # Относительная ширина белой переходной зоны для Matte.
    parser.add_argument(
        "--softness", type=float, default=0.28,
        help="Ширина плавного перехода для matte, число от 0.01 до значения меньше 1",
    )
    # Параметры распределения зерна, количества и воспроизводимости царапин.
    parser.add_argument(
        "--noise-strength", type=float, default=12.0,
        help="Сила шума для scratches (стандартное отклонение гауссова шума)",
    )
    parser.add_argument(
        "--scratch-count", type=int, default=40,
        help="Количество тёмных царапин для scratches",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Начальное значение генератора случайных чисел для scratches",
    )
    # argparse отклонит неподдерживаемый цвет до чтения файла.
    parser.add_argument(
        "--neon-color", choices=["cyan", "magenta", "green"], default="cyan",
        help="Цвет неонового свечения для neon",
    )
    # Запускаем реальный разбор. При корректном вводе возвращается Namespace.
    # При ошибке argparse сам выведет подсказку и завершится с кодом 2.
    return parser.parse_args(argv)


def read_image(filename: str | Path) -> np.ndarray:
    """Проверяет путь и возвращает непустое цветное изображение H×W×3."""
    path = Path(filename)  # Преобразуем строку в объект пути.
    if not path.exists():  # Проверяем, существует ли файл или папка.
        raise FileNotFoundError(f"Файл не найден: {path}")
    if not path.is_file():  # Папка не может быть декодирована как фотография.
        raise ValueError(f"Указанный путь не является файлом: {path}")

    # IMREAD_COLOR декодирует фото как 8-битное BGR (3 канала).
    # Даже серое входное фото преобразуется в 3 одинаковых канала; alpha
    # прозрачности отбрасывается. Цветные фильтры работают с единым форматом.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    # OpenCV при неудачном чтении часто возвращает None вместо исключения.
    if image is None:
        raise ValueError(
            f"Не удалось прочитать изображение '{path}'. Проверьте формат файла и права доступа."
        )
    if image.size == 0:  # size — общее количество элементов всех каналов.
        raise ValueError(f"Изображение '{path}' пустое.")
    return image


def build_filter(args: argparse.Namespace) -> ImageFilter:
    """Передаёт фабрике только параметры, которые нужны выбранному фильтру."""
    # resize принимает размеры и метод интерполяции, а не strength.
    if args.filter == "resize":
        if args.width is None or args.height is None:
            raise ValueError("Для фильтра resize обязательно укажите --width и --height.")
        return ImageFilter.get_filter(
            "resize", width=args.width, height=args.height, interpolation=args.interpolation
        )
    # Для Antique добавлена отдельная сила виньетки. Остальные параметры
    # передаются по именам, соответствующим __init__ конкретного класса.
    if args.filter == "antique":
        return ImageFilter.get_filter(
            "antique", strength=args.strength, vignette=args.vignette
        )
    if args.filter in {"fade", "film"}:
        return ImageFilter.get_filter(args.filter, strength=args.strength)
    if args.filter == "matte":
        return ImageFilter.get_filter(
            "matte", strength=args.strength, softness=args.softness
        )
    if args.filter == "scratches":
        return ImageFilter.get_filter(
            "scratches", noise_strength=args.noise_strength,
            scratch_count=args.scratch_count, seed=args.seed,
        )
    if args.filter == "neon":
        return ImageFilter.get_filter(
            "neon", strength=args.strength, color=args.neon_color
        )
    # Оставшийся допустимый вариант — grayscale, параметров не требует.
    return ImageFilter.get_filter("grayscale")


def main(argv: list[str] | None = None) -> int:
    """Выполняет требуемые четыре этапа и возвращает код завершения."""
    try:
        # Этап 1. Разбираем параметры.
        args = cli_argument_parser(argv)
        # Этап 2. Считываем фотографию, проверяя исключения.
        image = read_image(args.input)
        # Этап 3. Создаём фильтр и вызываем единый метод.
        # Полиморфизм: имя apply_filter одинаковое, реализация зависит от класса.
        image_filter = build_filter(args)
        result = image_filter.apply_filter(image)

        # Этап 4. Обеспечиваем существование папки и записываем изображение.
        output_path = Path(args.output)
        # parents=True создаёт и промежуточные папки; exist_ok=True не считает
        # уже существующую папку ошибкой. parent — папка, не имя самого файла.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # imwrite выбирает кодек по расширению (.png, .jpg и т. д.) и возвращает
        # bool: True при успешной записи, False при неудаче.
        saved = cv2.imwrite(str(output_path), result)
        if not saved:
            raise OSError(f"OpenCV не смог сохранить результат в файл: {output_path}")

        # shape[1] — ширина W, shape[0] — высота H.
        print(f"Фильтр '{args.filter}' применён успешно.")
        print(f"Размер исходного изображения: {image.shape[1]}x{image.shape[0]}")
        print(f"Размер результата: {result.shape[1]}x{result.shape[0]}")
        print(f"Результат сохранён: {output_path}")
        return 0  # Стандартный код успешного завершения.
    except (ValueError, OSError, cv2.error) as error:
        # FileNotFoundError — наследник OSError. Перехватываем ошибки путей,
        # параметров и OpenCV; stderr отделяет диагностические сообщения.
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1  # Ненулевой код сообщает операционной системе об ошибке.


# При прямом запуске __name__ == "__main__"; при импорте main.py в тесте
# условие ложно, поэтому программа сама не запускается.
if __name__ == "__main__":
    # SystemExit передаёт возвращённый main код завершения интерпретатору.
    raise SystemExit(main())
