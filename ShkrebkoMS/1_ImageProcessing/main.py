import argparse
import sys

import cv2
from filters import ImageFilter


def cli_argument_parser():
    # Разбор аргументов командной строки
    parser = argparse.ArgumentParser(description="Применение фильтров к изображению")

    parser.add_argument("-i", "--input", required=True,
                        help="путь к входному изображению")
    parser.add_argument("-o", "--output", required=True,
                        help="путь для сохранения результата")
    parser.add_argument("-f", "--filter", required=True,
                        choices=["resize", "gray", "antique", "fade_color", "film_effect", "matte", "old_photo", "neon"],
                        help="тип фильтра")
    parser.add_argument("-p", "--param", type=float, default=None,
                        help="параметр фильтра (например, коэффициент масштабирования для resize и др. фильтров)")
    parser.add_argument("-s", "--softness", type=float, default=None,
                        help="мягкость края маски (для matte)")
    parser.add_argument("-w", "--line-width", type=float, default=1.0,
                        help="толщина линии neon, больше 0 (по умолчанию 1)")
    parser.add_argument("-g", "--glow-strength", type=float, default=1.0,
                        help="сила свечения neon, от 0 (по умолчанию 1)")

    return parser.parse_args()


def read_image(image_path):
    # Чтение изображения из файла
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {image_path}")
    return image


def main():
    # Разбор аргументов, чтение, применение фильтра и сохранение
    args = cli_argument_parser()

    try:
        image = read_image(args.input)
    except FileNotFoundError as error:
        print("Ошибка:", error)
        sys.exit(1)

    try:
        image_filter = ImageFilter.get_filter(
            args.filter, args.param, args.softness,
            line_width=args.line_width, glow_strength=args.glow_strength
        )
    except ValueError as error:
        print("Ошибка:", error)
        sys.exit(1)

    result = image_filter.apply_filter(image)

    cv2.imwrite(args.output, result)
    print("Готово, результат сохранён в", args.output)


if __name__ == "__main__":
    main()