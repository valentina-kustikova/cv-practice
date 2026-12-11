"""Проверяет датасет и скачивает отсутствующие веса YOLOX."""
import argparse
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "car_detection_dataset"
URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=("nano", "tiny", "s"), default="nano")
    args = parser.parse_args()

    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    weights = models / f"yolox_{args.model}.onnx"
    if weights.is_file():
        print(f"Веса уже существуют: {weights}")
    else:
        temporary = weights.with_suffix(".onnx.part")
        print(f"Скачивание {weights.name}...", flush=True)
        try:
            urlretrieve(f"{URL}/{weights.name}", temporary)
            temporary.replace(weights)
        finally:
            temporary.unlink(missing_ok=True)

    missing = [path for path in (DATA / "imgs_MOV03478", DATA / "mov03478_bboxes.txt")
               if not (path.is_dir() if path.name == "imgs_MOV03478" else path.is_file())]
    if missing:
        print(f"Датасет не найден. Скопируйте его с флешки в {DATA}.", file=sys.stderr)
        print("Ожидаются папка imgs_MOV03478 и файл mov03478_bboxes.txt.", file=sys.stderr)
        return 1
    print(f"Датасет найден: {DATA}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, URLError) as error:
        print(f"Не удалось подготовить файлы: {error}", file=sys.stderr)
        raise SystemExit(1)
