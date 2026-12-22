"""Проверяет датасет и скачивает отсутствующие файлы моделей."""
import argparse
from pathlib import Path
from shutil import copyfileobj
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from model_settings import DEFAULT_MODEL, MODELS, MODELS_DIR

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "car_detection_dataset"
YOLOX_RELEASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
TF_ZOO = "https://storage.googleapis.com/download.tensorflow.org/models/object_detection"
OPENCV_CONFIGS = "https://raw.githubusercontent.com/opencv/opencv_extra/4.12.0/testdata/dnn"


def download(url, target, archive_member=None):
    """Сохраняет готовый файл модели или нужный граф из архива."""
    if target.is_file():
        print(f"Файл уже существует: {target.name}")
        return
    print(f"Скачивание {target.name}…", flush=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        temporary = Path(temp) / "download"
        with urlopen(url, timeout=60) as response, temporary.open("wb") as file:
            copyfileobj(response, file)
            expected_size = response.headers.get("Content-Length")
            if expected_size is not None and file.tell() != int(expected_size):
                raise OSError(f"Неполная загрузка {target.name}")
        if archive_member:
            graph = Path(temp) / "model.pb"
            with tarfile.open(temporary, "r:gz") as archive:
                member = archive.extractfile(archive_member)
                if member is None:
                    raise ValueError(f"В архиве отсутствует граф {archive_member}")
                with member, graph.open("wb") as file:
                    copyfileobj(member, file)
            temporary = graph
        temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=(*MODELS, "all"), default=DEFAULT_MODEL)
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    models = MODELS if args.model == "all" else (args.model,)
    for model in models:
        weights = MODELS_DIR / MODELS[model]["weights"]
        if model == "yolox":
            download(f"{YOLOX_RELEASE}/{weights.name}", weights)
        else:
            graph = weights.stem
            download(f"{TF_ZOO}/{graph}.tar.gz", weights, f"{graph}/frozen_inference_graph.pb")
            config = weights.with_suffix(".pbtxt")
            download(f"{OPENCV_CONFIGS}/{config.name}", config)

    missing = [path for path in (DATA / "imgs_MOV03478", DATA / "mov03478_bboxes.txt")
               if not (path.is_dir() if path.name == "imgs_MOV03478" else path.is_file())]
    if missing:
        print(f"В {DATA} ожидаются папка imgs_MOV03478 и файл mov03478_bboxes.txt.", file=sys.stderr)
        return 1
    print(f"Датасет найден: {DATA}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, tarfile.TarError, EOFError, KeyError) as error:
        print(f"Не удалось подготовить файлы: {error}", file=sys.stderr)
        raise SystemExit(1)
