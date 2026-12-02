"""Полный набор из задания с уменьшением фото при сохранении на диск."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np

from download_sample import list_files, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data_compact")
    parser.add_argument("--reuse", default="data", help="Уже скачанные исходные фото")
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.max_side < 224 or not 1 <= args.quality <= 100 or args.workers < 1:
        parser.error("Нужны max-side >= 224, quality 1–100, workers >= 1")
    cv2.setNumThreads(1)
    output = Path(args.output)
    if output.resolve() == Path(args.reuse).resolve():
        parser.error("Для компактной копии укажите отдельную папку --output")
    output.mkdir(parents=True, exist_ok=True)
    reuse = Path(args.reuse)
    started = time.monotonic()

    def convert(remote):
        destination = output / (remote + ".jpg")
        if not destination.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"Недопустимый путь в наборе: {remote}")
        source = reuse / remote
        content = source.read_bytes() if source.exists() else request(remote)
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Не читается фото: {remote}")
        original_height, original_width = image.shape[:2]
        scale = min(1, args.max_side / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, (max(1, round(original_width * scale)),
                                      max(1, round(original_height * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        if not ok:
            raise OSError(f"Не кодируется фото: {remote}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(destination)
        return [remote, str(destination.relative_to(output)), len(content), destination.stat().st_size,
                original_width, original_height, image.shape[1], image.shape[0],
                hashlib.sha256(content).hexdigest()]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split in ["trainval", "test"]:
            marker = output / f"{split}_complete.csv"
            if marker.exists():
                print(f"{split} уже подготовлен", flush=True)
                continue
            folders = []
            for source in ["NNSUDataset", "ExtDataset"]:
                folders.extend(path for path in list_files(f"{split}/{source}/") if path.endswith("/"))
            files = sorted(path for group in pool.map(list_files, folders) for path in group
                           if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
            print(f"{split}: найдено {len(files)} фото", flush=True)
            rows, errors = [], []
            futures = {pool.submit(convert, path): path for path in files}
            for future in as_completed(futures):
                try:
                    rows.append(future.result())
                except Exception as error:
                    errors.append((futures[future], str(error)))
                    print(f"Ошибка: {errors[-1]}", flush=True)
                if (len(rows) + len(errors)) % 100 == 0:
                    print(f"{split}: {len(rows)}/{len(files)}, {time.monotonic() - started:.0f} с", flush=True)
            if errors:
                raise RuntimeError(f"Не удалось загрузить {len(errors)} фото; список ошибок выведен выше")
            with marker.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["original_path", "compact_path", "original_bytes", "compact_bytes",
                                 "original_width", "original_height", "width", "height", "original_sha256"])
                writer.writerows(sorted(rows))
            print(f"ГОТОВО {split}: {len(rows)} фото; размер {sum(row[3] for row in rows) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
