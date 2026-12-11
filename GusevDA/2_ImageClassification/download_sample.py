"""Скачать небольшую воспроизводимую часть открытого набора из задания."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import random
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE = "https://cloud.unn.ru/public.php/webdav/"
AUTH = "Basic " + base64.b64encode(b"MPfwfnbB6HaSXLC:").decode()
NS = {"d": "DAV:"}


def request(path, method="GET"):
    url = BASE + urllib.parse.quote(urllib.parse.unquote(path), safe="/")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, method=method,
                                         headers={"Authorization": AUTH, "Depth": "1"})
            with urllib.request.urlopen(req, timeout=90) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def list_files(path):
    root = ET.fromstring(request(path, "PROPFIND"))
    result = []
    for item in root:
        href = item.findtext("d:href", namespaces=NS)
        relative = urllib.parse.unquote(href).split("/public.php/webdav/", 1)[1]
        if relative.rstrip("/") != path.rstrip("/"):
            result.append(relative)
    return result


def download(item):
    remote, local = item
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        content = request(remote)
        local.write_bytes(content)
    return remote, str(local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data")
    parser.add_argument("--train-per-class", type=int, default=10)
    parser.add_argument("--test-per-class", type=int, default=4)
    args = parser.parse_args()
    if min(args.train_per_class, args.test_per_class) < 1:
        parser.error("Количество изображений должно быть положительным")
    output = Path(args.output)
    if (output / "manifest.csv").exists():
        parser.error("Выборка уже существует; для другой выборки укажите новую папку --output")
    jobs = []
    rng = random.Random(42)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for split, count in [("trainval", args.train_per_class), ("test", args.test_per_class)]:
            folders = []
            for source in ["NNSUDataset", "ExtDataset"]:
                folders.extend(path for path in list_files(f"{split}/{source}/") if path.endswith("/"))
            groups = {}
            for folder, files in zip(folders, pool.map(list_files, folders)):
                label = Path(folder.rstrip("/")).name
                groups.setdefault(label, []).extend(path for path in files
                    if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
            for label, files in sorted(groups.items()):
                for remote in rng.sample(sorted(files), min(count, len(files))):
                    jobs.append((remote, output / remote))
            print(f"{split}: {len(groups)} классов", flush=True)
        rows = list(pool.map(download, jobs))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["remote_path", "local_path"])
        writer.writerows(rows)
    print(f"Скачано {len(rows)} изображений. Это подвыборка, а не весь набор задания.")


if __name__ == "__main__":
    main()
