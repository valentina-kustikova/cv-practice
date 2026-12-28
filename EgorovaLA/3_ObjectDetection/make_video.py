"""Собрать исходный ролик без рамок и разметку для тех же кадров."""
import argparse
from itertools import islice
from pathlib import Path

from frames import DirectoryFrameReader, VideoFrameWriter


def build_video(dataset, output, count):
    reader = DirectoryFrameReader(dataset / "imgs_MOV03478", first_id=None)
    if not 1 <= count <= len(reader.entries):
        raise ValueError(f"Для --count выберите число от 1 до {len(reader.entries)}")
    for expected, (number, _) in enumerate(reader.entries[:count]):
        if number != expected:
            raise ValueError(f"В последовательности отсутствует кадр {expected}")

    annotations = (dataset / "mov03478_bboxes.txt").read_text(encoding="utf-8-sig")
    lines = [line for line in annotations.splitlines()
             if line.strip() and 0 <= int(line.split()[0]) < count]
    writer = VideoFrameWriter(output, fps=25)
    try:
        for _, name, frame in islice(reader, count):
            writer.write(name, frame)
    finally:
        writer.release()
    output.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Папка с imgs_MOV03478 и mov03478_bboxes.txt")
    parser.add_argument("--output", type=Path, default=Path("example/traffic.mp4"))
    parser.add_argument("--count", type=int, default=125)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("Укажите выходной файл .mp4")
    if args.output.with_suffix(".txt").resolve() == (args.dataset / "mov03478_bboxes.txt").resolve():
        parser.error("Выберите другое имя, чтобы сохранить исходную разметку")
    build_video(args.dataset, args.output, args.count)
