import sys
from pathlib import Path

import cv2

from detector import YoloDetector, draw_rectangles, read_classnames
from frames import read_image


def compare_models(frame, classes, confidence=0.25, nms=0.45):
    folder = Path(__file__).resolve().parent

    # Каждая модель получает один и тот же исходный кадр.
    pictures = []
    results = {}
    for name in ["yolov5n", "yolov8n", "yolo11n"]:
        weights = folder / "models" / (name + ".onnx")
        model = YoloDetector(name, weights, classes, confidence=confidence, nms=nms)

        detections = model.detect(frame)
        results[name] = detections
        picture = draw_rectangles(frame, detections)

        # Добавляем сверху место для названия модели.
        picture = cv2.copyMakeBorder(picture, 40, 0, 0, 0, cv2.BORDER_CONSTANT)
        title = f"{name} | CAR: {len(detections)}"
        cv2.putText(picture, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)
        pictures.append(picture)

    # Соединяем три результата слева направо.
    return cv2.hconcat(pictures), results


def show_comparison(comparison):
    height, width = comparison.shape[:2]
    cv2.namedWindow("Comparison", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Comparison", 1200, round(height * 1200 / width))
    cv2.imshow("Comparison", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Пример запуска: python compare.py путь/к/кадру.jpg")
    classes = read_classnames(Path(__file__).with_name("coco.names"))
    comparison, _ = compare_models(read_image(sys.argv[1]), classes)
    show_comparison(comparison)
