
import cv2


def draw_rectangles(
    image,
    detections,
    thickness=2,
    font_scale=0.5
):
    if image is None or image.ndim != 3:
        raise ValueError("Invalid input image")

    result = image.copy()

    height, width = result.shape[:2]

    color = (0, 220, 0)

    for detection in detections:
        x1, y1, x2, y2 = detection.box

        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(0, min(int(x2), width - 1))
        y2 = max(0, min(int(y2), height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        label = (
            f"{detection.class_name} "
            f"{detection.confidence:.2f}"
        )

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            1
        )

        label_width = text_width + 8
        label_height = text_height + baseline + 8

        label_x = min(
            max(0, x1),
            max(0, width - label_width)
        )

        if y1 >= label_height:
            label_y = y1 - label_height
        else:
            label_y = y1

        label_y = min(
            max(0, label_y),
            max(0, height - label_height)
        )

        cv2.rectangle(
            result,
            (label_x, label_y),
            (label_x + label_width, label_y + label_height),
            color,
            -1
        )

        cv2.putText(
            result,
            label,
            (label_x + 4, label_y + text_height + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return result
