"""Отрисовка рамок, подписей и уверенности."""
import cv2


def draw_rectangles(frame, detections):
    result = frame.copy()
    h, w = result.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = map(round, det.box)
        x1, x2 = max(0, min(w-1, x1)), max(0, min(w-1, x2))
        y1, y2 = max(0, min(h-1, y1)), max(0, min(h-1, y2))
        color = (0, 210, 0)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name.upper()} {det.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1-th-base-4)
        bottom = min(h-1, top+th+base+4)
        cv2.rectangle(result, (x1, top), (min(w-1, x1+tw+4), bottom), color, -1)
        cv2.putText(result, label, (x1+2, min(h-1, top+th+1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return result
