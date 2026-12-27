from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .image_utils import Detection, Image


class ModelWrapper(ABC):
    """Abstract base wrapper around an OpenCV DNN ONNX object detection model."""

    def __init__(
        self,
        weights_path: str | Path,
        classnames: list[str],
        conf_threshold: float = 0.20,
        nms_threshold: float = 0.45,
        target_class: str | None = "car",
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"ONNX weights file not found: {self.weights_path}")

        self.classnames = classnames
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.target_class = target_class.lower() if target_class else None
        self.target_class_id = self._resolve_target_class_id(self.target_class)

        self.net = cv2.dnn.readNetFromONNX(str(self.weights_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.output_names = list(self.net.getUnconnectedOutLayersNames())

    def _resolve_target_class_id(self, target_class: str | None) -> int | None:
        if target_class is None:
            return None
        for idx, name in enumerate(self.classnames):
            if name.lower() == target_class:
                return idx
        raise ValueError(
            f"Target class '{target_class}' not found in classnames list."
        )

    @abstractmethod
    def set_input(self, image: Image) -> dict[str, Any]:
        """Preprocess image, set OpenCV DNN input blob, and return transform metadata."""

    def inference(self) -> tuple[np.ndarray, ...]:
        """Run forward pass through the ONNX network."""
        outputs = self.net.forward(self.output_names)
        if isinstance(outputs, np.ndarray):
            return (outputs,)
        return tuple(outputs)

    @abstractmethod
    def process_output(
        self, outputs: tuple[np.ndarray, ...], meta: dict[str, Any]
    ) -> list[Detection]:
        """Decode network outputs, map boxes to original frame, and apply NMS."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run end-to-end detection on a single BGR frame."""
        image = Image(frame)
        meta = self.set_input(image)
        outputs = self.inference()
        return self.process_output(outputs, meta)

    def _apply_nms(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
    ) -> list[Detection]:
        if boxes_xyxy.shape[0] == 0:
            return []

        widths = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        valid = (widths > 0.0) & (heights > 0.0)
        if not np.any(valid):
            return []

        boxes_xyxy = boxes_xyxy[valid]
        scores = scores[valid]
        class_ids = class_ids[valid]
        widths = widths[valid]
        heights = heights[valid]

        boxes_xywh = np.stack(
            [boxes_xyxy[:, 0], boxes_xyxy[:, 1], widths, heights], axis=1
        ).tolist()
        score_list = scores.astype(float).tolist()

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh, score_list, self.conf_threshold, self.nms_threshold
        )
        if len(indices) == 0:
            return []

        flat_indices = np.array(indices).reshape(-1)
        detections: list[Detection] = []
        for idx in flat_indices:
            cid = int(class_ids[idx])
            cname = (
                self.classnames[cid]
                if 0 <= cid < len(self.classnames)
                else str(cid)
            )
            detections.append(
                Detection(
                    x1=float(boxes_xyxy[idx, 0]),
                    y1=float(boxes_xyxy[idx, 1]),
                    x2=float(boxes_xyxy[idx, 2]),
                    y2=float(boxes_xyxy[idx, 3]),
                    confidence=float(scores[idx]),
                    class_id=cid,
                    class_name=cname,
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    @classmethod
    def create(
        cls,
        model_name: str,
        weights_path: str | Path,
        classnames: list[str],
        conf_threshold: float = 0.20,
        nms_threshold: float = 0.45,
        target_class: str | None = "car",
    ) -> ModelWrapper:
        registry: dict[str, type[ModelWrapper]] = {
            "yolov5s": YOLOv5Wrapper,
            "yolox_s": YOLOXWrapper,
            "nanodet": NanoDetWrapper,
        }
        key = model_name.lower()
        if key not in registry:
            supported = ", ".join(sorted(registry))
            raise ValueError(f"Unsupported model '{model_name}'. Choose from: {supported}")
        return registry[key](
            weights_path=weights_path,
            classnames=classnames,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            target_class=target_class,
        )


class YOLOv5Wrapper(ModelWrapper):
    """YOLOv5s ONNX detector (640x640, centered letterbox pad=114, RGB, [0, 1])."""

    INPUT_SIZE = (640, 640)

    def set_input(self, image: Image) -> dict[str, Any]:
        blob, meta = image.preprocess(
            input_size=self.INPUT_SIZE,
            keep_aspect=True,
            center_pad=True,
            pad_value=114,
            swap_rb=True,
            scale=1.0 / 255.0,
        )
        self.net.setInput(blob)
        return meta

    def process_output(
        self, outputs: tuple[np.ndarray, ...], meta: dict[str, Any]
    ) -> list[Detection]:
        preds = np.squeeze(outputs[0], axis=0)  # (25200, 85)
        obj_conf = preds[:, 4]
        cls_probs = preds[:, 5:]

        if self.target_class_id is not None:
            scores = obj_conf * cls_probs[:, self.target_class_id]
            mask = scores >= self.conf_threshold
            if not np.any(mask):
                return []
            preds = preds[mask]
            scores = scores[mask]
            class_ids = np.full(scores.shape[0], self.target_class_id, dtype=np.int32)
        else:
            class_ids = np.argmax(cls_probs, axis=1)
            scores = obj_conf * cls_probs[np.arange(cls_probs.shape[0]), class_ids]
            mask = scores >= self.conf_threshold
            if not np.any(mask):
                return []
            preds = preds[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        boxes_xyxy = np.stack(
            [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], axis=1
        )
        boxes_xyxy = Image.unproject_boxes(boxes_xyxy, meta)
        return self._apply_nms(boxes_xyxy, scores, class_ids)


class YOLOXWrapper(ModelWrapper):
    """YOLOX-s ONNX detector (640x640, top-left letterbox pad=114, BGR, [0, 255])."""

    INPUT_SIZE = (640, 640)
    STRIDES = (8, 16, 32)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._grid_x, self._grid_y, self._expanded_strides = self._build_grids()

    def _build_grids(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w, h = self.INPUT_SIZE
        gx_list: list[np.ndarray] = []
        gy_list: list[np.ndarray] = []
        st_list: list[np.ndarray] = []
        for stride in self.STRIDES:
            gw, gh = w // stride, h // stride
            xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
            gx_list.append(xv.reshape(-1).astype(np.float32))
            gy_list.append(yv.reshape(-1).astype(np.float32))
            st_list.append(np.full(gw * gh, stride, dtype=np.float32))
        return (
            np.concatenate(gx_list),
            np.concatenate(gy_list),
            np.concatenate(st_list),
        )

    def set_input(self, image: Image) -> dict[str, Any]:
        blob, meta = image.preprocess(
            input_size=self.INPUT_SIZE,
            keep_aspect=True,
            center_pad=False,
            pad_value=114,
            swap_rb=False,
            scale=1.0,
        )
        self.net.setInput(blob)
        return meta

    def process_output(
        self, outputs: tuple[np.ndarray, ...], meta: dict[str, Any]
    ) -> list[Detection]:
        preds = np.squeeze(outputs[0], axis=0)  # (8400, 85)
        obj_conf = preds[:, 4]
        cls_probs = preds[:, 5:]

        if self.target_class_id is not None:
            scores = obj_conf * cls_probs[:, self.target_class_id]
            mask = scores >= self.conf_threshold
            if not np.any(mask):
                return []
            sel_preds = preds[mask]
            scores = scores[mask]
            gx = self._grid_x[mask]
            gy = self._grid_y[mask]
            st = self._expanded_strides[mask]
            class_ids = np.full(scores.shape[0], self.target_class_id, dtype=np.int32)
        else:
            class_ids = np.argmax(cls_probs, axis=1)
            scores = obj_conf * cls_probs[np.arange(cls_probs.shape[0]), class_ids]
            mask = scores >= self.conf_threshold
            if not np.any(mask):
                return []
            sel_preds = preds[mask]
            scores = scores[mask]
            gx = self._grid_x[mask]
            gy = self._grid_y[mask]
            st = self._expanded_strides[mask]
            class_ids = class_ids[mask]

        cx = (sel_preds[:, 0] + gx) * st
        cy = (sel_preds[:, 1] + gy) * st
        w = np.exp(np.clip(sel_preds[:, 2], -20.0, 20.0)) * st
        h = np.exp(np.clip(sel_preds[:, 3], -20.0, 20.0)) * st

        boxes_xyxy = np.stack(
            [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], axis=1
        )
        boxes_xyxy = Image.unproject_boxes(boxes_xyxy, meta)
        return self._apply_nms(boxes_xyxy, scores, class_ids)


class NanoDetWrapper(ModelWrapper):
    """NanoDet-m-plus-1.5x_416 ONNX detector from OpenCV Zoo (416x416, GFL/DFL)."""

    INPUT_SIZE = (416, 416)
    STRIDES = (8, 16, 32)
    REG_MAX = 7
    MEAN = (103.53, 116.28, 123.675)  # BGR order
    STD = (57.375, 57.12, 58.395)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._bins = np.arange(self.REG_MAX + 1, dtype=np.float32)
        self._grids: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        w, h = self.INPUT_SIZE
        for stride in self.STRIDES:
            gw, gh = w // stride, h // stride
            xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
            self._grids[gw * gh] = (
                (xv.reshape(-1).astype(np.float32) + 0.5) * stride,
                (yv.reshape(-1).astype(np.float32) + 0.5) * stride,
                stride,
            )

    def set_input(self, image: Image) -> dict[str, Any]:
        blob, meta = image.preprocess(
            input_size=self.INPUT_SIZE,
            keep_aspect=True,
            center_pad=True,
            pad_value=0,
            swap_rb=False,
            scale=1.0,
            mean=self.MEAN,
            std=self.STD,
        )
        self.net.setInput(blob)
        return meta

    def process_output(
        self, outputs: tuple[np.ndarray, ...], meta: dict[str, Any]
    ) -> list[Detection]:
        num_classes = len(self.classnames)
        bbox_channels = 4 * (self.REG_MAX + 1)

        cls_by_cells: dict[int, np.ndarray] = {}
        reg_by_cells: dict[int, np.ndarray] = {}
        for tensor in outputs:
            arr = np.squeeze(tensor, axis=0) if tensor.ndim == 3 else tensor
            cells, channels = arr.shape
            if channels == num_classes:
                cls_by_cells[cells] = arr
            elif channels == bbox_channels:
                reg_by_cells[cells] = arr

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_class_ids: list[np.ndarray] = []

        for cells, (cx, cy, stride) in self._grids.items():
            if cells not in cls_by_cells or cells not in reg_by_cells:
                continue
            cls_scores = cls_by_cells[cells]
            reg_preds = reg_by_cells[cells]

            if self.target_class_id is not None:
                scores = cls_scores[:, self.target_class_id]
                mask = scores >= self.conf_threshold
                if not np.any(mask):
                    continue
                scores = scores[mask]
                class_ids = np.full(scores.shape[0], self.target_class_id, dtype=np.int32)
            else:
                class_ids = np.argmax(cls_scores, axis=1)
                scores = cls_scores[np.arange(cells), class_ids]
                mask = scores >= self.conf_threshold
                if not np.any(mask):
                    continue
                scores = scores[mask]
                class_ids = class_ids[mask]

            sel_reg = reg_preds[mask].reshape(-1, 4, self.REG_MAX + 1)
            sel_reg = sel_reg - np.max(sel_reg, axis=-1, keepdims=True)
            exp_reg = np.exp(sel_reg)
            probs = exp_reg / np.sum(exp_reg, axis=-1, keepdims=True)
            dists = np.sum(probs * self._bins, axis=-1) * stride  # (K, 4): l, t, r, b

            sel_cx = cx[mask]
            sel_cy = cy[mask]
            boxes = np.stack(
                [
                    sel_cx - dists[:, 0],
                    sel_cy - dists[:, 1],
                    sel_cx + dists[:, 2],
                    sel_cy + dists[:, 3],
                ],
                axis=1,
            )
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_class_ids.append(class_ids)

        if not all_boxes:
            return []

        boxes_xyxy = Image.unproject_boxes(np.concatenate(all_boxes, axis=0), meta)
        scores_arr = np.concatenate(all_scores, axis=0)
        class_ids_arr = np.concatenate(all_class_ids, axis=0)
        return self._apply_nms(boxes_xyxy, scores_arr, class_ids_arr)
