import tempfile
import unittest
from pathlib import Path
import numpy as np
from data import Image, FrameReader, FrameWriter, read_image, save_image
from models import YOLOv5, YOLOv8, YOLOX, output_rows
from visualization import draw_rectangles


class DetectorsTests(unittest.TestCase):
    def test_letterbox(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        image = Image(frame)
        blob = image.to_tensor(640)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        np.testing.assert_allclose(blob[0, :, 0, 0], np.full(3, 114 / 255))
        np.testing.assert_allclose(image.to_original([[300, 180, 100, 100]]), [[250, 50, 350, 150]])
        image.to_tensor(640, centered=False, swap_rb=False, scale=1)
        np.testing.assert_allclose(image.to_original([[100, 100, 20, 40]]), [[90, 80, 110, 120]])

    def test_output_shapes(self):
        self.assertEqual(output_rows(np.zeros((1, 84, 100)), 84).shape, (100, 84))
        self.assertEqual(output_rows(np.zeros((1, 100, 85)), 85).shape, (100, 85))
        with self.assertRaises(ValueError):
            output_rows(np.zeros((1, 9, 10)), 85)

    def test_yolo_v5_and_v8(self):
        for cls, columns in [(YOLOv5, 85), (YOLOv8, 84)]:
            model = cls.__new__(cls)
            model.classes = [str(x) for x in range(80)]
            model.car_id = 2
            model.confidence = 0.25
            model.nms_iou = 0.45
            model.image = Image(np.zeros((640, 640, 3), np.uint8))
            model.image.to_tensor(640)
            rows = np.zeros((3, columns), np.float32)
            rows[:, :4] = [[100, 100, 40, 40], [101, 100, 40, 40], [300, 300, 40, 40]]
            if cls is YOLOv5:
                rows[:, 4] = 0.8
                rows[:2, 7] = [0.9, 0.7]
                rows[2, 6] = 0.9
                output = rows[None]
                expected = 0.72
            else:
                rows[:2, 6] = [0.9, 0.7]
                rows[2, 5] = 0.9
                output = rows.T[None]
                expected = 0.9
            detections = model.process_output(output)
            self.assertEqual(len(detections), 1)
            self.assertAlmostEqual(detections[0].confidence, expected, places=5)
            np.testing.assert_allclose(detections[0].box, [80, 80, 120, 120])
            self.assertFalse(np.array_equal(draw_rectangles(model.image.frame, detections), model.image.frame))

    def test_yolox(self):
        model = YOLOX.__new__(YOLOX)
        model.classes = [str(x) for x in range(80)]
        model.grid, model.strides = model.make_grid(640)
        self.assertEqual(len(model.grid), 8400)
        rows = np.zeros((1, 8400, 85), np.float32)
        rows[0, 1, :4] = [0.5, 0.5, 0, 0]
        rows[0, 1, 4] = 0.8
        rows[0, 1, 7] = 0.9
        boxes, scores = model.decode(rows)
        np.testing.assert_allclose(boxes[1], [12, 4, 8, 8])
        self.assertAlmostEqual(scores[1, 2], 0.72, places=5)

    def test_frames(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            frames = root / "кадры"
            output = root / "выход"
            image = np.zeros((48, 64, 3), np.uint8)
            for i in [10, 2, 1]:
                save_image(frames / f"{i}.jpg", image)
            with FrameReader.create(frames, 2) as reader:
                batches = list(reader)
            self.assertEqual([[x[0] for x in b] for b in batches], [[1, 2], [10]])
            FrameWriter.create(output).write_all(batches)
            self.assertEqual(read_image(output / "000010.jpg").shape, image.shape)


if __name__ == "__main__":
    unittest.main()
