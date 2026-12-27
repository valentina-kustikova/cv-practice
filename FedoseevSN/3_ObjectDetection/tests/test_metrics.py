import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from metrics import iou, load_ground_truth, calculate_frame_stats, evaluate_dataset, calculate_metrics, Stats


def detection(box, confidence=0.9, cls="car"):
    return SimpleNamespace(box=box, confidence=confidence, class_name=cls)


class MetricsTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 1/3)
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 20, 10)), 0)
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1)

    def test_matching_once(self):
        box = (0, 0, 10, 10)
        stats = calculate_frame_stats(
            [detection(box), detection(box, 0.8), detection(box, cls="bus")],
            [box, (30, 30, 40, 40)])
        self.assertEqual(stats, Stats(1, 1, 1))

    def test_empty_frames(self):
        self.assertEqual(calculate_frame_stats([], [(0, 0, 4, 4)]), Stats(0, 0, 1))
        self.assertEqual(calculate_frame_stats([detection((0, 0, 4, 4))], []), Stats(0, 1, 0))
        self.assertEqual(calculate_metrics(Stats()), (0, 0, 0))

    def test_totals(self):
        stats = evaluate_dataset([Stats(3, 1, 1), Stats(1, 0, 2)])
        self.assertEqual(stats, Stats(4, 1, 3))
        self.assertAlmostEqual(calculate_metrics(stats)[0], 4/7)
        self.assertAlmostEqual(calculate_metrics(stats)[1], 1/5)
        self.assertAlmostEqual(calculate_metrics(stats)[2], 2/3)

    def test_annotations(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "разметка.txt"
            path.write_text("000001 CAR 1 2 3 4\n000001 BUS 0 0 10 10\n000002 CAR 5 6 7 8\n", encoding="utf-8")
            self.assertEqual(load_ground_truth(path), {1: [(1, 2, 3, 4)], 2: [(5, 6, 7, 8)]})


if __name__ == "__main__":
    unittest.main()
