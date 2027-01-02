import sys
from pathlib import Path
import tempfile
import unittest

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bow import BagOfWords
from data import ArchitectureDataLoader, read_image
from features import FeatureExtractor


class ClassificationTests(unittest.TestCase):
    def test_nested_dataset_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            for label in ["01_First", "02_Second"]:
                folder = root / "NNSUDataset" / label
                folder.mkdir(parents=True)
                for index in range(2):
                    image = rng.integers(0, 256, (120, 120, 3), dtype=np.uint8)
                    cv2.imwrite(str(folder / f"{index}.png"), image)
            paths, labels = ArchitectureDataLoader(root).load()
            self.assertEqual(len(paths), 4)
            self.assertEqual(set(labels), {"01_First", "02_Second"})
            model = BagOfWords(words=4, nfeatures=50)
            model.fit(paths, labels)
            image = read_image(paths[0])
            label, histogram = model.predict(image)
            self.assertAlmostEqual(float(histogram.sum()), 1.0, places=5)
            model.save_model(root / "model.joblib")
            restored = BagOfWords.load_model(root / "model.joblib")
            new_label, new_histogram = restored.predict(image)
            self.assertEqual(new_label, label)
            self.assertEqual(restored.normalization, model.normalization)
            self.assertEqual(restored.words, model.words)
            np.testing.assert_array_equal(histogram, new_histogram)
            self.assertEqual(restored.predict(np.zeros_like(image))[1].sum(), 0)

    def test_empty_images_and_binary_descriptors(self):
        blank = np.zeros((128, 128, 3), dtype=np.uint8)
        self.assertEqual(FeatureExtractor.create("sift").detect_and_compute(blank).shape, (0, 128))
        rng = np.random.default_rng(17)
        noisy = rng.integers(0, 256, (160, 160, 3), dtype=np.uint8)
        descriptors = FeatureExtractor.create("orb").detect_and_compute(noisy)
        self.assertGreater(len(descriptors), 0)
        self.assertEqual(descriptors.shape[1], 256)
        self.assertTrue(np.all((descriptors == 0) | (descriptors == 1)))

    def test_bad_data_and_single_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                ArchitectureDataLoader(root).load()
            (root / "broken.png").write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                read_image(root / "broken.png")
            with self.assertRaises(ValueError):
                ArchitectureDataLoader(root).load()
            with self.assertRaises(ValueError):
                BagOfWords(words=4).fit([], ["one"])

    def test_legacy_model_keeps_original_histogram_processing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.joblib"
            model = BagOfWords(words=4, normalization="l1", svm_c=1)
            # В старом формате не было настройки преобразования гистограмм.
            joblib.dump({"method": model.method, "words": model.words,
                         "nfeatures": model.nfeatures, "dictionary": model.dictionary,
                         "classifier": model.classifier}, path)
            restored = BagOfWords.load_model(path)
            values = np.array([[0.5, 0.25, 0.25, 0]], dtype=np.float32)
            np.testing.assert_array_equal(restored.classifier_features(values), values)
            self.assertEqual(restored.normalization, "l1")


if __name__ == "__main__":
    unittest.main()
