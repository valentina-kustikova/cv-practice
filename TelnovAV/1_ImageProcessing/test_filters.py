"""Проверки фильтров и всей CLI-цепочки. Запуск: python -m unittest -v."""

# unittest — стандартная библиотека автоматических тестов.
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import io
from contextlib import redirect_stderr, redirect_stdout

import cv2
import numpy as np

from image_filters import ImageFilter, _to_uint8
from main import main, read_image, cli_argument_parser


class FilterTests(unittest.TestCase):
    """Проверяет форму, тип, математику и характер эффекта."""

    def setUp(self):
        # setUp вызывается перед каждым тестом: создаём независимый BGR-массив.
        y, x = np.mgrid[0:12, 0:16]
        self.image = np.stack(
            ((x * 13) % 256, (y * 19) % 256, ((x + y) * 11) % 256), axis=-1
        ).astype(np.uint8)

    def test_uint8_clipping(self):
        # Ограничение, а не переполнение при выходе значений за 0..255.
        np.testing.assert_array_equal(_to_uint8(np.array([-3, 12.7, 300])), [0, 13, 255])

    def test_resize_shape(self):
        # Оба метода должны возвращать данные корректного размера и типа.
        for method in ("nearest", "bilinear"):
            with self.subTest(method=method):
                result = ImageFilter.get_filter(
                    "resize", width=8, height=6, interpolation=method
                ).apply_filter(self.image)
                self.assertEqual(result.shape, (6, 8, 3))
                self.assertEqual(result.dtype, np.uint8)

    def test_bilinear_center(self):
        # В центре матрицы 2×2 четыре веса равны 0.25: среднее = 60.
        img = np.array([[0, 40], [80, 120]], dtype=np.uint8)
        result = ImageFilter.get_filter("resize", width=1, height=1).apply_filter(img)
        self.assertEqual(int(result[0, 0]), 60)

    def test_grayscale_formula(self):
        # Синий, зелёный и красный в порядке BGR должны давать 29, 150 и 76.
        img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
        result = ImageFilter.get_filter("grayscale").apply_filter(img)
        np.testing.assert_array_equal(result, [[29, 150, 76]])
        self.assertEqual(result.dtype, np.uint8)

    def test_grayscale_shape(self):
        result = ImageFilter.get_filter("grayscale").apply_filter(self.image)
        self.assertEqual(result.shape, (12, 16))

    def test_antique_dark_vignette(self):
        # На однотонном поле центр ярче угла; vignette=0 оставляет однородную сепию.
        img = np.full((101, 101, 3), 150, dtype=np.uint8)
        full = ImageFilter.get_filter("antique", strength=1).apply_filter(img)
        plain = ImageFilter.get_filter("antique", strength=1, vignette=0).apply_filter(img)
        np.testing.assert_array_equal(full[50, 50], plain[50, 50])
        self.assertTrue(np.all(full[0, 0] < 0.5 * full[50, 50]))
        np.testing.assert_array_equal(plain[0, 0], plain[50, 50])
        # Чистый красный: проверяем, что коэффициенты сепии не перепутаны.
        red = np.array([[[0, 0, 255]]], dtype=np.uint8)
        sepia = ImageFilter.get_filter("antique", strength=1, vignette=0).apply_filter(red)
        np.testing.assert_array_equal(sepia, [[[69, 89, 100]]])

    def test_film_foliage_and_sky(self):
        # Зелёный пиксель → розовый; голубой → более тёмный синий.
        img = np.array([[[40, 160, 45], [220, 150, 55], [120, 120, 120]]], dtype=np.uint8)
        res = ImageFilter.get_filter("film", strength=1).apply_filter(img)
        b, g, r = map(int, res[0, 0])
        self.assertGreater(r, b)
        self.assertGreater(b, g)
        self.assertGreater(r, 160)
        self.assertGreater(int(res[0, 1, 0]), int(res[0, 1, 2]))
        self.assertLess(float(res[0, 1].mean()), float(img[0, 1].mean()))
        np.testing.assert_array_equal(res[0, 2], img[0, 2])

    def test_matte_white_edges(self):
        # Овальная рамка делает угол белым, а центр остаётся исходным.
        img = np.full((101, 101, 3), 70, dtype=np.uint8)
        res = ImageFilter.get_filter("matte", strength=1).apply_filter(img)
        np.testing.assert_array_equal(res[50, 50], [70, 70, 70])
        np.testing.assert_array_equal(res[0, 0], [255, 255, 255])

    def test_scratches_only_darken(self):
        # При том же seed шум одинаков. Отличие вызвано только царапинами:
        # они не повышают ни одну интенсивность и действительно присутствуют.
        img = np.full((160, 160, 3), 150, dtype=np.uint8)
        grain = ImageFilter.get_filter("scratches", scratch_count=0, seed=7).apply_filter(img)
        scratch = ImageFilter.get_filter("scratches", scratch_count=40, seed=7).apply_filter(img)
        self.assertTrue(np.all(scratch <= grain))
        self.assertTrue(np.any(scratch < grain))
        again = ImageFilter.get_filter("scratches", scratch_count=40, seed=7).apply_filter(img)
        np.testing.assert_array_equal(scratch, again)

    def test_neon_edge_and_halo(self):
        # Резкий чёрно-белый переход: яркая линия посередине и видимый ореол.
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[:, 32:] = 200
        res = ImageFilter.get_filter("neon", strength=1, color="cyan").apply_filter(img)
        self.assertGreater(int(res[32, 31:33, 0].max()), 200)
        self.assertGreater(int(res[32, 28, 0]), int(res[32, 5, 0]))
        self.assertGreater(int(res[32, 31, 0]), int(res[32, 31, 2]))
        # На однотонной области контуров нет: результат — тёмный фон.
        flat = np.full((32, 32, 3), 100, dtype=np.uint8)
        flat_result = ImageFilter.get_filter("neon", strength=1).apply_filter(flat)
        np.testing.assert_array_equal(flat_result, np.full_like(flat, 10))

    def test_neon_weak_color_circle(self):
        # Регрессия: круг почти того же цвета, что фон, и рядом сильная граница.
        # Это моделирует листья на траве исходного пейзажа: G одинаковый,
        # B и R отличаются только на 15. Старый порог стирал слабую окружность.
        y, x = np.mgrid[0:120, 0:160]
        img = np.full((120, 160, 3), (70, 135, 60), dtype=np.uint8)
        img[:25] = (235, 235, 235)  # Сильная граница повышает P85.
        img[(x - 80) ** 2 + (y - 78) ** 2 <= 24 ** 2] = (55, 135, 45)
        res = ImageFilter.get_filter("neon", strength=1, color="cyan").apply_filter(img)
        # Проверяем четыре точки окружности: светится верх, низ, лево, право.
        # Небольшое окно 3×3 учитывает округление положения тонкого контура.
        for cy, cx in ((54, 80), (102, 80), (78, 56), (78, 104)):
            with self.subTest(point=(cy, cx)):
                self.assertGreater(int(res[cy-1:cy+2, cx-1:cx+2, 0].max()), 65)
        # Внутри круга далеко от границы остаётся тёмный фон.
        self.assertLess(int(res[78, 80, 0]), 20)

    def test_strength_zero_and_input_unchanged(self):
        # s=0 отключает эффект у всех фильтров с параметром strength.
        copy = self.image.copy()
        for name in ("antique", "fade", "film", "matte", "neon"):
            with self.subTest(name=name):
                res = ImageFilter.get_filter(name, strength=0).apply_filter(self.image)
                np.testing.assert_array_equal(res, copy)
        np.testing.assert_array_equal(self.image, copy)

    def test_all_color_filters_return_uint8(self):
        # Все цветные фильтры сохраняют форму и возвращают целые 0..255.
        for name in ("antique", "fade", "film", "matte", "scratches", "neon"):
            with self.subTest(name=name):
                result = ImageFilter.get_filter(name).apply_filter(self.image)
                self.assertEqual(result.shape, self.image.shape)
                self.assertEqual(result.dtype, np.uint8)
                # tiny image — также проверка корректной обработки границ.
                tiny = ImageFilter.get_filter(name).apply_filter(self.image[:1, :1])
                self.assertEqual(tiny.shape, (1, 1, 3))

    def test_bad_parameters(self):
        # assertRaises ожидает указанное исключение, а не успешную обработку.
        for name, params in (
            ("unknown", {}),
            ("resize", {"width": 0, "height": 1}),
            ("antique", {"vignette": 1.2}),
            ("film", {"strength": -1}),
            ("matte", {"softness": 0}),
            ("scratches", {"noise_strength": -1}),
            ("neon", {"color": "yellow"}),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ImageFilter.get_filter(name, **params)


class CLITests(unittest.TestCase):
    """Проверяет реальное чтение/сохранение через OpenCV и обработку ошибок."""

    def test_parse_and_run(self):
        # Временно создаём файл PNG, затем прогоняем main для всех 8 фильтров.
        # TemporaryDirectory удаляет только созданную тестом папку после теста.
        with TemporaryDirectory() as temp:
            base = Path(temp)
            input_path = base / "source.png"
            source = np.full((40, 60, 3), 100, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(input_path), source))
            np.testing.assert_array_equal(read_image(input_path), source)
            for name in ("resize", "grayscale", "antique", "fade", "film", "matte", "scratches", "neon"):
                with self.subTest(name=name):
                    output = base / "results" / (name + ".png")
                    args = ["--input", str(input_path), "--output", str(output), "--filter", name]
                    if name == "resize":
                        args += ["--width", "30", "--height", "20"]
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(main(args), 0)
                    self.assertTrue(output.is_file())
                    # IMREAD_UNCHANGED сохраняет двумерную форму серого результата.
                    saved = cv2.imread(str(output), cv2.IMREAD_UNCHANGED)
                    self.assertIsNotNone(saved)
                    expected = (20, 30, 3) if name == "resize" else ((40, 60) if name == "grayscale" else (40, 60, 3))
                    self.assertEqual(saved.shape, expected)

    def test_missing_input(self):
        with TemporaryDirectory() as temp:
            with redirect_stderr(io.StringIO()):
                code = main(["--input", str(Path(temp) / "missing.png"),
                             "--output", str(Path(temp) / "out.png"), "--filter", "film"])
            self.assertEqual(code, 1)

    def test_bad_cli(self):
        # Нет обязательных параметров: argparse завершает работу с кодом 2.
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            cli_argument_parser([])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()  # При прямом запуске обнаруживает и запускает test_*.
