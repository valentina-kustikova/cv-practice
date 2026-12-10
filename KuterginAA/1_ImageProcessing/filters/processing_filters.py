import math

import cv2
import numpy as np
from .base import ImageFilter


class ResizeFilter(ImageFilter):

    def __init__(self, target_width: int, target_height: int):
        self.target_width = int(target_width)
        self.target_height = int(target_height)

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        orig_height, orig_width = image.shape[:2]
        # Равномерные позиции строк
        row_indices = (
            np.linspace(0, orig_height - 1, self.target_height)
            .round()
            .astype(int)
        )
        # Равномерные позиции столбцов
        col_indices = (
            np.linspace(0, orig_width - 1, self.target_width)
            .round()
            .astype(int)
        )
        # Сетка строк и столбцов
        return image[np.ix_(row_indices, col_indices)]


class GrayScaleFilter(ImageFilter):

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        # Целая яркость от 0 до 255
        gray = np.clip(gray, 0, 255).astype(np.uint8)
        # Три одинаковых канала
        return np.dstack([gray, gray, gray])


class AntiqueFilter(ImageFilter):
    SEPIA_MATRIX = np.array(
        [[0.131, 0.543, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]]
    )

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        # Матричное смешивание каналов
        sepia_img = np.dot(image.astype(np.float32), self.SEPIA_MATRIX.T)

        h, w = image.shape[:2]
        # Столбец Y и строка X
        y_grid, x_grid = np.ogrid[:h, :w]
        cy, cx = h / 2, w / 2
        max_dist = np.sqrt(cx**2 + cy**2)
        dist = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)
        # Затемнение к краям
        vignette_mask = 1 - 0.5 * (dist / max_dist) ** 2

        # Одна маска для всех каналов
        out = sepia_img * vignette_mask[:, :, np.newaxis]
        return np.clip(out, 0, 255).astype(np.uint8)


class FadeColorFilter(ImageFilter):

    def __init__(self, factor: float = 0.5):
        self.factor = float(factor)

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        faded = image.astype(np.float32) * self.factor + 128 * (1 - self.factor)
        faded[:, :, 0] = faded[:, :, 0] * 0.9 + 25
        return np.clip(faded, 0, 255).astype(np.uint8)


class InfraredFilmFilter(ImageFilter):

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        b = image[:, :, 0].astype(np.float32)
        g = image[:, :, 1].astype(np.float32)
        r = image[:, :, 2].astype(np.float32)

        ir_r = np.clip(r * 1.5 + g * 0.5, 0, 255)
        ir_g = np.clip(g * 0.3 + b * 0.2, 0, 255)
        ir_b = np.clip(b * 0.5, 0, 255)

        # Собираем каналы BGR
        return np.dstack([ir_b, ir_g, ir_r]).astype(np.uint8)


class MatteFilter(ImageFilter):

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        cy, cx = h / 2.0, w / 2.0
        ry, rx = h / 2.0, w / 2.0

        y, x = np.ogrid[:h, :w]
        # Расстояние в долях полуосей
        ellipse_equation = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2

        out = image.copy()
        out[ellipse_equation > 1.0] = [255, 255, 255]
        return out


class OldPhoto(ImageFilter):
    def __init__(
        self,
        noise_amount: float = 0.06,
        scratch_count: int = 15,
        *,
        dust_count: int = 300,
        sepia: float = 0.8,
        vignette: float = 0.5,
        fold_count: int = 5,
        seed=None,
    ):
        self.noise_amount = float(noise_amount)
        self.scratch_count = int(scratch_count)
        self.dust_count = int(dust_count)
        self.sepia = float(sepia)
        self.vignette = float(vignette)
        self.fold_count = int(fold_count)
        self.rng = np.random.default_rng(seed)

    def _scratch_mask(self, h: int, w: int) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(self.scratch_count):
            # Длина относительно кадра
            length = max(2.0, min(h, w) * self.rng.uniform(0.09, 0.18))
            steps = max(4, int(np.ceil(length / 0.5)))
            # Накопление поворотов
            angles = self.rng.uniform(0, 2 * math.pi) + np.cumsum(
                self.rng.normal(0, 0.18, steps)
            )
            # Координаты из суммы шагов
            x = self.rng.uniform(0, w) + np.cumsum(0.5 * np.cos(angles))
            y = self.rng.uniform(0, h) + np.cumsum(0.5 * np.sin(angles))
            x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
            dx, dy = x - x0, y - y0
            # Плавные концы царапины
            opacity = self.rng.uniform(0.2, 0.45) * np.sqrt(
                np.sin(np.linspace(0, math.pi, steps))
            )

            # Дробные координаты распределяют яркость между соседними пикселями.
            for ox, oy, weight in (
                (0, 0, (1 - dx) * (1 - dy)),
                (1, 0, dx * (1 - dy)),
                (0, 1, (1 - dx) * dy),
                (1, 1, dx * dy),
            ):
                xi, yi = x0 + ox, y0 + oy
                valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                # Максимум в пересечениях
                np.maximum.at(mask, (yi[valid], xi[valid]), (opacity * weight)[valid])
        return mask

    def _dust_mask(self, h: int, w: int) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(self.dust_count):
            cy, cx = self.rng.integers(h), self.rng.integers(w)
            radius = self.rng.uniform(0.5, 2.5)
            reach = math.ceil(radius)
            top, bottom = max(0, cy - reach), min(h, cy + reach + 1)
            left, right = max(0, cx - reach), min(w, cx + reach + 1)
            y, x = np.ogrid[top - cy : bottom - cy, left - cx : right - cx]
            patch = mask[top:bottom, left:right]
            patch[x**2 + y**2 <= radius**2] = self.rng.uniform(0.4, 1.0)
        return mask

    def _paper_height(self, height: int, width: int) -> np.ndarray:
        # Масштаб по короткой стороне
        scale = min(height, width)
        relief = np.zeros((height, width), dtype=np.float32)
        radius = int(np.ceil(0.75 * scale))

        for _ in range(self.fold_count):
            cx = self.rng.integers(width)
            cy = self.rng.integers(height)
            # Обрезаем область по краям
            left, right = max(0, cx - radius), min(width, cx + radius + 1)
            top, bottom = max(0, cy - radius), min(height, cy + radius + 1)
            # Координаты от центра залома
            y, x = np.ogrid[top - cy : bottom - cy, left - cx : right - cx]
            x, y = x.astype(np.float32), y.astype(np.float32)
            # Срез общей карты высот
            patch = relief[top:bottom, left:right]

            # Выступ или впадина
            polarity = int(self.rng.choice([-1, 1]))
            # Круглое основание залома
            mound = np.maximum(1 - (x**2 + y**2) / (0.5 * scale) ** 2, 0)
            patch += polarity * 0.035 * scale * mound**3

            # Вокруг каждого залома сходятся сгибы разной длины и кривизны.
            rotation = self.rng.uniform(0, 2 * math.pi)
            # Три направления через 120°
            for direction in (0, 2 * math.pi / 3, 4 * math.pi / 3):
                angle = rotation + direction + self.rng.uniform(-0.5, 0.5)
                length = scale * self.rng.uniform(0.20, 0.58)
                fold_width = max(1.0, scale * self.rng.uniform(0.019, 0.042))
                bend = self.rng.uniform(-0.28, 0.28)
                depth = polarity * fold_width * self.rng.uniform(0.75, 1.25)

                cos_angle, sin_angle = math.cos(angle), math.sin(angle)
                # Проекция вдоль сгиба
                along = x * cos_angle + y * sin_angle
                # Доля пути вдоль сгиба
                progress = np.clip(along / length, 0, 1)
                # Поперечный отступ с изгибом
                across = -x * sin_angle + y * cos_angle - bend * length * progress**2
                behind_center = np.maximum(-along, 0) / fold_width
                # Затухание вдоль сгиба
                taper = (1 - progress**2) ** 2 * np.exp(-behind_center**2)
                # Сгиб сужается к концу
                distance = across / (fold_width * (1 - 0.55 * progress))
                # Высота убывает поперёк сгиба
                profile = np.exp(0.18 - np.hypot(distance, 0.18))
                # Складываем высоты сгибов
                patch += depth * taper * profile

        return relief

    def _apply_paper_folds(self, out: np.ndarray) -> np.ndarray:
        h, w = out.shape[:2]
        # Карта высот бумаги
        relief = self._paper_height(h, w)
        if max(h, w) < 32767:  # Ограничение размеров в cv2.remap.
            # Дробные координаты выборки
            x = np.arange(w, dtype=np.float32) + 0.22 * relief
            y = np.arange(h, dtype=np.float32)[:, None] + 0.12 * relief
            # Билинейная выборка, повтор краёв
            out = cv2.remap(out, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Освещение сверху слева по нормалям к поверхности.
        # Наклоны по X и Y
        dx = cv2.Sobel(relief, cv2.CV_32F, 1, 0, scale=0.125)
        dy = cv2.Sobel(relief, cv2.CV_32F, 0, 1, scale=0.125)
        # Поправка относительно плоской бумаги
        shade = 0.65 * ((1 + 0.8 * dx + 0.55 * dy) / np.sqrt(1 + dx**2 + dy**2) - 1)
        # Тени при отрицательной поправке
        out *= 1 + np.clip(shade, -0.32, 0)[..., None]
        # Блики приближают цвет к белому
        out += (1 - out) * np.clip(shade, 0, 0.20)[..., None]
        return out

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        if image.size == 0:
            return image.copy()
        if image.ndim == 2:
            # Копируем яркость в BGR
            image = np.repeat(image[..., None], 3, axis=2)
        out = image[..., :3].astype(np.float32) / 255.0
        h, w = out.shape[:2]

        sepia_matrix = AntiqueFilter.SEPIA_MATRIX.astype(np.float32)
        sepia = np.clip(out @ sepia_matrix.T, 0, 1)
        out = (1 - self.sepia) * out + self.sepia * sepia
        out = (out - 0.5) * 0.9 + 0.5

        y = (np.arange(h, dtype=np.float32) - (h - 1) / 2) / (h / 2)
        x = (np.arange(w, dtype=np.float32) - (w - 1) / 2) / (w / 2)
        # X — строка, Y — столбец
        distance_squared = (x[None, :] ** 2 + y[:, None] ** 2) / 2
        # Добавляем ось каналов
        out *= (1 - self.vignette * distance_squared)[..., None]

        if self.noise_amount > 0:
            grain = self.rng.normal(0, self.noise_amount, (h, w)).astype(np.float32)
            out += grain[..., None]
        if self.scratch_count > 0:
            scratch = self._scratch_mask(h, w)[..., None]
            out = out * (1 - scratch) + 0.95 * scratch
        if self.dust_count > 0:
            dust = self._dust_mask(h, w)[..., None]
            out = out * (1 - dust) + 0.08 * dust

        if self.fold_count > 0:
            out = self._apply_paper_folds(out)
        return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


class NeonFilter(ImageFilter):

    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        gray = GrayScaleFilter().apply_filter(image)[:, :, 0].astype(np.float32)
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        grad_x = cv2.filter2D(gray, -1, sobel_x)
        grad_y = cv2.filter2D(gray, -1, sobel_y)
        # Сила перепада яркости
        magnitude = np.hypot(grad_x, grad_y)
        magnitude = np.clip(magnitude, 0, 255).astype(np.uint8)
        neon_b = np.clip(magnitude * 1.5, 0, 255).astype(np.uint8)
        neon_g = np.clip(magnitude * 0.3, 0, 255).astype(np.uint8)
        neon_r = np.clip(magnitude * 1.2, 0, 255).astype(np.uint8)

        # Собираем каналы BGR
        return np.dstack([neon_b, neon_g, neon_r])