from abc import ABC, abstractmethod

import numpy as np


def center_distance(height, width):
    # Расстояние каждого пикселя до центра в долях полуосей
    x = np.arange(width)
    y = np.arange(height)
    dx = (x[None, :] - width / 2) / (width / 2)
    dy = (y[:, None] - height / 2) / (height / 2)
    return np.sqrt(dx ** 2 + dy ** 2)


def vignette(img, strength):
    # Затемнение краёв изображения
    height, width = img.shape[:2]
    d = center_distance(height, width)
    darken = np.clip(1 - strength * d ** 2, 0, 1)
    return img * darken[:, :, None]


def box_blur(channel):
    # Размытие усреднением по окну 3x3
    p = np.pad(channel, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9

def gaussian(channel, sigma):
    # Вес соседнего пикселя уменьшается с расстоянием до центра.
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-x ** 2 / (2 * sigma ** 2))
    weights /= weights.sum()

    # После первого прохода транспонируем массив, чтобы обработать вторую ось.
    for _ in range(2):
        rows = channel.shape[0]
        padded = np.pad(channel, ((radius, radius), (0, 0)), mode="edge")
        result = np.zeros_like(channel, dtype=np.float32)
        for i, weight in enumerate(weights):
            result += weight * padded[i:i + rows]
        channel = result.T
    return channel

def find_edges(gray):
    # оператор Собеля
    p = np.pad(gray, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - \
            (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - \
            (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])

    # Оставляем пик яркости градиента вдоль его основной оси.
    strength = np.hypot(gx, gy) / 4
    m = np.pad(strength, 1, mode="edge")
    peak_x = (strength > m[1:-1, :-2]) & (strength >= m[1:-1, 2:])
    peak_y = (strength > m[:-2, 1:-1]) & (strength >= m[2:, 1:-1])
    peaks = np.where(np.abs(gx) >= np.abs(gy), peak_x, peak_y)
    return peaks * np.clip((strength - 12) / 48, 0, 1)


class ImageFilter(ABC):
    # Базовый класс для всех фильтров

    @staticmethod
    def get_filter(name, param=None, softness=None, *, line_width=1.0, glow_strength=1.0):
        # Создаёт фильтр по его имени
        if name == "gray":
            return GrayScale()
        if name == "resize":
            return Resize(param)
        if name == "antique":
            return Antique(param)
        if name == "fade_color":
            return FadeColor(param)
        if name == "film_effect":
            return FilmEffect(param)
        if name == "matte":
            return Matte(param, softness)
        if name == "old_photo":
            return OldPhoto(param)
        if name == "neon":
            return Neon(line_width, glow_strength)

        raise ValueError(f"Неизвестный фильтр: {name}")

    @abstractmethod
    def apply_filter(self, image):
        # Применяет фильтр к изображению
        pass


class GrayScale(ImageFilter):
    # Перевод в оттенки серого

    def apply_filter(self, image):
        img = image.astype(np.float32)

        # каналы в порядке OpenCV: B, G, R
        b = img[:, :, 0]
        g = img[:, :, 1]
        r = img[:, :, 2]

        # яркость как взвешенная сумма каналов
        gray = 0.299 * r + 0.587 * g + 0.114 * b

        return np.clip(gray, 0, 255).astype(np.uint8)


class Resize(ImageFilter):
    # Изменение разрешения методом ближайшего соседа

    def __init__(self, scale=None):
        if scale is None:
            scale = 0.5
        if scale <= 0:
            raise ValueError("Масштаб должен быть больше 0")
        self.scale = scale

    def apply_filter(self, image):
        height, width = image.shape[:2]

        # размеры нового изображения
        new_height = int(height * self.scale)
        new_width = int(width * self.scale)

        # номера строк и столбцов исходного изображения для каждого нового пикселя
        rows = (np.arange(new_height) / self.scale).astype(int)
        cols = (np.arange(new_width) / self.scale).astype(int)

        rows = np.clip(rows, 0, height - 1)
        cols = np.clip(cols, 0, width - 1)

        # выбираем нужные строки, затем нужные столбцы
        return image[rows][:, cols]


class Antique(ImageFilter):
    # Эффект антиквариата (сепия)

    def __init__(self, param=None):
        if param is None:
            param = 1.0
        if not (0 <= param <= 1):
            raise ValueError("Параметр должен быть в диапазоне [0, 1]")
        self.param = param

    def apply_filter(self, image):
        img = image.astype(np.float32)

        b = img[:, :, 0]
        g = img[:, :, 1]
        r = img[:, :, 2]

        # каждый новый канал — взвешенная сумма всех трёх исходных
        new_r = 0.393 * r + 0.769 * g + 0.189 * b
        new_g = 0.349 * r + 0.686 * g + 0.168 * b
        new_b = 0.272 * r + 0.534 * g + 0.131 * b

        sepia = np.stack([new_b, new_g, new_r], axis=2)

        # смешиваем сепию с оригиналом
        result = (1 - self.param) * img + self.param * sepia

        # небольшое затемнение краёв
        result = vignette(result, 0.5)

        return np.clip(result, 0, 255).astype(np.uint8)


class FadeColor(ImageFilter):
    # Выцветание

    def __init__(self, param=None):
        if param is None:
            param = 0.5
        if not (0 <= param <= 1):
            raise ValueError("Параметр должен быть в диапазоне [0, 1]")
        self.param = param

    def apply_filter(self, image):
        img = image.astype(np.float32)

        # смешиваем изображение с белым цветом
        faded = img * (1 - self.param) + 255 * self.param

        return np.clip(faded, 0, 255).astype(np.uint8)


class FilmEffect(ImageFilter):
    # Имитация инфракрасной плёнки

    def __init__(self, param=None):
        if param is None:
            param = 1.0
        if not (0 <= param <= 1):
            raise ValueError("Параметр должен быть в диапазоне [0, 1]")
        self.param = param

    def apply_filter(self, image):
        img = image.astype(np.float32)

        b = img[:, :, 0]
        g = img[:, :, 1]
        r = img[:, :, 2]

        # меняем местами красный и зелёный каналы
        infrared = np.stack([b, r, g], axis=2)

        # смешиваем результат с оригиналом
        result = (1 - self.param) * img + self.param * infrared

        return np.clip(result, 0, 255).astype(np.uint8)


class Matte(ImageFilter):
    # Белая овальная рамка по краям

    def __init__(self, param=None, softness=None):
        if param is None:
            param = 0.9
        if softness is None:
            softness = 0.2
        if not (0.2 <= param <= 1.5):
            raise ValueError("Радиус должен быть в диапазоне [0.2, 1.5]")
        if not (0 < softness <= 1):
            raise ValueError("Мягкость края должна быть в диапазоне (0, 1]")
        self.radius = param
        self.softness = softness

    def apply_filter(self, image):
        img = image.astype(np.float32)
        height, width = img.shape[:2]

        # расстояние каждого пикселя до центра
        d = center_distance(height, width)

        # маска: 1 внутри радиуса, плавно до 0 на его границе
        mask = (self.radius - d) / self.softness
        mask = np.clip(mask, 0, 1)
        mask = mask[:, :, None]

        # смешиваем изображение с белым по маске
        result = img * mask + 255 * (1 - mask)

        return np.clip(result, 0, 255).astype(np.uint8)


class OldPhoto(ImageFilter):
    # Состаренная фотография

    def __init__(self, param=None):
        if param is None:
            param = 0.5
        if not (0 <= param <= 1):
            raise ValueError("Параметр должен быть в диапазоне [0, 1]")
        self.param = param

    def apply_filter(self, image):
        # пожелтение через сепию
        img = Antique(0.8).apply_filter(image).astype(np.float32)
        height, width = img.shape[:2]

        # дополнительное затемнение краёв
        img = vignette(img, 0.3)

        # зерно плёнки
        sigma = 30 * self.param
        noise = np.random.normal(0, sigma, (height, width, 1))
        img = img + noise

        # тонкие полупрозрачные царапины
        scratches = np.zeros((height, width), dtype=np.float32)
        for _ in range(int(20 * self.param)):
            x0 = np.random.randint(0, width)
            y0 = np.random.randint(0, height)
            length = np.random.randint(height // 20, height // 3)
            slope = np.random.uniform(-0.08, 0.08)
            strength = np.random.uniform(0.2, 0.45)

            rows = np.arange(y0, min(y0 + length, height))
            cols = (x0 + slope * (rows - y0)).astype(int)
            cols = np.clip(cols, 0, width - 1)
            scratches[rows, cols] = strength

        # размываем царапины и смешиваем со светлым цветом
        scratches = np.clip(box_blur(scratches) * 2, 0, 1)[:, :, None]
        img = img * (1 - scratches) + 220 * scratches

        # пыль: светлые и тёмные точки
        dust = int(600 * self.param)
        ys = np.random.randint(0, height, dust)
        xs = np.random.randint(0, width, dust)
        half = dust // 2
        img[ys[:half], xs[:half]] = 230
        img[ys[half:], xs[half:]] = 30

        return np.clip(img, 0, 255).astype(np.uint8)


class Neon(ImageFilter):
    # Неоновое свечение контуров

    # цвет свечения
    COLOR = np.array([255, 80, 225], dtype=np.float32)

    def __init__(self, line_width: float = 1.0, glow_strength: float = 1.0):
        self.line_width = float(line_width)
        self.glow_strength = float(glow_strength)
        if not np.isfinite(self.line_width) or self.line_width <= 0:
            raise ValueError("Толщина линии должна быть конечной и больше нуля")
        if not np.isfinite(self.glow_strength) or self.glow_strength < 0:
            raise ValueError("Сила свечения должна быть конечной и неотрицательной")

    def apply_filter(self, image):
        gray = GrayScale().apply_filter(image).astype(np.float32)
        edges = find_edges(gaussian(gray, 0.9))

        # Основная линия.
        sigma = np.clip(0.55 * self.line_width, 0.15, max(gray.shape))
        core = gaussian(edges, sigma)
        core = np.clip(core * max(1.0, 2.5 * sigma), 0, 1)

        # Ореол.
        halo = gaussian(edges, 2.0) + gaussian(edges, 8.0)
        light = np.clip(4 * halo.astype(np.float64) * self.glow_strength, 0, 1)
        background = image[..., :3].astype(np.float32) * 0.65
        colored = background + light[..., None] * self.COLOR
        result = image.copy()
        result[..., :3] = np.clip(colored + 235 * core[..., None], 0, 255).astype(np.uint8)
        return result
