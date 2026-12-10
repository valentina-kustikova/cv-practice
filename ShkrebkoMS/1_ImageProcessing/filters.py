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


def thicken(channel):
    # Утолщение линий на 1 пиксель: каждый пиксель берёт максимум из окна 3x3
    p = np.pad(channel, 1, mode="edge")
    height, width = channel.shape
    result = channel.copy()
    for dy in range(3):
        for dx in range(3):
            result = np.maximum(result, p[dy:dy + height, dx:dx + width])
    return result


def box_blur_axis0(a, radius):
    # Усреднение по окну из (2r+1) строк через накопленные суммы
    k = 2 * radius + 1
    p = np.pad(a, ((radius, radius), (0, 0)), mode="edge")
    c = np.cumsum(p, axis=0, dtype=np.float64)
    c = np.concatenate([np.zeros((1, a.shape[1])), c])
    return ((c[k:] - c[:-k]) / k).astype(np.float32)


def blur(channel, radius):
    # Размытие с произвольным радиусом: окно (2r+1) раздельно по строкам и столбцам,
    # 3 прохода дают сглаживание, близкое к гауссову
    if radius == 0:
        return channel
    for _ in range(3):
        channel = box_blur_axis0(channel, radius)
        channel = box_blur_axis0(channel.T, radius).T
    return channel


class ImageFilter(ABC):
    # Базовый класс для всех фильтров

    @staticmethod
    def get_filter(name, param=None, softness=None, radius=None, threshold=None):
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
            return Neon(param, radius, threshold)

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

    # цвет свечения в порядке OpenCV: B, G, R (фиолетовый)
    COLOR = np.array([255, 80, 225], dtype=np.float32)

    def __init__(self, param=None, radius=None, threshold=None):
        if param is None:
            param = 2.0
        if radius is None:
            radius = 4
        if threshold is None:
            threshold = 25
        if not (0 < param <= 10):
            raise ValueError("Сила свечения должна быть в диапазоне (0, 10]")
        if radius != int(radius) or not (0 <= radius <= 50):
            raise ValueError("Радиус должен быть целым числом от 0 до 50")
        if not (0 <= threshold <= 255):
            raise ValueError("Порог должен быть в диапазоне [0, 255]")
        self.glow = param
        self.radius = int(radius)
        self.threshold = threshold

    def apply_filter(self, image):
        img = image.astype(np.float32)

        # яркость
        gray = GrayScale().apply_filter(image).astype(np.float32)

        # оператор Собеля
        p = np.pad(gray, 1, mode="edge")
        gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - \
             (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
        gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - \
             (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])

        # сила границы в шкале 0..255 (максимум Собеля 4 * 255)
        magnitude = np.sqrt(gx ** 2 + gy ** 2) / 4

        # порог: слабые границы (текстура, шум) отбрасываем
        edges = np.clip(magnitude / 255, 0, 1)
        edges[magnitude <= self.threshold] = 0

        # линия контура + свечение вокруг неё (размытая карта границ)
        light = 10.0 * edges + self.glow * blur(edges, self.radius)
        light = np.clip(light, 0, 1)

        # добавляем цвет свечения к изображению
        result = img + light[:, :, None] * self.COLOR[None, None, :]

        return np.clip(result, 0, 255).astype(np.uint8)
