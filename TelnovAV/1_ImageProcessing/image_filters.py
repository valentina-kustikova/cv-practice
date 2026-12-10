"""Восемь фильтров: все преобразования выполняются вручную на NumPy.

OpenCV читает и записывает изображения в main.py. Здесь не используются
готовые функции resize, cvtColor, Sobel, Canny, GaussianBlur и line.
Цветное изображение — ndarray формы (H, W, 3), порядок каналов BGR;
серое — (H, W). Индекс массива: image[y, x, канал], y растёт вниз.
"""

# Отложенное вычисление аннотаций типов (например, имени класса ImageFilter).
from __future__ import annotations

# ABC — основа абстрактного класса; abstractmethod помечает обязательный метод.
from abc import ABC, abstractmethod
import math  # Тригонометрия для определения направления царапин.
from typing import Type  # Аннотация: в словаре хранятся именно классы.

import numpy as np  # Массивы, поэлементная арифметика, индексация, случайные числа.

ImageArray = np.ndarray  # Псевдоним типа: изображение — обычный массив NumPy.


def _to_uint8(array: np.ndarray) -> np.ndarray:
    """Округляет интенсивности, ограничивает диапазон и возвращает uint8."""
    # uint8 хранит целые числа 0..255. Если преобразовать -1 или 260 напрямую,
    # произойдёт переполнение. Поэтому сначала округляем (rint), затем clip.
    # np.rint при точной половине округляет к ближайшему чётному числу.
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _gray_bgr(image: ImageArray) -> ImageArray:
    """Ручное преобразование BGR в монохромную яркость (формула BT.601)."""
    # float32 позволяет работать с дробными числами без переполнения uint8.
    image_float = image.astype(np.float32)
    # ... означает все строки и столбцы; последний индекс выбирает канал.
    blue = image_float[..., 0]
    green = image_float[..., 1]
    red = image_float[..., 2]
    # Взвешенное среднее: 0.114+0.587+0.299 = 1. Зелёный даёт наибольший
    # вклад в воспринимаемую яркость; нейтральные пиксели не меняются.
    gray = 0.114 * blue + 0.587 * green + 0.299 * red
    return _to_uint8(gray)  # Возвращаем H×W без третьей оси каналов.


def _elliptic_radius(height: int, width: int) -> np.ndarray:
    """Нормированное расстояние от центра эллипса для каждого пикселя."""
    # mgrid создаёт две матрицы координат размера H×W: строки y, столбцы x.
    yy, xx = np.mgrid[0:height, 0:width]
    # Координаты центра находятся посередине между крайними пикселями.
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    # Делим на полуоси, чтобы область оставалась овальной на любом формате.
    # max защищает от деления на ноль у изображения шириной/высотой 1.
    dx = (xx - cx) / max(width / 2.0, 1.0)
    dy = (yy - cy) / max(height / 2.0, 1.0)
    # r=0 в центре, r≈1 на серединах сторон, r≈sqrt(2) в углах.
    return np.sqrt(dx * dx + dy * dy)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    """Мягкий переход 0→1: f(t)=3t²-2t³, нулевые наклоны на концах."""
    t = np.clip(t, 0.0, 1.0)  # За пределами интервала эффект постоянен.
    return t * t * (3.0 - 2.0 * t)  # Производная 6t(1-t) равна 0 при t=0,1.


def _sobel(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Свёртка (корреляция) с ядрами Собеля по x и y вручную.

    Kx = [-1 0 1; -2 0 2; -1 0 1], Ky = [-1 -2 -1; 0 0 0; 1 2 1].
    Применяются к двумерной матрице одного канала; на выходе два массива H×W.
    """
    # Добавляем по строке и столбцу с каждой стороны, копируя крайние пиксели.
    # Поэтому можно вычислять градиент на границах без выхода за массив.
    p = np.pad(array.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
    # Срезы p[:-2, :-2], p[:-2, 2:] и т. д. — соседние матрицы H×W.
    # Каждая строка выражения — одна строка ядра. Нулевые веса опущены.
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    # У Собеля сумма положительных коэффициентов равна 4. Деление на 4
    # переводит отклик на резкую осевую ступень примерно в масштаб 0..255.
    return gx / 4.0, gy / 4.0


def _thin_edges(magnitude: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Подавление немаксимумов: оставляет узкую линию посередине границы."""
    # arctan2 учитывает знаки обеих компонент. Градусы по модулю 180:
    # направление и противоположное направление задают одну ось сравнения.
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    p = np.pad(magnitude, ((1, 1), (1, 1)), mode="edge")
    # 4 диапазона углов и пары соседей по направлению ГРАДИЕНТА,
    # то есть поперёк контура, где яркость меняется быстрее всего.
    directions = (
        ((angle < 22.5) | (angle >= 157.5), p[1:-1, :-2], p[1:-1, 2:]),
        ((angle >= 22.5) & (angle < 67.5), p[:-2, :-2], p[2:, 2:]),
        ((angle >= 67.5) & (angle < 112.5), p[:-2, 1:-1], p[2:, 1:-1]),
        ((angle >= 112.5) & (angle < 157.5), p[:-2, 2:], p[2:, :-2]),
    )
    result = np.zeros_like(magnitude)  # Всё, что не является максимумом, равно 0.
    for direction, before, after in directions:
        # При одинаковых соседних максимумах одно сравнение строгое:
        # это убирает двойную линию от типичной резкой ступени.
        keep = direction & (magnitude > before) & (magnitude >= after)
        result[keep] = magnitude[keep]  # Булева маска выбирает нужные элементы.
    return result


def _blur_5(array: np.ndarray) -> np.ndarray:
    """Один шаг мягкого размытия ядром [1,4,6,4,1]/16 по двум осям.

    Двумерное ядро — внешнее произведение двух одномерных ядер. Разделение
    на горизонтальный и вертикальный проход требует 5+5, а не 25 слагаемых.
    """
    h, w = array.shape
    weights = (1, 4, 6, 4, 1)  # Биномиальные веса: сумма 16, центр весит больше.
    # Горизонтальная свёртка: по два дополнительных столбца с каждой стороны.
    padded = np.pad(array, ((0, 0), (2, 2)), mode="edge")
    horizontal = np.zeros((h, w), dtype=np.float32)
    for offset, weight in enumerate(weights):
        # Сдвигаем окно на offset, умножаем каждую матрицу на её вес.
        horizontal += weight * padded[:, offset:offset + w]
    horizontal /= 16.0  # Нормировка сохраняет постоянную яркость.
    # Вертикальная свёртка той же последовательностью весов по строкам.
    padded = np.pad(horizontal, ((2, 2), (0, 0)), mode="edge")
    vertical = np.zeros((h, w), dtype=np.float32)
    for offset, weight in enumerate(weights):
        vertical += weight * padded[offset:offset + h, :]
    return vertical / 16.0


class ImageFilter(ABC):
    """Общий интерфейс всех фильтров; инкапсулирует создание и проверку силы."""

    @abstractmethod
    def apply_filter(self, image: ImageArray) -> ImageArray:
        """Абстрактный метод: наследник обязан реализовать своё преобразование."""
        # У базового класса нет конкретного алгоритма. ABC не позволит
        # создать экземпляр ImageFilter или наследника без apply_filter.
        raise NotImplementedError

    @staticmethod
    def get_filter(name: str, **params: object) -> "ImageFilter":
        """Фабричный метод: имя + параметры → экземпляр нужного класса."""
        # staticmethod не принимает self: готовый объект для поиска не нужен.
        # **params собирает именованные аргументы (width=..., strength=...) в dict.
        try:
            filter_class = FILTER_REGISTRY[name.lower()]  # Регистр не важен.
        except KeyError as exc:
            # Если ключа нет, объясняем пользователю, какие фильтры существуют.
            available = ", ".join(sorted(FILTER_REGISTRY))
            raise ValueError(f"Неизвестный фильтр {name!r}. Доступны: {available}") from exc
        # ** распаковывает словарь обратно в именованные аргументы конструктора.
        return filter_class(**params)

    @staticmethod
    def validate_strength(strength: float) -> float:
        """Проверяет s∈[0,1], чтобы коэффициенты смешивания были корректны."""
        strength = float(strength)  # Приводим вход к одному числовому типу.
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Параметр strength должен быть в диапазоне от 0 до 1.")
        return strength  # Возвращаем проверенное значение для хранения в self.


class Resize(ImageFilter):
    """Изменение размера: ближайший сосед или билинейная интерполяция."""

    def __init__(self, width: int, height: int, interpolation: str = "bilinear") -> None:
        # __init__ вызывается при создании объекта. self — сам объект фильтра.
        if width <= 0 or height <= 0:
            raise ValueError("Ширина и высота должны быть положительными числами.")
        if interpolation not in {"nearest", "bilinear"}:
            raise ValueError("interpolation должен быть 'nearest' или 'bilinear'.")
        # Сохраняем параметры, чтобы apply_filter мог использовать их позже.
        self.width = int(width)
        self.height = int(height)
        self.interpolation = interpolation

    def apply_filter(self, image: ImageArray) -> ImageArray:
        """Для каждого нового пикселя находит соответствующую точку оригинала."""
        source_height, source_width = image.shape[:2]  # shape=(H,W,3) или (H,W).
        if self.interpolation == "nearest":
            # Обратное отображение: x_s=floor(x_d*W_s/W_d), аналогично по y.
            # arange создаёт массив, координаты результата 0,...,W_d-1 или H_d-1.
            # astype(int) отбрасывает дробную часть (для x,y>=0 это floor).
            x_indices = np.minimum(
                (np.arange(self.width) * source_width / self.width).astype(int),
                source_width - 1,  # Защита от индекса за последним пикселем.
            )
            y_indices = np.minimum(
                (np.arange(self.height) * source_height / self.height).astype(int),
                source_height - 1,
            )
            # [:,None] превращает y в столбец (H_d,1), [None,:] — x в строку
            # (1,W_d). NumPy распространяет их на всю сетку H_d×W_d.
            # copy() гарантирует отдельный массив.
            return image[y_indices[:, None], x_indices[None, :]].copy()

        # Билинейная интерполяция: учитываем положения центров пикселей.
        # +0.5 и -0.5 переводят координаты из сетки результата в сетку источника.
        x = (np.arange(self.width) + 0.5) * source_width / self.width - 0.5
        y = (np.arange(self.height) + 0.5) * source_height / self.height - 0.5
        x = np.clip(x, 0, source_width - 1)  # За границей повторяем край.
        y = np.clip(y, 0, source_height - 1)

        # Целая часть — левый/верхний сосед, +1 — правый/нижний.
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x1 = np.minimum(x0 + 1, source_width - 1)
        y1 = np.minimum(y0 + 1, source_height - 1)
        # Дробные части — веса от 0 до 1: чем ближе точка к соседу, тем выше вес.
        wx = x - x0
        wy = y - y0

        # Четыре массива цветов соседних пикселей для ВСЕЙ сетки результата.
        # float32 нужен для взвешенной суммы без потери дробной части.
        top_left = image[y0[:, None], x0[None, :]].astype(np.float32)
        top_right = image[y0[:, None], x1[None, :]].astype(np.float32)
        bottom_left = image[y1[:, None], x0[None, :]].astype(np.float32)
        bottom_right = image[y1[:, None], x1[None, :]].astype(np.float32)

        # Подготавливаем формы весов: для BGR добавляем единичную ось каналов,
        # чтобы один вес применялся к B, G, R; для серого ось не нужна.
        if image.ndim == 3:
            wx = wx[None, :, None]
            wy = wy[:, None, None]
        else:
            wx = wx[None, :]
            wy = wy[:, None]

        # Сначала линейно интерполируем по x на верхней и нижней строках.
        top = top_left * (1.0 - wx) + top_right * wx
        bottom = bottom_left * (1.0 - wx) + bottom_right * wx
        # Затем интерполируем между строками по y; сумма всех 4 весов равна 1.
        return _to_uint8(top * (1.0 - wy) + bottom * wy)


class RGB2GrayScale(ImageFilter):
    """Перевод цветного BGR-изображения в оттенки серого."""

    def apply_filter(self, image: ImageArray) -> ImageArray:
        # Вызываем общий метод яркости: он также нужен в FadeColor, InfraredFilm и Neon.
        return _gray_bgr(image)


class Antique(ImageFilter):
    """Сепия и плавная тёмная виньетка."""

    def __init__(self, strength: float = 0.8, vignette: float = 0.68) -> None:
        # strength — доля всего эффекта; vignette — максимальное затемнение
        # сепии на краях (0 — нет виньетки, 1 — края преобразования чёрные).
        self.strength = self.validate_strength(strength)
        self.vignette = self.validate_strength(vignette)

    def apply_filter(self, image: ImageArray) -> ImageArray:
        src = image.astype(np.float32)
        blue, green, red = src[..., 0], src[..., 1], src[..., 2]

        # Матричное преобразование сепии в порядке RGB:
        # [Rs]   [0.393 0.769 0.189] [R]
        # [Gs] = [0.349 0.686 0.168] [G]
        # [Bs]   [0.272 0.534 0.131] [B]
        # np.stack собирает три матрицы H×W в H×W×3 именно в порядке BGR.
        sepia = np.stack(
            (
                0.272 * red + 0.534 * green + 0.131 * blue,
                0.349 * red + 0.686 * green + 0.168 * blue,
                0.393 * red + 0.769 * green + 0.189 * blue,
            ),
            axis=-1,
        )
        # Сепия может быть ярче 255. Ограничиваем ДО виньетки, чтобы светлые
        # пиксели в углах тоже действительно затемнялись, а не пересвечивались.
        sepia = np.clip(sepia, 0.0, 255.0)

        height, width = image.shape[:2]
        radius = _elliptic_radius(height, width)
        # Внутри r<=0.32 виньетки нет. На r≈1 достигаем максимального
        # затемнения. Кубический smoothstep даёт плавный переход без каймы.
        t = (radius - 0.32) / (1.0 - 0.32)
        vignette_mask = 1.0 - self.vignette * _smoothstep(t)
        # [...,None] делает маску H×W×1: одинаковое ослабление трёх каналов,
        # поэтому виньетка меняет яркость, а не цвет сепии.
        sepia *= vignette_mask[..., None]

        # Линейная интерполяция исходника и обработанного кадра: при s=0
        # исходное изображение, при s=1 полная сепия с виньеткой.
        result = src * (1.0 - self.strength) + sepia * self.strength
        return _to_uint8(result)


class FadeColor(ImageFilter):
    """Выцветание: уменьшение насыщенности и контраста, поднятие теней."""

    def __init__(self, strength: float = 0.6) -> None:
        self.strength = self.validate_strength(strength)

    def apply_filter(self, image: ImageArray) -> ImageArray:
        src = image.astype(np.float32)
        # Яркость H×W превращаем в H×W×1: NumPy одинаково смешает её с B,G,R.
        gray = _gray_bgr(image).astype(np.float32)[..., None]
        # D = 0.82I+0.18Y. Приближение каналов к общей яркости уменьшает
        # разность между ними, то есть насыщенность цвета.
        desaturated = 0.82 * src + 0.18 * gray
        # F = 0.72D+0.28·235. Контраст уменьшается в 0.72 раза,
        # а нижний уровень яркости повышается примерно на 66.
        faded = 0.72 * desaturated + 0.28 * 235.0
        result = src * (1.0 - self.strength) + faded * self.strength
        return _to_uint8(result)


class InfraredFilm(ImageFilter):
    """Имитация цветной ИК-плёнки: розово-красная листва и холодный фон.

    Реальный ближний ИК-спектр отсутствует в обычном RGB-фото. Поэтому мы
    создаём художественное приближение эффекта типа Aerochrome, а не
    измеряем ИК-отражение. Зеленоватые области — лишь оценка растительности.
    """

    def __init__(self, strength: float = 0.8) -> None:
        self.strength = self.validate_strength(strength)

    def apply_filter(self, image: ImageArray) -> ImageArray:
        src = image.astype(np.float32)
        blue, green, red = src[..., 0], src[..., 1], src[..., 2]

        # Показатель зелёного избытка: у зелёной листвы G обычно больше R и B.
        # max(G, 25) нормирует разность и защищает тёмные области от деления
        # на ноль. Отрицательные значения обозначают отсутствие доминирования G.
        green_excess = (green - np.maximum(red, blue)) / np.maximum(green, 25.0)
        # Плавная маска листвы: при избытке <=0.03 маска 0, >=0.28 — 1.
        # Промежуточные значения дают мягкий переход, а не резкую замену цвета.
        foliage = _smoothstep((green_excess - 0.03) / (0.28 - 0.03))

        # ИК-листва на цветной ИК-плёнке обычно выглядит светло-красной/розовой.
        # L — оценка её яркости по видимому зелёному каналу, не измерение ИК.
        luminance = np.clip(1.30 * green + 35.0, 0.0, 255.0)
        # BGR: доминирует красный, синий даёт розовый оттенок,
        # зелёный слабее; исходная детализация сохраняется через L.
        pink = np.stack((0.76 * luminance, 0.25 * luminance, luminance), axis=-1)

        # Для остальных областей формируем холодную плёночную палитру.
        # Оценка неба — доминирование синего над красным и зелёным
        # (бирюзовое небо тоже учитывается за счёт сравнения B и G с R).
        sky_excess = (0.65 * blue + 0.35 * green - red) / np.maximum(
            np.maximum(blue, green), 25.0
        )
        sky = _smoothstep((sky_excess - 0.05) / 0.40) * (1.0 - foliage)
        # Сохраняем яркость и часть исходного цвета у объектов, не похожих на листву.
        gray = _gray_bgr(image).astype(np.float32)[..., None]
        base = 0.82 * src + 0.18 * gray
        # Небо темнее и холоднее; единичная ось распространяет маску на 3 канала.
        cold = np.stack((0.82 * blue, 0.65 * green, 0.45 * red), axis=-1)
        base = base * (1.0 - sky[..., None]) + cold * sky[..., None]

        # Смешиваем два варианта по маске растительности: растительность
        # приобретает ИК-цвет, прочие области не окрашиваются целиком в красный.
        film = base * (1.0 - foliage[..., None]) + pink * foliage[..., None]
        # Общая сила эффекта регулирует смешивание с исходным кадром.
        result = src * (1.0 - self.strength) + film * self.strength
        return _to_uint8(result)


class Matte(ImageFilter):
    """Наложение белой овальной рамки с плавными краями."""

    def __init__(self, strength: float = 1.0, softness: float = 0.28) -> None:
        self.strength = self.validate_strength(strength)
        # softness (q) — относительная ширина перехода, строго больше нуля.
        # В противном случае возникло бы деление на 0 при расчёте alpha.
        if not 0.01 <= softness < 1.0:
            raise ValueError("softness должен быть в диапазоне от 0.01 до значения меньше 1.")
        self.softness = float(softness)

    def apply_filter(self, image: ImageArray) -> ImageArray:
        height, width = image.shape[:2]
        radius = _elliptic_radius(height, width)
        # Внутри малого эллипса r<=1-q пиксель не меняется.
        # При 1-q<r<1 коэффициент линейно растёт до 1; при r>=1 он равен 1.
        inner_radius = 1.0 - self.softness
        # alpha - коэффициент смешивания с белым цветом.
        alpha = np.clip((radius - inner_radius) / self.softness, 0.0, 1.0)
        # Ограничиваем белизну параметром strength и готовим ось каналов.
        alpha = (alpha * self.strength)[..., None]
        src = image.astype(np.float32)
        # I'=I(1-alpha)+255alpha. В отличие от Antique, края БЕЛЫЕ,
        # а не чёрные: здесь добавляется белый цвет, а не умножение на маску.
        result = src * (1.0 - alpha) + 255.0 * alpha
        return _to_uint8(result)


class ScratchesAndNoise(ImageFilter):
    """Зернистость и малозаметные тёмные потёртости без ярких белых линий."""

    def __init__(
        self,
        noise_strength: float = 12.0,
        scratch_count: int = 40,
        seed: int = 42,
    ) -> None:
        # sigma — стандартное отклонение, неотрицательное конечное число.
        if not math.isfinite(noise_strength) or noise_strength < 0:
            raise ValueError("noise_strength должен быть конечным неотрицательным числом.")
        if scratch_count < 0:
            raise ValueError("scratch_count не может быть отрицательным.")
        if seed < 0:
            raise ValueError("seed не может быть отрицательным.")
        self.noise_strength = float(noise_strength)
        self.scratch_count = int(scratch_count)
        self.seed = int(seed)

    def apply_filter(self, image: ImageArray) -> ImageArray:
        # Один генератор создаёт и шум, и царапины; seed делает результат
        # воспроизводимым (одинаковая последовательность при повторном запуске).
        rng = np.random.default_rng(self.seed)
        height, width = image.shape[:2]
        # Гауссов шум epsilon ~ N(0,sigma²). Одна матрица H×W, а не H×W×3:
        # одинаковый шум B,G,R создаёт монохромное плёночное зерно.
        noise = rng.normal(loc=0.0, scale=self.noise_strength, size=(height, width))
        # Сохраняем дробные значения до окончания обработки, ограничивая
        # шумовой кадр, чтобы дальнейшее затемнение не повышало интенсивность.
        result = np.clip(image.astype(np.float32) + noise[..., None], 0.0, 255.0)

        # Короткие тонкие царапины зависят от размера изображения, а не имеют
        # фиксированную длину в пикселях. max защищает даже очень маленькие фото.
        min_dimension = max(1, min(height, width))
        min_length = max(2, int(min_dimension * 0.035))
        max_length = max(min_length + 1, int(min_dimension * 0.20))

        for _ in range(self.scratch_count):  # _ означает, что номер не используется.
            # Случайная начальная точка на изображении; integers исключает верхнюю границу.
            x0 = int(rng.integers(0, width))
            y0 = int(rng.integers(0, height))
            length = int(rng.integers(min_length, max_length))
            # Малый угол к вертикали. sin задаёт отклонение по x, cos — по y.
            angle = float(rng.uniform(-0.24, 0.24))
            dx = int(round(math.sin(angle) * length))
            dy = int(round(math.cos(angle) * length))
            # Разбиваем отрезок и идём с шагом не более одного пикселя по каждой оси.
            steps = max(abs(dx), abs(dy), 1) + 1
            xs = np.rint(np.linspace(x0, x0 + dx, steps)).astype(int)
            ys = np.rint(np.linspace(y0, y0 + dy, steps)).astype(int)
            # u показывает долю пройденной длины: 0 в начале, 1 в конце.
            u = np.linspace(0.0, 1.0, steps)
            # Полупрозрачное затемнение с плавными концами: sin(pi*u) равно 0
            # на концах и 1 в середине. Никогда не рисуем белый/чёрный цвет
            # напрямую: меняется только локальная исходная яркость.
            opacity = rng.uniform(0.12, 0.28) * np.sin(np.pi * u)
            # Некоторые пиксели пропускаем, чтобы потёртость была прерывистой.
            opacity *= (rng.random(steps) > 0.15)
            # Убираем точки, вышедшие за рамку, вместе с соответствующими весами.
            valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            xs, ys, opacity = xs[valid], ys[valid], opacity[valid]
            # I'=I(1-alpha): затемнение не более 28% за одну царапину.
            result[ys, xs] *= (1.0 - opacity[:, None])

        return _to_uint8(result)


class Neon(ImageFilter):
    """Тонкая светящаяся линия, мягкий широкий ореол и тёмный фон."""

    COLORS = {
        # Порядок BGR. Например, cyan = яркие синий и зелёный, слабый красный.
        "cyan": (255, 235, 25),
        "magenta": (245, 35, 255),
        "green": (65, 255, 35),
    }

    def __init__(self, strength: float = 0.9, color: str = "cyan") -> None:
        self.strength = self.validate_strength(strength)
        if color not in self.COLORS:
            raise ValueError(f"Неизвестный цвет неона: {color}. Доступны: {', '.join(self.COLORS)}")
        self.color = color

    def apply_filter(self, image: ImageArray) -> ImageArray:
        src = image.astype(np.float32)
        gray = _gray_bgr(image).astype(np.float32)

        # 1. Находим градиент яркости. В однородных областях gx=gy=0,
        # на границах интенсивность меняется и модуль градиента большой.
        gx, gy = _sobel(gray)
        magnitude = np.hypot(gx, gy)  # sqrt(gx²+gy²), поэлементно.
        # Цветная граница может иметь одинаковую серую яркость (например,
        # красный и тёмно-зелёный). Проверяем также каждый канал.
        for channel in range(3):
            cx, cy = _sobel(src[..., channel])
            cm = 0.75 * np.hypot(cx, cy)
            # Если взвешенный цветовой градиент сильнее, используем его
            # направление и модуль. 0.75 отдаёт предпочтение яркостным границам.
            stronger = cm > magnitude
            gx = np.where(stronger, cx * 0.75, gx)
            gy = np.where(stronger, cy * 0.75, gy)
            magnitude = np.maximum(magnitude, cm)

        # 2. Убираем широкие/двойные отклики: оставляем локальные максимумы.
        thin = _thin_edges(magnitude, gx, gy)
        # 3. Низкий адаптивный порог.
        # Исключаем отклики <=4: это минимальный порог подавления мелких изменений.
        candidates = thin[thin > 4.0]
        if candidates.size:
            # P85 задаёт характерный уровень сильных контуров для нормировки,
            # а медиана ВСЕХ модулей градиента оценивает типичный фон/текстуру.
            reference = float(np.percentile(candidates, 85))
            background = float(np.median(magnitude))
            # На гладком рисунке median≈0, порог 4. На текстурном фото
            # он растёт (5*median), но ограничен 22% P85, чтобы не исчезли
            # слабые границы рядом с очень контрастными объектами.
            threshold = max(4.0, min(0.22 * reference, 5.0 * background))
            # Нормируем только превышение над порогом. max(...,10)
            # предохраняет от деления на ноль и усиления ничтожного контраста.
            edges = np.clip((thin - threshold) / max(reference - threshold, 10.0), 0.0, 1.0)
            # Степень 0.4 (<1) сильнее подчёркивает слабые отклики, чем sqrt:
            # при нормированном значении 0.05 получаем ~0.302 вместо 0.224.
            # Поэтому тонкие замкнутые контуры крон остаются заметны.
            edges = edges ** 0.4
        else:
            # Для однотонного изображения нет контуров и нет деления на ноль.
            edges = np.zeros_like(thin)

        # 4. Ближний ореол — 2 прохода мягкого размытия. Дальний ореол
        # шире: ещё несколько проходов, число зависит от размера картинки.
        near = _blur_5(_blur_5(edges))
        far = near.copy()
        passes = max(4, min(18, int(min(gray.shape) / 65)))
        for _ in range(passes):
            far = _blur_5(far)

        # 5. Цвет и свечение. BGR-вектор формы (3,) автоматически
        # распространяется на всю H×W×3 матрицу через broadcasting.
        # np.asarray - создаёт массив.
        color = np.asarray(self.COLORS[self.color], dtype=np.float32)
        # Сердцевина горячее и светлее ореола: смесь насыщенного цвета с белым.
        core_color = 0.55 * color + 0.45 * 255.0
        # Амплитуда ореола зависит от локальной линии, а не общего max кадра.
        # Это предотвращает глобальное пересвечивание случайных слабых границ.
        glow = np.clip(1.9 * near + 2.6 * far, 0.0, 1.0)
        # Фон сохраняет лишь немного исходника и яркости (детали ещё видны).
        dark_base = 0.065 * src + 0.035 * gray[..., None]
        halo = 0.90 * glow[..., None] * color
        core = 0.95 * edges[..., None] * core_color
        # Сложение света: фон + ореол + яркая сердцевина линии.
        neon = np.clip(dark_base + halo + core, 0.0, 255.0)
        result = src * (1.0 - self.strength) + neon * self.strength
        return _to_uint8(result)


# Реестр классов для фабричного метода get_filter. Ключ — аргумент CLI,
# значение — класс, а не экземпляр: его конструктор вызывается позже.
FILTER_REGISTRY: dict[str, Type[ImageFilter]] = {
    "resize": Resize,
    "grayscale": RGB2GrayScale,
    "antique": Antique,
    "fade": FadeColor,
    "film": InfraredFilm,
    "matte": Matte,
    "scratches": ScratchesAndNoise,
    "neon": Neon,
}
