from abc import ABC, abstractmethod
import numpy as np

def to_uint8(image):
    return np.clip(image, 0, 255).astype(np.uint8)

def to_gray(image):
    weights = np.array([0.114, 0.587, 0.299], dtype=np.float32)
    gray_image = image @ weights #(h, w, 3) @ (3,) -> (h, w)
    return gray_image

class ImageFilter(ABC):
    @staticmethod
    def get_filter(args):
        filters = {
            'resize': lambda: Resize(args.width, args.height, args.scale),
            'gray': lambda: RGB2GrayScale(),
            'antique': lambda: Antique(args.vignette),
            'fade': lambda: FadeColor(args.fade),
            'film': lambda: Film(args.grain, args.seed),
            'matte': lambda: Matte(args.radius, args.softness),
            'old': lambda: OldPhoto(args.intensity, args.scratches, args.seed),
            'neon': lambda: Neon(args.glow),
        }
        if args.filter not in filters:
            raise ValueError(f'Неизвестный фильтр: {args.filter}')
        return filters[args.filter]()

    @abstractmethod
    def apply_filter(self, image):
        pass

class RGB2GrayScale(ImageFilter):
    def apply_filter(self, image):
        return to_uint8(to_gray(image))

class Resize(ImageFilter):
    def __init__(self, width, height, scale):
            if scale is not None:
                if width is not None or height is not None:
                    raise ValueError("укажите либо --scale, либо --width и --height")
                if scale <= 0:
                    raise ValueError("scale должен быть положительным")
            else:
                if width is None or height is None:
                    raise ValueError("для фильтра resize нужно указать --scale или --width и --height")
                if width <= 0 or height <= 0:
                    raise ValueError("ширина и высота должны быть положительными")
            self.width = width
            self.height = height
            self.scale = scale

    def apply_filter(self, image):
        src_h, src_w = image.shape[:2]

        if self.scale is not None:
            dst_w = max(1, round(src_w * self.scale))
            dst_h = max(1, round(src_h * self.scale))
        else:
            dst_h, dst_w = self.height, self.width

        y = (np.arange(dst_h) * (src_h / dst_h)).astype(np.int32) #(dst_h, 1)
        x = (np.arange(dst_w) * (src_w / dst_w)).astype(np.int32) #(1, dst_w)

        y = np.clip(y, 0, src_h - 1)
        x = np.clip(x, 0, src_w - 1)

        return image[np.ix_(y, x)] #result[i, j] = image[y[i], x[j]]

class Antique(ImageFilter):
    SEPIA = np.array([[0.131, 0.534, 0.272],
                      [0.168, 0.686, 0.349],
                      [0.189, 0.769, 0.393]])

    def __init__(self, vignette=0.6):
        if not 0 <= vignette <= 1:
            raise ValueError('vignette should be from between 0 and 1')
        self.vignette = vignette

    def apply_filter(self, image):
        h, w = image.shape[:2]
        sepia = image @ self.SEPIA.T #(h, w, 3) @ (3, 3) -> (h, w, 3)

        y, x = np.ogrid[0:h, 0:w]
        cy, cx = h / 2, w / 2

        d = np.sqrt(((x + 0.5 - cx) / cx) ** 2 + ((y + 0.5 - cy) / cy) ** 2) / np.sqrt(2)

        t = np.clip((d - 0.3) / (1 - 0.3), 0, 1) #(h, w)
        shade = 1 - self.vignette * t #(h, w)

        return to_uint8(sepia * shade[:, :, None]) #(h, w, 3) * (h, w, 1)

class FadeColor(ImageFilter):
    def __init__(self, strength=0.5):
        if not 0 <= strength <= 1:
            raise ValueError('strength должен быть от 0 до 1')
        self.strength = strength

    def apply_filter(self, image):
        s = self.strength
        img = image.astype(np.float64)
        gray = to_gray(img)[:, :, None] 
        desaturated = img + s * (gray - img)
        low, high = 70 * s, 255 - 40 * s
        return to_uint8(low + desaturated * (high - low) / 255)

class Film(ImageFilter):
    def __init__(self, grain=12.0, seed=None):
            self.grain = grain
            self.seed = seed
    
    def apply_filter(self, image):
        img = image.astype(np.float32)
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        R = (b * 1.1) + 10
        G = (g * 1.2) + 15
        B = r * 0.9

        img = np.stack([B, G, R], axis=-1)

        if self.grain > 0:
            rng = np.random.default_rng(self.seed)
            noise = rng.normal(0.0, self.grain, img.shape)
            img = img + noise

        return to_uint8(img)

class Matte(ImageFilter):
    def __init__(self, radius=0.7, softness=0.3):
        if softness <= 0:
            raise ValueError('softness cant be <= 0')
        self.radius = radius
        self.softness = softness

    def apply_filter(self, image):
        h, w = image.shape[:2]
        cy, cx = h / 2, w / 2
        y, x = np.mgrid[0:h, 0:w] + 0.5
        d = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)  
        alpha = np.clip((d - self.radius) / self.softness, 0, 1)[:, :, None] 
        return to_uint8(image * (1 - alpha) + 255 * alpha)

class OldPhoto(ImageFilter):
    def __init__(self, intensity=0.1, scratches=30, seed=None):
        if intensity < 0 or scratches < 0:
            raise ValueError("intensity or scratches should be >0")
        self.intensity = intensity
        self.scratches = scratches
        self.seed = seed

    def apply_filter(self, image):
        rng = np.random.default_rng(self.seed)
        h, w = image.shape[:2]
        img = image.astype(np.float64)
        img += rng.normal(0, self.intensity * 255, (h, w, 1))
        thickness = max(1, w // 800)

        for _ in range(self.scratches):
            x0 = rng.integers(0, w)
            y0 = rng.integers(0, h)
            length = rng.integers(h // 5, h)
            angle = rng.uniform(0, 2 * np.pi)

            #светлая 70% или тёмная 30% царапина
            target = 255 if rng.random() < 0.7 else 0
            alpha = rng.uniform(0.1, 0.4)

            dx, dy = np.sin(angle), np.cos(angle)
            t = np.arange(length)

            for k in range(thickness):
                xs = np.rint(x0 + t * dx + k * dy).astype(int)
                ys = np.rint(y0 + t * dy - k * dx).astype(int)

                inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
                xs, ys = xs[inside], ys[inside]

                img[ys, xs] = img[ys, xs] * (1 - alpha) + target * alpha

        return to_uint8(img)

class Neon(ImageFilter):
    def __init__(self, glow = 1.5):
        self.color = np.array((255, 0, 255), dtype=np.float32)
        if (glow <= 0):
            raise ValueError("glow should be >0")
        self.glow = glow
        
    @staticmethod
    def _gaussian_kernel(k, sigma):
        r = k // 2
        x = np.arange(-r, r + 1, dtype=np.float32)
        kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
        kernel /= kernel.sum()
        return kernel

    @classmethod
    def _gaussian_blur(cls, arr, k, sigma):
        kernel = cls._gaussian_kernel(k, sigma)
        r = k // 2
        H, W = arr.shape

        padded_h = np.pad(arr, ((0, 0), (r, r)), mode='edge')
        tmp = np.zeros_like(arr, dtype=np.float32)
        for i in range(k):
            tmp += padded_h[:, i:i + W] * kernel[i]

        padded_v = np.pad(tmp, ((r, r), (0, 0)), mode='edge')
        result = np.zeros_like(arr, dtype=np.float32)
        for i in range(k):
            result += padded_v[i:i + H, :] * kernel[i]

        return result
        
    def apply_filter(self, image):
        gray = to_gray(image).astype(np.float32)
        
        Gx = np.zeros_like(gray)
        Gy = np.zeros_like(gray)
        Gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        Gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

        G = np.sqrt(Gx ** 2 + Gy ** 2)

        if G.max() > 0:
            G = G / G.max()
        G = G ** 0.9

        glow_narrow = self._gaussian_blur(G, k=5,  sigma=2.5)
        glow_medium = self._gaussian_blur(G, k=15, sigma=4.0)
        glow_wide   = self._gaussian_blur(G, k=41, sigma=11.0)

        WHITE = np.array((255, 255, 255), dtype=np.float32)

        core   = G[..., None] * WHITE * 1.2
        narrow = glow_narrow[..., None] * self.color * 0.8
        medium = glow_medium[..., None] * self.color * 0.4
        wide   = glow_wide[..., None] * self.color * 0.35

        neon = core + narrow + medium + wide

        result = image.astype(np.float32) + neon * self.glow

        return np.clip(result, 0, 255).astype(np.uint8)    