from abc import ABC, abstractmethod

import numpy as np


class ImageFilter(ABC):
    @abstractmethod
    def apply_filter(self, image):
        pass

class ResizeFilter(ImageFilter):
    def __init__(self, width = 600, height = 800):
        self.width = width
        self.height = height
        
    def apply_filter(self, image):
        h, w = image.shape[:2]
        x_ratio = w / self.width
        y_ratio = h / self.height
        
        x_idx = (np.arange(self.width) * x_ratio).astype(int)
        y_idx = (np.arange(self.height) * y_ratio).astype(int)
        
        return image[np.ix_(y_idx, x_idx)]
        
class GrayscaleFilter(ImageFilter):
    def apply_filter(self, image):
        b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        return (0.114 * b + 0.587 * g + 0.229 * r).astype(np.uint8)
    
class AntiqueFilter(ImageFilter):
    def apply_filter(self, image):
        b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        
        new_b = 0.131 * b + 0.534 * g + 0.272 * r
        new_g = 0.168 * b + 0.686 * g + 0.349 * r
        new_r = 0.189 * b + 0.769 * g + 0.393 * r
        
        result = np.stack([new_b, new_g, new_r], axis = 2) ## добавить по углам виньетку (темноту)
        return np.clip(result, 0, 255).astype(np.uint8)
    
class FadeFilter(ImageFilter):
    def __init__ (self, fade_factor = 0.7, brightness = 20):
        self.fade_factor = fade_factor
        self.brightness = brightness
        
    def apply_filter(self, image):
        b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        
        gray = b * 0.114 + g * 0.587 + r * 0.299
        
        new_b = b * self.fade_factor + gray * (1.0 - self.fade_factor) + self.brightness
        new_g = g * self.fade_factor + gray * (1.0 - self.fade_factor) + self.brightness
        new_r = r * self.fade_factor + gray * (1.0 - self.fade_factor) + self.brightness
        
        result = np.stack([new_b, new_g, new_r], axis = 2)
        return np.clip(result, 0, 255).astype(np.uint8)
    
class FilmFilter(ImageFilter):
    def __init__ (self, red_factor = 1, blue_factor = 1):
        self.red_factor = red_factor
        self.blue_factor = blue_factor
        
    def apply_filter(self, image):
        b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        
        new_b = r * self.blue_factor
        new_g = g
        new_r = b * self.red_factor
        
        red_dominant = (new_r > new_g * 1.3) & (new_r > new_b * 1.3)
        new_r = np.where(red_dominant, new_r * 0.6, new_r)
        
        result = np.stack([new_b, new_g, new_r], axis=2)
        return np.clip(result, 0, 255).astype(np.uint8)
    
class MatteFilter(ImageFilter):
    def __init__(self, radius = 0.1, softness=0.5):
        self.radius = radius
        self.softness = softness
        
    def apply_filter(self, image):
        result = image.astype(np.float32)
        h, w = image.shape[:2]
        
        y, x = np.ogrid[:h, :w]
        c_y, c_x = h / 2.0, w / 2.0
        
        dist = np.sqrt(
        (((x - c_x) * (x - c_x)) / ((c_x * self.radius) * (c_x * self.radius))) +
        (((y - c_y) * (y - c_y)) / ((c_y * self.radius) * (c_y * self.radius)))
        )
     
        weight = (dist - 1.0 + self.softness) / self.softness
        weight = np.clip(weight, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)
        
        weight = weight[..., np.newaxis]
        result = result * (1.0 - weight) + 255.0 * weight
        return np.clip(result, 0, 255).astype(np.uint8)
    

class DamageFilter(ImageFilter):
    def __init__(self, grain = 8, scratch_amount = 55, dust_amount = 110):
        self.grain = grain
        self.scratch_amount = scratch_amount
        self.dust_amount = dust_amount
        
    def apply_filter(self, image):
        result = AntiqueFilter().apply_filter(image).astype(np.float32)
        
        h, w = result.shape[:2]
        
        noise = np.random.normal(0, self.grain, (h, w, 1))     
        color_noise = np.random.normal(0, self.grain * 0.25, image.shape)
        
        result += noise + color_noise
        result = np.clip(result, 0, 255)
        
        
        for i in range(self.scratch_amount):
            x_start = np.random.randint(0, w)
            y_start = np.random.randint(0, h)
            
            length = np.random.randint(10, max(11, int(h * 0.25)))
            angle = np.random.uniform(-0.45, 0.45)
            thickness = np.random.choice([0, 0, 0, 0, 1])
            
            t = np.linspace(0, 1, length)
            
            deviation = np.cumsum(
                np.random.normal(0, 0.2, length)
            )
            
            x = x_start + np.sin(angle) * t * length + deviation
            y = y_start + np.cos(angle) * t * length
            
            keep = np.random.random(length) > 0.15
            
            brightness = np.random.choice([
                np.random.randint(20, 90),
                np.random.randint(180, 256)
            ])
            
            alpha = np.random.uniform(0.15, 0.30)
            
            for offset in range(-thickness, thickness + 1):
                x_pos = np.round(x).astype(int)
                y_pos = np.round(y).astype(int)

                valid = (
                    keep &
                    (x_pos >= 0) & (x_pos < w) &
                    (y_pos >= 0) & (y_pos < h)
                )

                result[y_pos[valid], x_pos[valid]] = (
                    result[y_pos[valid], x_pos[valid]] * (1 - alpha)
                    + brightness * alpha
                )   
            
        y_grid, x_grid = np.ogrid[:h, :w]
            
        for i in range(self.dust_amount):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            
            radius_x = np.random.choice([1, 1, 1, 2, 2, 3])
            radius_y = np.random.choice([1, 1, 2, 2, 3])
            
            distance = (
                ((x_grid - x) / radius_x) ** 2 +
                ((y_grid - y) / radius_y) ** 2 
            )
            
            mask = distance <= 1
            
            brightness = np.random.choice([
                np.random.randint(70, 110),
                np.random.randint(145, 190)
            ])
            
            alpha = np.random.uniform(0.25, 0.5)
            
            result[mask] = (
                result[mask] * (1 - alpha)
                + brightness * alpha
            )
            
        return np.clip(result, 0, 255).astype(np.uint8)

class NeonFilter(ImageFilter):
    def __init__(self, thickness=2.0, outline_intensity=255, glow_radius=7):
        self.thickness = thickness
        self.outline_intensity = outline_intensity
        self.glow_radius = glow_radius

    def get_gaussian_kernel(self, radius):
        if radius <= 0:
            return np.array([1.0], dtype=np.float32)
        sigma = max(radius / 2.0, 0.5)
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        return kernel / np.sum(kernel)

    def apply_gaussian_blur(self, image, radius):
        if radius <= 0:
            return image.copy()
        kernel = self.get_gaussian_kernel(int(radius))
        pad = len(kernel) // 2

        padded_x = np.pad(image, ((0, 0), (pad, pad)), mode='edge')
        temp = np.zeros_like(image, dtype=np.float32)
        for i, w in enumerate(kernel):
            temp += w * padded_x[:, i:i + image.shape[1]]

        padded_y = np.pad(temp, ((pad, pad), (0, 0)), mode='edge')
        out = np.zeros_like(image, dtype=np.float32)
        for i, w in enumerate(kernel):
            out += w * padded_y[i:i + image.shape[0], :]

        return out

    def sobel_filter(self, gray):
        p = np.pad(gray, 1, mode='edge')

        gx = (
            -p[:-2, :-2] + p[:-2, 2:]
            - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
            - p[2:, :-2] + p[2:, 2:]
        )

        gy = (
            -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        )

        magnitude = np.hypot(gx, gy) / 4.0
        return np.clip(magnitude, 0, 255)

    def dilate(self, mask, thickness):
        if thickness <= 1.0:
            return mask

        def dilate_step(m):
            p = np.pad(m, 1, mode='edge')
            return np.maximum.reduce([
                p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
                p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
            ])

        t = float(thickness)
        full_steps = int(t) - 1
        frac = t - int(t)

        res = mask.copy()
        for _ in range(full_steps):
            res = dilate_step(res)

        if frac > 0:
            next_step = dilate_step(res)
            res = res * (1.0 - frac) + next_step * frac

        return res

    def apply_filter(self, image):
        img_float = image.astype(np.float32)

        edges_channels = []
        for c in range(3):
            smooth_c = self.apply_gaussian_blur(img_float[:, :, c], radius=1)
            edges_channels.append(self.sobel_filter(smooth_c))

        edges = np.maximum.reduce(edges_channels)

        edge_threshold = 35.0
        edges = np.where(edges < edge_threshold, 0.0, edges)
        
        if edges.max() > 0:
            edges = np.clip((edges - edge_threshold) * 2.5, 0, 255)

        white_line = self.dilate(edges, self.thickness)

        glow_mask = self.apply_gaussian_blur(white_line, radius=self.glow_radius)
        if glow_mask.max() > 0:
            glow_mask = np.clip(glow_mask * 2.5, 0, 255)

        outline = glow_mask * (self.outline_intensity / 255.0)

        dark_bg = img_float * 0.15

        neon_layer = np.zeros_like(image, dtype=np.float32)
        neon_layer[:, :, 0] = outline * 0.85
        neon_layer[:, :, 1] = outline * 0.15
        neon_layer[:, :, 2] = outline * 1.00

        white_layer = np.repeat(white_line[:, :, np.newaxis], 3, axis=2)

        result = dark_bg + neon_layer
        result = np.maximum(result, white_layer)

        return np.clip(result, 0, 255).astype(np.uint8)