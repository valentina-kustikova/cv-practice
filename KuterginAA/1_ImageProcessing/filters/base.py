from abc import ABC, abstractmethod
import numpy as np


class ImageFilter(ABC):

    @abstractmethod
    def apply_filter(self, image: np.ndarray) -> np.ndarray:
        """Применяет фильтр к изображению."""
        pass

    @staticmethod
    def get_filter(filter_type: str, **kwargs) -> 'ImageFilter':
        """Фабричный метод для создания экземпляров фильтров."""
        # Избегаем циклического импорта
        from .processing_filters import (
            ResizeFilter,
            GrayScaleFilter,
            AntiqueFilter,
            FadeColorFilter,
            InfraredFilmFilter,
            MatteFilter,
            OldPhoto,
            NeonFilter,
        )

        # Имя команды → класс
        mapping = {
            'resize': ResizeFilter,
            'gray': GrayScaleFilter,
            'antique': AntiqueFilter,
            'fade': FadeColorFilter,
            'infrared': InfraredFilmFilter,
            'matte': MatteFilter,
            'oldphoto': OldPhoto,
            'old_photo': OldPhoto,
            'neon': NeonFilter,
        }

        # Поиск без учёта регистра
        filter_cls = mapping.get(filter_type.lower())
        if filter_cls is None:
            raise ValueError(f"Неизвестный тип фильтра: {filter_type}")
        # Создаём объект с параметрами
        return filter_cls(**kwargs)