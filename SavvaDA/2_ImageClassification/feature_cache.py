from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import joblib

from tqdm import tqdm

from extractors import FeatureExtractor
from utils import read_image


# Для классических и нейросетевых методов используются разные настройки.
CLASSICAL_METHODS = ("sift", "kaze")
DEFAULT_CNN_LAYERS = {
    "resnet18": "layer4",
    "mobilenet_v3_small": "features",
    "efficientnet_b0": "features.5"
}
CNN_METHODS = tuple(DEFAULT_CNN_LAYERS)


# проверка корректности, замена неуказанных значениями по умолчанию
def get_extractor_kwargs(
    method: str,
    max_features: int = 400,
    max_side: int = 800,
    layer: str | None = None,
    full_image: bool = False
):
    # Название метода приводим к единому виду, имя слоя регистрозависимое.
    method = method.strip().lower()

    if method in CLASSICAL_METHODS:  # классические это sift и kaze
        if layer is not None or full_image:
            raise ValueError("Layer and full-image mode require a CNN method")
        return {"max_features": max_features, "max_side": max_side}

    if method in CNN_METHODS:
        # Если слой не указан, берём стандартный для этой архитектуры.
        layer = DEFAULT_CNN_LAYERS[method] if layer is None else layer.strip()
        if not layer:
            raise ValueError("Layer name must not be empty")
        return {"device": "cpu", "layer": layer, "full_image": full_image}

    raise ValueError(f"Unknown feature extraction method: {method}")


def get_descriptors(
    samples,
    method: str,
    cache_dir: str | Path,
    max_features: int = 400,
    max_side: int = 800,
    layer: str | None = None,
    full_image: bool = False
):
    # Настройки экстрактора нужны и при создании кэша, и при обучении
    method = method.strip().lower()
    extractor_kwargs = get_extractor_kwargs(
        method, max_features, max_side, layer=layer, full_image=full_image
    )
    cache_dir = _prepare_cache_dir(cache_dir)
    cache_name, config = _get_cache_settings(method, extractor_kwargs)

    # Для CNN в строке прогресса показываем выбранный слой.
    description = f"Extracting {method.upper()} descriptors"
    if method in CNN_METHODS:
        description = f"Extracting {method.upper()} {extractor_kwargs['layer']} descriptors"

    # Независимо от архитектуры дальше работаем с кэшем одинаково.
    return _get_or_extract_descriptors(
        samples=samples,
        cache_path=cache_dir / cache_name,
        config=config,
        extractor_kwargs=extractor_kwargs,
        progress_description=description,
        full_image=full_image
    )


def get_full_image_descriptors(
    samples,
    cache_dir: str | Path,
    layer: str | None = None,
    method: str = "resnet18"
):
    # Сохраняем старую функцию для совместимости с предыдущим pipelines.py.
    # Теперь она просто вызывает общий метод с включённым полным кадром.
    return get_descriptors(
        samples=samples,
        method=method,
        cache_dir=cache_dir,
        layer=layer,
        full_image=True
    )


def _get_cache_settings(method, extractor_kwargs):
    # Для классических методов формируем имя файла и словарь конфигурации сразу.

    if method in CLASSICAL_METHODS:
        max_features = extractor_kwargs["max_features"]
        max_side = extractor_kwargs["max_side"]
        return f"{method}_{max_features}_{max_side}.joblib", {
            "cache_version": 1,
            "method": method,
            "max_features": max_features,
            "max_side": max_side,
            "opencv_version": cv2.__version__
        }

    # Для CNN имя и настройки зависят ещё и от слоя и режима обработки.
    return _get_cnn_cache_settings(
        method, extractor_kwargs["layer"], extractor_kwargs["full_image"]
    )


def _get_cnn_cache_settings(method, layer, full_image):
    # Импортируем библиотеки только для CNN; веса здесь не загружаются.
    import torch
    import torchvision
    import PIL

    torch.set_num_threads(2)

    # Общие параметры прежнего кэша. Версии библиотек влияют на актуальность.
    config = {
        "cache_version": 1,
        "method": method,
        "weights": "IMAGENET1K_V1",
        "resize_size": 256,
        "normalization": "l2",
        "device": "cpu",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "pillow_version": PIL.__version__,
        "opencv_version": cv2.__version__
    }

    # Старые режимы используют те же признаки, поэтому сохраняем их имена
    # и словари настроек без новых полей, иначе старый кэш не совпадёт.
    legacy = _get_legacy_cnn_cache(method, layer, full_image, config)
    if legacy is not None:
        return legacy

    # Для новых режимов записываем имя слоя и точные параметры обработки.
    return _get_new_cnn_cache(method, layer, full_image, config)


def _get_legacy_cnn_cache(method, layer, full_image, config):
    if not full_image and (method, layer) in (
        ("resnet18", "layer4"), ("mobilenet_v3_small", "features")
    ):
        return f"{method}_imagenet1k_v1_224_l2.joblib", {
            **config, "crop_size": 224
        }

    if full_image and method == "resnet18" and layer in ("layer3", "layer4"):
        name = (
            "resnet18_layer3_full_256_512_l2.joblib"
            if layer == "layer3" else "resnet18_full_256_512_l2.joblib"
        )
        return name, {
            **config, "layer": layer, "max_size": 512, "center_crop": False
        }

    return None


def _get_new_cnn_cache(method, layer, full_image, config):
    # Берём настройки предобработки из тех же весов, что и в cnn.py.
    from torchvision.models import (
        ResNet18_Weights, MobileNet_V3_Small_Weights, EfficientNet_B0_Weights
    )

    weights = {
        "resnet18": ResNet18_Weights.IMAGENET1K_V1,
        "mobilenet_v3_small": MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        "efficientnet_b0": EfficientNet_B0_Weights.IMAGENET1K_V1
    }[method]
    preprocess = weights.transforms()

    # Версия 2 используется только для новых комбинаций архитектуры и слоя.
    config.update({
        "cache_version": 2,
        "layer": layer,
        "full_image": full_image,
        "center_crop": not full_image,
        "resize_size": 256 if full_image else list(preprocess.resize_size),
        "max_size": 512 if full_image else None,
        "crop_size": None if full_image else list(preprocess.crop_size),
        "interpolation": preprocess.interpolation.value,
        "antialias": True if full_image else preprocess.antialias,
        "mean": list(preprocess.mean),
        "std": list(preprocess.std),
        "feature_extraction": "forward_hook_last_output"
    })

    # Оставляем читаемую часть имени и хеш полного имени слоя.
    # Это защищает от совпадений после замены символов и слишком длинных путей.
    safe_layer = "".join(
        c if c.isascii() and (c.isalnum() or c in "._-") else "_"
        for c in layer
    )[:60]
    layer_hash = sha256(layer.encode("utf-8")).hexdigest()[:16]
    mode = "full_256_512" if full_image else "crop"
    name = f"{method}_{safe_layer}_{layer_hash}_{mode}_l2.joblib"
    return name, config

# создание папки для кэша при необходимости и возврат пути к ней
def _prepare_cache_dir(cache_dir):
    # Преобразуем строку в Path, чтобы дальше удобно работать с путями.
    cache_dir = Path(cache_dir)

    # При необходимости создаём папку кэша вместе с родительскими папками.
    # Если папка уже существует, ошибку не вызываем.
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir

 # нужна чтобы роверить, не изменилась ли выборка с прошлого запуска.
def _build_dataset_signature(samples):
    # Сигнатура позволяет проверить, не изменилась ли выборка с прошлого запуска.
    signature = []

    # Каждый элемент выборки содержит путь к фотографии и её истинный класс.
    for image_path, label in samples:
        # Получаем информацию о файле: размер и время последнего изменения.
        stat = image_path.stat()

        # Порядок элементов важен: дескрипторы должны соответствовать меткам.
        signature.append((
            str(image_path.resolve()),  # Абсолютный путь к изображению
            label,                       # Название класса
            stat.st_size,                # Размер файла в байтах
            stat.st_mtime_ns             # Время изменения в наносекундах
        ))

    return signature


def _load_cached_descriptors(cache_path, config, signature, full_image):
    # Если файла нет, возвращаем None, чтобы перейти к извлечению признаков.
    if not cache_path.is_file():
        return None

    # В файле сохранены настройки, сигнатура и список дескрипторов.
    cached = joblib.load(cache_path)

    # Кэш подходит только при совпадении настроек и всей выборки.
    if cached["config"] != config or cached["signature"] != signature:
        return None

    # Оставляем разные сообщения, как и в исходной версии.
    if full_image:
        print("Loading cached full-image descriptors:", cache_path)
    else:
        print("Loading cached descriptors:", cache_path)

    # Экстрактор создавать не нужно, если признаки уже есть в кэше.
    return cached["descriptors"]


def _extract_descriptors(samples, extractor, progress_description):
    # Для каждой фотографии сохраняем отдельный массив дескрипторов.
    descriptors_list = []

    # tqdm показывает, сколько изображений уже обработано.
    # Метка класса здесь не нужна, поэтому используем _.
    for image_path, _ in tqdm(
        samples,
        desc=progress_description,
        unit="image"
    ):
        # Читаем фотографию с диска.
        image = read_image(image_path)

        # Извлекаем признаки, ключевые точки для кэша не сохраняем.
        _, descriptors = extractor.detect_and_compute(image)
        descriptors_list.append(descriptors)

    return descriptors_list


def _print_full_image_statistics(descriptors_list, extractor, layer, start):
    # Число дескрипторов у разных фотографий может отличаться.
    counts = [len(descriptors) for descriptors in descriptors_list]

    print("Layer:", layer)

    # В режиме полного кадра время измеряем до сохранения файла.
    print(f"Feature extraction time: {perf_counter() - start:.4f} s")

    # Размерность одного дескриптора зависит от выбранного слоя сети.
    print("Descriptor size:", extractor.descriptor_size)
    print("Minimum descriptors:", min(counts))
    print("Maximum descriptors:", max(counts))
    print(f"Mean descriptors: {sum(counts) / len(counts):.2f}")
    print("Total descriptors:", sum(counts))


def _save_cached_descriptors(cache_path, config, signature, descriptors_list, full_image):
    # Формат сохраняемого словаря остаётся таким же, как раньше.
    cache_data = {
        "config": config,
        "signature": signature,
        "descriptors": descriptors_list
    }

    # Для полного кадра сначала записываем данные во временный файл.
    # Так старый кэш не перезаписывается до окончания записи нового.
    if full_image:
        temporary_path = cache_path.with_suffix(".tmp")
        joblib.dump(cache_data, temporary_path)
        temporary_path.replace(cache_path)
    else:
        # Для стандартного режима оставляем прямую запись в файл.
        joblib.dump(cache_data, cache_path)


def _get_or_extract_descriptors(
    samples,
    cache_path,
    config,
    extractor_kwargs,
    progress_description,
    full_image=False
):
    # Сначала проверяем, можно ли использовать ранее вычисленные признаки.
    signature = _build_dataset_signature(samples)
    cached_descriptors = _load_cached_descriptors(
        cache_path, config, signature, full_image
    )

    # Проверяем именно на None, так как пустой список тоже может быть результатом.
    if cached_descriptors is not None:
        return cached_descriptors

    # Если подходящего кэша нет, создаём нужный экстрактор через фабрику.
    # ** распаковывает словарь настроек в именованные аргументы функции.
    extractor = FeatureExtractor.create(config["method"], **extractor_kwargs)

    # Измеряем время после создания экстрактора, как в исходном коде.
    start = perf_counter()
    descriptors_list = _extract_descriptors(samples, extractor, progress_description)

    # Для полного кадра дополнительно выводим статистику по дескрипторам.
    if full_image:
        _print_full_image_statistics(descriptors_list, extractor, config["layer"], start)

    # Сохраняем вычисленные признаки, чтобы не извлекать их при следующем запуске.
    _save_cached_descriptors(
        cache_path, config, signature, descriptors_list, full_image
    )

    # В стандартном режиме исходный замер времени включал запись в кэш.
    if not full_image:
        print(f"Feature extraction time: {perf_counter() - start:.4f} seconds")

    print("Descriptors saved:", cache_path)
    return descriptors_list
