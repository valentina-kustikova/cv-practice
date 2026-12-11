
from pathlib import Path
from time import perf_counter

import cv2
import joblib

from tqdm import tqdm

from extractors import FeatureExtractor
from utils import read_image




CLASSICAL_METHODS = ("sift", "kaze")

CNN_METHODS = (
    "resnet18",
    "mobilenet_v3_small"
)


def get_extractor_kwargs(
    method: str,
    max_features: int = 400,
    max_side: int = 800
):

    method = method.strip().lower()

    if method in CLASSICAL_METHODS:

        return {
            "max_features": max_features,
            "max_side": max_side
        }

    if method in CNN_METHODS:

        return {
            "device": "cpu"
        }

    raise ValueError(
        f"Unknown feature extraction method: {method}"
    )


def get_descriptors(
    samples,
    method: str,
    cache_dir: str | Path,
    max_features: int = 400,
    max_side: int = 800
):

    method = method.strip().lower()

    cache_dir = Path(cache_dir)

    cache_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    extractor_kwargs = get_extractor_kwargs(
        method,
        max_features,
        max_side
    )

    if method in CLASSICAL_METHODS:

        cache_path = cache_dir / (
            f"{method}_{max_features}_{max_side}.joblib"
        )

        config = {
            "cache_version": 1,
            "method": method,
            "max_features": max_features,
            "max_side": max_side,
            "opencv_version": cv2.__version__
        }

    elif method in CNN_METHODS:

        import torch
        import torchvision
        import PIL

        torch.set_num_threads(2)

        cache_path = cache_dir / (
            f"{method}_imagenet1k_v1_224_l2.joblib"
        )

        config = {
            "cache_version": 1,
            "method": method,
            "weights": "IMAGENET1K_V1",
            "resize_size": 256,
            "crop_size": 224,
            "normalization": "l2",
            "device": "cpu",
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "pillow_version": PIL.__version__,
            "opencv_version": cv2.__version__
        }

    signature = []

    for image_path, label in samples:

        stat = image_path.stat()

        signature.append((
            str(image_path.resolve()),
            label,
            stat.st_size,
            stat.st_mtime_ns
        ))

    if cache_path.is_file():

        cached = joblib.load(cache_path)

        if (
            cached["config"] == config
            and cached["signature"] == signature
        ):

            print(
                "Loading cached descriptors:",
                cache_path
            )

            return cached["descriptors"]

    extractor = FeatureExtractor.create(
        method,
        **extractor_kwargs
    )

    descriptors_list = []

    start = perf_counter()

    for image_path, label in tqdm(
        samples,
        desc=f"Extracting {method.upper()} descriptors",
        unit="image"
    ):

        image = read_image(image_path)

        _, descriptors = extractor.detect_and_compute(
            image
        )

        descriptors_list.append(descriptors)

    joblib.dump(
        {
            "config": config,
            "signature": signature,
            "descriptors": descriptors_list
        },
        cache_path
    )

    print(
        f"Feature extraction time: "
        f"{perf_counter() - start:.4f} seconds"
    )

    print("Descriptors saved:", cache_path)

    return descriptors_list


def get_full_image_descriptors(
    samples,
    cache_dir: str | Path,
    layer: str = "layer4"
):
    import torch
    import torchvision
    import PIL

    if layer not in ("layer3", "layer4"):
        raise ValueError(f"Unsupported layer: {layer}")

    torch.set_num_threads(2)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if layer == "layer3":
        cache_name = "resnet18_layer3_full_256_512_l2.joblib"
    else:
        cache_name = "resnet18_full_256_512_l2.joblib"

    cache_path = cache_dir / cache_name

    config = {
        "cache_version": 1,
        "method": "resnet18",
        "weights": "IMAGENET1K_V1",
        "layer": layer,
        "resize_size": 256,
        "max_size": 512,
        "center_crop": False,
        "normalization": "l2",
        "device": "cpu",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "pillow_version": PIL.__version__,
        "opencv_version": cv2.__version__
    }

    signature = []

    for image_path, label in samples:

        stat = image_path.stat()

        signature.append((
            str(image_path.resolve()),
            label,
            stat.st_size,
            stat.st_mtime_ns
        ))

    if cache_path.is_file():

        cached = joblib.load(cache_path)

        if (
            cached["config"] == config
            and cached["signature"] == signature
        ):

            print(
                "Loading cached full-image descriptors:",
                cache_path
            )

            return cached["descriptors"]

    extractor = FeatureExtractor.create(
        "resnet18",
        device="cpu",
        layer=layer,
        full_image=True
    )

    descriptors_list = []

    start = perf_counter()

    for image_path, label in tqdm(
        samples,
        desc=f"Extracting ResNet18 {layer} descriptors",
        unit="image"
    ):

        image = read_image(image_path)

        _, descriptors = extractor.detect_and_compute(
            image
        )

        descriptors_list.append(descriptors)

    counts = [
        len(descriptors)
        for descriptors in descriptors_list
    ]

    print("Layer:", layer)

    print(
        f"Feature extraction time: "
        f"{perf_counter() - start:.4f} s"
    )

    print("Descriptor size:", extractor.descriptor_size)
    print("Minimum descriptors:", min(counts))
    print("Maximum descriptors:", max(counts))

    print(
        f"Mean descriptors: "
        f"{sum(counts) / len(counts):.2f}"
    )

    print("Total descriptors:", sum(counts))

    temporary_path = cache_path.with_suffix(".tmp")

    joblib.dump(
        {
            "config": config,
            "signature": signature,
            "descriptors": descriptors_list
        },
        temporary_path
    )

    temporary_path.replace(cache_path)

    print("Descriptors saved:", cache_path)

    return descriptors_list
