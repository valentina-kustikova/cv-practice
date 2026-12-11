
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from torch import nn
from torch.nn import functional as F

from torchvision.models import (
    resnet18,
    ResNet18_Weights,
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

from .base import FeatureExtractor

class CnnExtractorBase(FeatureExtractor):

    def __init__(
        self,
        model: nn.Module,
        weights,
        device: str = "cpu"
    ):

        self.device = torch.device(device)

        self.model = model.to(self.device)

        self.model.eval()

        self.model.requires_grad_(False)

        self.preprocess = weights.transforms()

    def _prepare_image(
        self,
        image: np.ndarray
    ) -> torch.Tensor:

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb)

        tensor = self.preprocess(pil_image)

        tensor = tensor.unsqueeze(0)

        return tensor.to(self.device)

    def _postprocess(
        self,
        features: torch.Tensor
    ) -> np.ndarray:

        features = features.squeeze(0)

        channels, height, width = features.shape

        descriptors = features.permute(
            1, 2, 0
        ).reshape(
            height * width,
            channels
        )

        descriptors = F.normalize(
            descriptors,
            p=2,
            dim=1
        )

        return (
            descriptors
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

    def detect_and_compute(
        self,
        image: np.ndarray
    ) -> tuple[list[cv2.KeyPoint], np.ndarray]:

        tensor = self._prepare_image(image)

        with torch.inference_mode():

            features = self.model(tensor)

            descriptors = self._postprocess(
                features
            )

        return [], descriptors


class ResNet18Extractor(CnnExtractorBase):

    def __init__(
        self,
        device: str = "cpu",
        layer: str = "layer4",
        full_image: bool = False
    ):

        if layer not in ("layer3", "layer4"):
            raise ValueError(f"Unsupported layer: {layer}")

        weights = ResNet18_Weights.IMAGENET1K_V1

        model = resnet18(weights=weights)

        if layer == "layer3":

            feature_model = nn.Sequential(
                *list(model.children())[:-3]
            )

            descriptor_size = 256

        else:

            feature_model = nn.Sequential(
                *list(model.children())[:-2]
            )

            descriptor_size = 512

        super().__init__(
            model=feature_model,
            weights=weights,
            device=device
        )

        self.layer = layer
        self.full_image = full_image
        self.descriptor_size = descriptor_size

        if full_image:

            self.preprocess = transforms.Compose([
                transforms.Resize(
                    size=256,
                    max_size=512,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    antialias=True
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)
                )
            ])


class MobileNetV3SmallExtractor(CnnExtractorBase):

    def __init__(
        self,
        device: str = "cpu"
    ):

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1

        model = mobilenet_v3_small(
            weights=weights
        )

        super().__init__(
            model=model.features,
            weights=weights,
            device=device
        )

        self.descriptor_size = 576