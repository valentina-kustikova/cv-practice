import abc
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models


class FeatureExtractor(abc.ABC):
    @abc.abstractmethod
    def detect_and_compute(self, image):
        raise NotImplementedError("Method 'detect_and_compute' must be implemented.")

    @staticmethod
    def create(name, layer_name=None):
        name = name.lower()
        if name == 'sift':
            return SIFTExtractor()
        elif name == 'orb':
            return ORBExtractor()
        elif name == 'resnet18':
            return ResNetExtractor(layer_name=layer_name)
        elif name == 'mobilenet_v2':
            return MobileNetExtractor(layer_name=layer_name)
        elif name == 'vgg16':
            return VGG16Extractor(layer_name=layer_name)
        else:
            raise ValueError(
                f"Unsupported extractor: '{name}'. Choose from 'sift', 'orb', 'resnet18', 'mobilenet_v2', 'vgg16'."
            )


class ClassicalExtractor(FeatureExtractor):
    def __init__(self, detector, descriptor_size, max_side=800):
        self.detector = detector
        self.descriptor_size = descriptor_size
        self.max_side = max_side

    def detect_and_compute(self, image):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        h, w = gray.shape[:2]
        if max(h, w) > self.max_side:
            scale = self.max_side / float(max(h, w))
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        _, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) == 0:
            return np.empty((0, self.descriptor_size), dtype=np.float32)
        return descriptors.astype(np.float32)


class SIFTExtractor(ClassicalExtractor):
    def __init__(self, n_features=500):
        super().__init__(cv2.SIFT_create(nfeatures=n_features), descriptor_size=128)


class ORBExtractor(ClassicalExtractor):
    def __init__(self, n_features=500):
        super().__init__(cv2.ORB_create(nfeatures=n_features), descriptor_size=32)


class CNNExtractor(FeatureExtractor):
    def __init__(self, model, target_layer_name, transform):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.model.eval()
        self.transform = transform
        self.features = None

        modules_dict = dict(self.model.named_modules())
        if target_layer_name not in modules_dict:
            available = [k for k in modules_dict.keys() if k]
            raise ValueError(f"Layer '{target_layer_name}' not found. Available layers: {available}")

        target_module = modules_dict[target_layer_name]
        target_module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input_tensor, output_tensor):
        self.features = output_tensor.detach()

    def _preprocess(self, image):
        if len(image.shape) == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(rgb_image)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        return tensor

    def _postprocess(self, feature_map):
        if feature_map.ndim == 4:
            # (1, C, H, W) -> (H * W, C)
            _, c, h, w = feature_map.shape
            descriptors = feature_map.squeeze(0).permute(1, 2, 0).reshape(h * w, c)
        elif feature_map.ndim == 2:
            # (1, C) -> (1, C)
            descriptors = feature_map
        else:
            raise ValueError(f"Unexpected feature map shape: {feature_map.shape}")
        return descriptors.cpu().numpy().astype(np.float32)

    def detect_and_compute(self, image):
        input_tensor = self._preprocess(image)
        with torch.no_grad():
            _ = self.model(input_tensor)
        return self._postprocess(self.features)


class ResNetExtractor(CNNExtractor):
    def __init__(self, layer_name=None):
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        model.fc = nn.Identity()
        target_layer = layer_name if layer_name else 'layer4'
        super().__init__(model, target_layer, weights.transforms())


class MobileNetExtractor(CNNExtractor):
    def __init__(self, layer_name=None):
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
        model.classifier = nn.Identity()
        target_layer = layer_name if layer_name else 'features'
        super().__init__(model, target_layer, weights.transforms())


class VGG16Extractor(CNNExtractor):
    def __init__(self, layer_name=None):
        weights = models.VGG16_Weights.DEFAULT
        model = models.vgg16(weights=weights)
        model.classifier = nn.Identity()
        target_layer = layer_name if layer_name else 'features.28'
        super().__init__(model, target_layer, weights.transforms())