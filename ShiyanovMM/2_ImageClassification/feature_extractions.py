from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2

class FeatureExtractor(ABC):

    @abstractmethod
    def detect_and_compute(self, image):
        pass

    @staticmethod
    def create(key, **kwargs):
        registry = {
            "sift":     SiftExtractor,
            "orb":      OrbExtractor,
            "resnet18": ResNet18Extractor,
            "alexnet":  AlexNetExtractor
        }
        if key not in registry:
            raise ValueError(f"Неизвестный метод '{key}'.")
        return registry[key](**kwargs)
    
class ClassicalExtractor(FeatureExtractor):

    @abstractmethod
    def detect_and_compute(self, image):
        pass
    @staticmethod
    def grayscale(image):
        if image is None:
            raise ValueError("Image is not found")

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray

class CnnExtractorBase(FeatureExtractor):

    @abstractmethod
    def detect_and_compute(self, image):
        pass

    def __init__(self, device='cpu'):
        if device == 'cuda' and not torch.cuda.is_available():
            print("ВНИМАНИЕ: CUDA не доступна. Используем CPU.")
            device = 'cpu'
        self.device = device
        self.model = None
        self.torch_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    def transform(self, image):
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        return self.torch_transform(img_tensor)


class SiftExtractor(ClassicalExtractor):
    def __init__(self, nfeatures=500):
        self.detector = cv2.SIFT_create(nfeatures=nfeatures)
    def detect_and_compute(self, image):
        gray = self.grayscale(image)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None:
            return np.empty((0, 128), dtype=np.float32)
        return descriptors.astype(np.float32)
    
class OrbExtractor(ClassicalExtractor):
    def __init__(self, nfeatures=500):
        self.detector = cv2.ORB_create(nfeatures=nfeatures)
    def detect_and_compute(self, image):
        gray = self.grayscale(image)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None:
            return np.empty((0, 32), dtype=np.float32)
        return descriptors.astype(np.float32)

class ResNet18Extractor(CnnExtractorBase):

    def __init__(self, device=None):
        super().__init__(device)
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        self.model = net.to(self.device).eval()

    def detect_and_compute(self, image):
        img = self.transform(image)
        with torch.no_grad():
            out = self.model(img)
        return out.cpu().numpy()

class AlexNetExtractor(CnnExtractorBase):
        
    def __init__(self, device=None):
        super().__init__(device)
        net = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        net.classifier[6] = nn.Identity()
        self.model = net.to(self.device).eval()

    def detect_and_compute(self, image):
        img = self.transform(image)
        with torch.no_grad():
            out = self.model(img)
        return out.cpu().numpy()