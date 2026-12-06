from abc import ABC, abstractmethod
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights, alexnet, AlexNet_Weights 

class FeatureExtractor(ABC):
    @abstractmethod
    def detect_and_compute(self, image: np.ndarray):
        pass
    
    @staticmethod
    def create(method_name: str):
        method_name = method_name.lower()
        if method_name =='sift':
            return SiftExtractor()
        elif method_name == 'orb':
            return OrbExtractor()
        elif method_name == 'resnet18':
            return ResNetExtractor()
        elif method_name == 'alexnet':
            return AlexNetExtractor()
        else:
            raise ValueError(f"неизвестный метод: {method_name}")

class ClassicalExtractor(FeatureExtractor):
    def __init__(self):
        pass
    def detect_and_compute(self, image: np.ndarray):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return self.extractor.detectAndCompute(gray, None)

class SiftExtractor(ClassicalExtractor):
    def __init__(self):
        self.extractor = cv2.SIFT_create()

class OrbExtractor(ClassicalExtractor):
    def __init__(self):
        self.extractor = cv2.ORB_create()

class CnnExtractorBase(FeatureExtractor):
    def __init__(self):
        pass

class ResNetExtractor(CnnExtractorBase):
    def __init__(self):
        self.device = torch.device('cpu')
        self.model_name = 'resnet18'
        self.model = resnet18(weights = ResNet18_Weights.DEFAULT)
        self.model.fc = torch.nn.Identity()
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def detect_and_compute(self, image: np.ndarray):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        descriptors = self.model(img_tensor)
        return None, descriptors.detach().cpu().numpy()

class AlexNetExtractor(CnnExtractorBase):
    def __init__(self):
        self.device = torch.device('cpu')
        self.model_name = 'alexnet'
        self.model = alexnet(weights = AlexNet_Weights.DEFAULT)
        self.model.classifier[6] = torch.nn.Identity()
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def detect_and_compute(self, image: np.ndarray):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        descriptors = self.model(img_tensor)
        return None, descriptors.detach().cpu().numpy()
