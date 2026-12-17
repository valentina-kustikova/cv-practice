import cv2 as cv
import abc
import torch
from torchvision import transforms, models

class FeatureExtractor(abc.ABC):

    @staticmethod
    def get_features(params):
        features = params['features']
        if features == "SIFT":
            return ClassicalExtractor()
        elif features == "AlexNet":
            return CnnExtractorBase()
        raise ValueError(f'features {features} not found')

    @abc.abstractmethod
    def detect_and_compute(self, img):
        raise ValueError(f'Not implemented')

class ClassicalExtractor(FeatureExtractor):

    def detect_and_compute(self, img):
        if img.ndim == 3:
            img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        sift = cv.SIFT_create()
        kp, des = sift.detectAndCompute(img, None)    #keypoints and descriptors(N, 128)
        return des

class CnnExtractorBase(FeatureExtractor):

    def __init__(self):
        model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
        model.classifier[-1] = torch.nn.Identity()
        self.model = model.eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224), antialias=True),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

    def detect_and_compute(self, img):
        if img.ndim == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2RGB)
        img = self.transform(img).unsqueeze(0)
        with torch.no_grad():
            return self.model(img).squeeze(0).cpu().numpy()