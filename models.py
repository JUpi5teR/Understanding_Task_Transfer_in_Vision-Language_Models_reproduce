import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """Small CNN for synthetic tasks. Lightweight, trains fast on CPU."""
    def __init__(self, num_classes=5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x, return_features=False):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.dropout(F.relu(self.bn3(self.conv3(x)))))
        features = x.view(x.size(0), -1)
        x = F.relu(self.fc1(features))
        x = self.dropout(x)
        x = self.fc2(x)
        if return_features:
            return x, features
        return x

class FeatureExtractor(nn.Module):
    """Wrapper to extract features from a trained model."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        _, features = self.model(x, return_features=True)
        return features

def create_model(num_classes=5):
    return SimpleCNN(num_classes)
