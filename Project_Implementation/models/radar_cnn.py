import torch
import torch.nn as nn
import torchvision.models as models


class RadarCNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.backbone = models.resnet18(pretrained=True)

        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)