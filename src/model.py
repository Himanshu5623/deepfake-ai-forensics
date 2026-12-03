import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


CLASS_NAMES = ("REAL", "AI-GENERATED", "MANIPULATED")


class FrequencyBranch(nn.Module):
    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.SiLU(),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(self.features(x))


class DualBranchForensics(nn.Module):
    def __init__(self, num_classes: int = 3, spatial_dim: int = 1280,
                 frequency_dim: int = 256, fused_dim: int = 512,
                 pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        efficientnet = efficientnet_b0(weights=weights)
        self.spatial = efficientnet.features
        self.spatial_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.spatial_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(spatial_dim, 384),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.frequency = FrequencyBranch(frequency_dim)
        self.fusion = nn.Sequential(
            nn.Linear(384 + frequency_dim, fused_dim),
            nn.BatchNorm1d(fused_dim),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, spatial_image: torch.Tensor,
                frequency_image: torch.Tensor) -> torch.Tensor:
        spatial = self.spatial(spatial_image)
        spatial = self.spatial_pool(spatial)
        spatial = self.spatial_projection(spatial)
        frequency = self.frequency(frequency_image)
        fused = torch.cat((spatial, frequency), dim=1)
        return self.fusion(fused)
