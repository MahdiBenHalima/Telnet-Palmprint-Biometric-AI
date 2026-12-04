import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class PalmEmbeddingNet(nn.Module):

    def __init__(self, embedding_size: int = 512):

        super().__init__()

        self.backbone = models.resnet50(
            weights=None
        )

        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(

            nn.Linear(
                in_features,
                embedding_size
            ),

            nn.BatchNorm1d(
                embedding_size
            )

        )

    def forward(self, x):

        embedding = self.backbone(x)

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding
