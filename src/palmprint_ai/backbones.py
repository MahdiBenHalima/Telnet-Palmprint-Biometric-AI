"""Optional untrained backbone factory; no downloads or private checkpoints."""
from torch import nn
from torch.nn import functional as F
from torchvision import models

class Encoder(nn.Module):
    def __init__(self, architecture="resnet50", embedding_dim=512):
        super().__init__()
        if architecture=="resnet50":
            self.network=models.resnet50(weights=None)
            self.network.fc=nn.Linear(self.network.fc.in_features,embedding_dim)
        elif architecture=="convnext_tiny":
            self.network=models.convnext_tiny(weights=None)
            self.network.classifier[-1]=nn.Linear(self.network.classifier[-1].in_features,embedding_dim)
        elif architecture=="vit_b_16":
            self.network=models.vit_b_16(weights=None)
            self.network.heads.head=nn.Linear(self.network.heads.head.in_features,embedding_dim)
        else:
            raise ValueError("Unsupported backbone")
    def forward(self,x):
        return F.normalize(self.network(x),dim=1)
