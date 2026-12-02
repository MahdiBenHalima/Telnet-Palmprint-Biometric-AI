"""Independent ArcFace implementation for research on synthetic textures."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class ArcFaceHead(nn.Module):
    def __init__(self, embedding_dim, classes, scale=32., margin=.3):
        super().__init__()
        if embedding_dim<1 or classes<2 or scale<=0 or not 0<=margin<math.pi/2:
            raise ValueError("Invalid ArcFace parameters")
        self.weight=nn.Parameter(torch.empty(classes,embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale=scale
        self.margin=margin

    def forward(self, embeddings, labels):
        cosine=F.linear(F.normalize(embeddings),F.normalize(self.weight)).clamp(-1+1e-6,1-1e-6)
        sine=torch.sqrt((1-cosine.square()).clamp_min(1e-7))
        phi=cosine*math.cos(self.margin)-sine*math.sin(self.margin)
        phi=torch.where(cosine>math.cos(math.pi-self.margin),phi,cosine-math.sin(math.pi-self.margin)*self.margin)
        mask=F.one_hot(labels,num_classes=self.weight.shape[0]).bool()
        return torch.where(mask,phi,cosine)*self.scale
