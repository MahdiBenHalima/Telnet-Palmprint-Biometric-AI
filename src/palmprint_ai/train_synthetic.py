"""Train on generated geometric textures only; not a biometric model."""
import argparse
import json
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .synthetic import texture_image
from .metric_learning import ArcFaceHead
from .vision import preprocess

class TextureDataset(Dataset):
    def __init__(self, classes=4, samples=8, offset=0):
        self.classes,self.samples,self.offset=classes,samples,offset
    def __len__(self):
        return self.classes*self.samples
    def __getitem__(self,index):
        label,index=divmod(index,self.samples)
        return preprocess(texture_image(label,index+self.offset))[0],label

class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(3,16,5,stride=4,padding=2),nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(512,512))
    def forward(self,x):
        return torch.nn.functional.normalize(self.layers(x),dim=1)

def train(epochs=2,architecture="tiny",seed=42):
    if epochs<1:
        raise ValueError("Positive epochs required")
    torch.manual_seed(seed)
    if architecture=="tiny":
        model=TinyEncoder()
    else:
        from .backbones import Encoder
        model=Encoder(architecture)
    head=ArcFaceHead(512,4)
    optimizer=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=.001)
    train_loader=DataLoader(TextureDataset(),batch_size=4,shuffle=True,generator=torch.Generator().manual_seed(seed))
    val_loader=DataLoader(TextureDataset(samples=4,offset=1000),batch_size=4)
    history=[]
    for epoch in range(epochs):
        model.train(); head.train()
        total=0.
        for x,y in train_loader:
            optimizer.zero_grad()
            loss=nn.functional.cross_entropy(head(model(x),y),y)
            loss.backward(); optimizer.step()
            total+=loss.item()*len(y)
        model.eval(); head.eval()
        correct=0
        with torch.no_grad():
            for x,y in val_loader:
                scores=nn.functional.linear(model(x),nn.functional.normalize(head.weight))
                correct+=int((scores.argmax(1)==y).sum())
        history.append({"epoch":epoch+1,"training_loss":total/len(train_loader.dataset),"texture_validation_accuracy":correct/len(val_loader.dataset)})
    return {"mode":"artificial_textures_only","architecture":architecture,"history":history}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--architecture",choices=["tiny","resnet50","convnext_tiny","vit_b_16"],default="tiny")
    a=p.parse_args()
    print(json.dumps(train(a.epochs,a.architecture),indent=2))
