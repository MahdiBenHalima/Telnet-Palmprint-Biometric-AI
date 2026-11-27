"""Optional image inference adapters; supply only authorized local weights."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

class PalmEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet50(weights=None)
        width = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Linear(width, 512), nn.BatchNorm1d(512))

    def forward(self, images):
        return F.normalize(self.backbone(images), dim=1)

def crop_roi(image, boxes, confidence):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected BGR image")
    boxes, confidence = np.asarray(boxes), np.asarray(confidence)
    if not len(boxes):
        return None
    if boxes.shape != (len(confidence), 4) or not np.isfinite(boxes).all() or not np.isfinite(confidence).all():
        raise ValueError("Invalid detections")
    x1,y1,x2,y2 = boxes[int(np.argmax(confidence))].astype(int)
    h,w = image.shape[:2]
    x1,x2 = np.clip([x1,x2],0,w)
    y1,y2 = np.clip([y1,y2],0,h)
    if x2 <= x1 or y2 <= y1:
        return None
    return cv2.resize(image[y1:y2,x1:x2], (224,224))

def preprocess(roi):
    rgb = cv2.cvtColor(cv2.resize(roi,(224,224)), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
    return ((x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]).unsqueeze(0)

class ImagePipeline:
    def __init__(self, detector_path, encoder_path, device="cpu"):
        from ultralytics import YOLO
        for p in (detector_path,encoder_path):
            if not Path(p).is_file():
                raise FileNotFoundError(p)
        self.detector = YOLO(str(detector_path))
        self.device = torch.device(device)
        self.encoder = PalmEncoder()
        self.encoder.load_state_dict(torch.load(encoder_path,map_location="cpu",weights_only=True))
        self.encoder.to(self.device).eval()

    @torch.inference_mode()
    def embed(self, image):
        results = self.detector.predict(source=image,conf=.10,iou=.45,verbose=False)
        if not results or results[0].boxes is None:
            return None
        boxes = results[0].boxes
        roi = crop_roi(image,boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy())
        if roi is None:
            return None
        return self.encoder(preprocess(roi).to(self.device))[0].cpu().numpy()
