import cv2
import numpy as np

from core.config import CFG
from core.model_loader import loader


class YOLOService:

    def extract_roi(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Unable to read image : {image_path}")

        results = loader.yolo_model.predict(
            source=image,
            conf=CFG.YOLO_CONFIDENCE,
            iou=CFG.YOLO_IOU,
            verbose=False
        )

        if len(results) == 0:
            return None

        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return None

        # meilleure détection
        confidences = boxes.conf.cpu().numpy()
        best_idx = np.argmax(confidences)

        box = boxes.xyxy[best_idx].cpu().numpy().astype(int)

        x1, y1, x2, y2 = box

        h, w = image.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(w, x2)
        y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        roi = image[y1:y2, x1:x2]

        if roi.size == 0:
            return None

        roi = cv2.resize(
            roi,
            (CFG.IMAGE_SIZE, CFG.IMAGE_SIZE)
        )

        return roi


yolo_service = YOLOService()
