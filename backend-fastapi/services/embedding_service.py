import numpy as np
import torch

from services.image_service import image_service
from services.yolo_service import yolo_service
from core.model_loader import loader


class EmbeddingService:

    @torch.no_grad()
    def image_to_embedding(self, image_path):

        roi = yolo_service.extract_roi(image_path)

        if roi is None:
            return None

        if roi.size == 0:
            return None

        tensor = image_service.image_to_tensor(roi)

        embedding = loader.embedding_model(tensor)

        embedding = embedding.squeeze(0)

        embedding = embedding.cpu().numpy().astype(np.float32)

        norm = np.linalg.norm(embedding)

        if norm > 0:

            embedding = embedding / norm

        return embedding.reshape(1, -1)


embedding_service = EmbeddingService()
