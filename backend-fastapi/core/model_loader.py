import faiss
import numpy as np
import torch
from ultralytics import YOLO

from core.config import CFG
from models.palm_embedding import PalmEmbeddingNet


class ModelLoader:

    def __init__(self):

        self.device = CFG.DEVICE

        self.yolo_model = None

        self.embedding_model = None

        self.faiss_index = None

        self.gallery_embeddings = None

        self.gallery_labels = None

    # ==========================================================
    # YOLO
    # ==========================================================

    def load_yolo(self):

        print("Loading YOLO model...")

        if not CFG.YOLO_MODEL.exists():
            raise FileNotFoundError(CFG.YOLO_MODEL)

        self.yolo_model = YOLO(str(CFG.YOLO_MODEL))

        print("YOLO loaded.")

    # ==========================================================
    # EMBEDDING MODEL
    # ==========================================================

    def load_embedding_model(self):

        print("Loading Embedding model...")

        if not CFG.EMBEDDING_MODEL.exists():
            raise FileNotFoundError(CFG.EMBEDDING_MODEL)

        model = PalmEmbeddingNet(
            embedding_size=CFG.EMBEDDING_DIM
        )

        checkpoint = torch.load(
            CFG.EMBEDDING_MODEL,
            map_location=self.device, weights_only=True
        )

        model.load_state_dict(checkpoint)

        model.to(self.device)

        model.eval()

        self.embedding_model = model

        print("Embedding model loaded.")

    # ==========================================================
    # LOAD GALLERY
    # ==========================================================

    def load_gallery(self):

        print("Loading gallery embeddings...")

        if not CFG.GALLERY_EMBEDDINGS.exists() and not CFG.GALLERY_LABELS.exists():
            self.gallery_embeddings = np.empty((0, CFG.EMBEDDING_DIM), dtype=np.float32)
            self.gallery_labels = np.empty((0,), dtype=str)
            return
        if not CFG.GALLERY_EMBEDDINGS.exists() or not CFG.GALLERY_LABELS.exists():
            raise ValueError("Gallery files must be supplied together.")
        self.gallery_embeddings = np.load(CFG.GALLERY_EMBEDDINGS, allow_pickle=False).astype(np.float32)
        self.gallery_labels = np.load(CFG.GALLERY_LABELS, allow_pickle=False).astype(str)
        if self.gallery_embeddings.ndim != 2 or self.gallery_embeddings.shape[1] != CFG.EMBEDDING_DIM:
            raise ValueError("Invalid gallery dimensions.")
        if self.gallery_labels.ndim != 1 or len(self.gallery_embeddings) != len(self.gallery_labels):
            raise ValueError("Gallery labels do not match embeddings.")
        if not np.isfinite(self.gallery_embeddings).all() or np.any(np.linalg.norm(self.gallery_embeddings, axis=1) == 0):
            raise ValueError("Invalid gallery vectors.")
        print(f"{len(self.gallery_embeddings)} embeddings loaded.")

    # ==========================================================
    # BUILD FAISS
    # ==========================================================

    def load_faiss(self):

        print("Building FAISS index...")

        if len(self.gallery_embeddings):
            faiss.normalize_L2(self.gallery_embeddings)

        self.faiss_index = faiss.IndexFlatIP(
            CFG.EMBEDDING_DIM
        )

        self.faiss_index.add(
            self.gallery_embeddings
        )

        print(
            f"FAISS ready ({self.faiss_index.ntotal} templates)."
        )

    # ==========================================================
    # LOAD EVERYTHING
    # ==========================================================

    def load_all(self):

        self.load_yolo()

        self.load_embedding_model()

        self.load_gallery()

        self.load_faiss()


loader = ModelLoader()
