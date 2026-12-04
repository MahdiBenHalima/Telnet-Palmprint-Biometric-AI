from dataclasses import dataclass
from pathlib import Path
import torch
import os


@dataclass(frozen=True)
class Config:

    PROJECT_NAME = "Palmprint Recognition API"
    VERSION = "1.0.0"

    BASE_DIR = Path(os.environ.get("PALMPRINT_WORKSPACE", str(Path(__file__).resolve().parent.parent))).resolve()



    STORAGE_DIR = BASE_DIR / "storage"

    IMAGES_DIR = STORAGE_DIR / "images"
    TEMP_DIR = STORAGE_DIR / "temp"



    MODELS_DIR = BASE_DIR / "models"
    CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"

    YOLO_MODEL = MODELS_DIR / "best.pt"

    EMBEDDING_MODEL = CHECKPOINTS_DIR / "embedding_model_arcface.pth"

    ARCFACE_HEAD = CHECKPOINTS_DIR / "arcface_head.pth"



    RESULTS_DIR = BASE_DIR / "results"

    EMBEDDINGS_DIR = RESULTS_DIR / "embeddings"

    GALLERY_EMBEDDINGS = (
        EMBEDDINGS_DIR / "gallery_embeddings_updated.npy"
    )

    GALLERY_LABELS = (
        EMBEDDINGS_DIR / "gallery_labels_updated.npy"
    )


    BACKBONE = "resnet50"

    IMAGE_SIZE = 224

    EMBEDDING_DIM = 512



    NUM_ENROLL_IMAGES = int(os.environ.get('PALMPRINT_ENROLL_IMAGES', '20'))



    YOLO_CONFIDENCE = 0.10

    YOLO_IOU = 0.45



    TOP_K = 5


    VERIFY_THRESHOLD = float(os.environ.get('PALMPRINT_VERIFY_THRESHOLD', '0.80'))



    ALLOWED_EXTENSIONS = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    )


    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


CFG = Config()
