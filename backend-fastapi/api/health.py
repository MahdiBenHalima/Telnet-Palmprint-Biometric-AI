from fastapi import APIRouter

from core.model_loader import loader


router = APIRouter(
    prefix="/api",
    tags=["Health"]
)


@router.get("/health")
def health():

    return {

        "status": "UP",

        "device": str(loader.device),

        "yoloLoaded": loader.yolo_model is not None,

        "embeddingLoaded": loader.embedding_model is not None,

        "faissLoaded": loader.faiss_index is not None,

        "templates": loader.faiss_index.ntotal
        if loader.faiss_index is not None
        else 0

    }
