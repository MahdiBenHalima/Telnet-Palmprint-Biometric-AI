from pydantic import BaseModel


class HealthResponse(BaseModel):

    status: str

    yolo: bool

    embedding: bool

    faiss: bool
