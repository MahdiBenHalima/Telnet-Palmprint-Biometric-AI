from pydantic import BaseModel


class EnrollmentResponse(BaseModel):

    success: bool

    faissId: int

    imagesUsed: int

    message: str
