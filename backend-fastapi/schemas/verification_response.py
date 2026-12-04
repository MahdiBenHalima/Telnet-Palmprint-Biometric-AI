from pydantic import BaseModel


class VerificationResponse(BaseModel):

    success: bool

    personId: int | None = None

    personCode: str | None = None

    fullName: str | None = None

    similarity: float | None = None

    granted: bool | None = None

    message: str
