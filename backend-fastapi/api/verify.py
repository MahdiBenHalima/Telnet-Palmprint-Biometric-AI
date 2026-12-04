from fastapi import APIRouter
from fastapi import UploadFile
from fastapi import File
from fastapi import HTTPException

from services.storage_service import storage_service
from services.verification_service import verification_service


router = APIRouter(
    prefix="/api",
    tags=["Verification"]
)


@router.post("/verify")
async def verify(
        file: UploadFile = File(...)
):

    image_path = None

    try:

        image_path = await storage_service.save_image(file)

        result = verification_service.verify(
            image_path=image_path
        )

        return result

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail='Request could not be processed.'
        )

    finally:

        if image_path is not None:
            storage_service.delete_image(image_path)
