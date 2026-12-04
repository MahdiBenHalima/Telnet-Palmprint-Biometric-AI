from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from services.storage_service import storage_service
from services.enrollment_service import enrollment_service

router = APIRouter(
    prefix="/api",
    tags=["Enrollment"]
)


@router.post("/enroll")
async def enroll(

        personCode: str = Form(...),

        files: list[UploadFile] = File(...)

):

    image_paths = []

    try:

        image_paths = await storage_service.save_images(files)

        return enrollment_service.enroll(

            person_code=personCode,

            image_paths=image_paths

        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail='Request could not be processed.'
        )

    finally:

        storage_service.delete_images(image_paths)
