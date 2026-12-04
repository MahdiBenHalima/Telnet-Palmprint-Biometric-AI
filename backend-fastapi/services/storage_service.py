import shutil
import uuid
from pathlib import Path

from fastapi import UploadFile

from core.config import CFG


class StorageService:

    # ==========================================================
    # SAVE ONE IMAGE
    # ==========================================================

    async def save_image(
            self,
            file: UploadFile
    ) -> Path:

        suffix = Path(file.filename or '').suffix.lower()

        if suffix not in CFG.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file : {suffix}"
            )

        filename = f"{uuid.uuid4().hex}{suffix}"

        destination = CFG.TEMP_DIR / filename

        try:
            with open(destination, 'wb') as buffer:
                shutil.copyfileobj(file.file, buffer)
        except Exception:
            destination.unlink(missing_ok=True)
            raise

        return destination

    # ==========================================================
    # SAVE MULTIPLE IMAGES
    # ==========================================================

    async def save_images(
            self,
            files: list[UploadFile]
    ) -> list[Path]:

        paths = []

        try:
            for file in files:
                path = await self.save_image(file)
                paths.append(path)
        except Exception:
            self.delete_images(paths)
            raise

        return paths

    # ==========================================================
    # DELETE ONE IMAGE
    # ==========================================================

    def delete_image(
            self,
            path: Path
    ):

        if path.exists():

            path.unlink()

    # ==========================================================
    # DELETE MULTIPLE IMAGES
    # ==========================================================

    def delete_images(
            self,
            paths: list[Path]
    ):

        for path in paths:

            self.delete_image(path)


storage_service = StorageService()
