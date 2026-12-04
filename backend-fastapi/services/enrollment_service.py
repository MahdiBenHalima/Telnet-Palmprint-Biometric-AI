import numpy as np
import faiss

from core.config import CFG
from core.model_loader import loader
from services.embedding_service import embedding_service
from services.template_service import template_service


class EnrollmentService:

    def enroll(
            self,
            person_code: str,
            image_paths: list
    ):

        if len(image_paths) != CFG.NUM_ENROLL_IMAGES:
            raise ValueError(
                f"{CFG.NUM_ENROLL_IMAGES} images are required."
            )

        if not person_code.strip() or len(person_code) > 128:
            raise ValueError('Use a nonempty pseudonymous identifier.')
        embeddings = []

        for image_path in image_paths:

            embedding = embedding_service.image_to_embedding(
                image_path
            )

            if embedding is not None:
                embeddings.append(
                    embedding.squeeze()
                )

        if len(embeddings) != CFG.NUM_ENROLL_IMAGES:
            raise ValueError(
                "Palm was not detected in all images."
            )

        # =====================================================
        # CREATE TEMPLATE
        # =====================================================

        template = template_service.create_template(
            embeddings
        )

        # =====================================================
        # UPDATE GALLERY EMBEDDINGS
        # =====================================================

        loader.gallery_embeddings = np.vstack([
            loader.gallery_embeddings,
            template
        ]).astype(np.float32)

        np.save(
            CFG.GALLERY_EMBEDDINGS,
            loader.gallery_embeddings
        )

        # =====================================================
        # UPDATE GALLERY LABELS
        # =====================================================

        loader.gallery_labels = np.append(
            loader.gallery_labels,
            person_code
        )

        np.save(
            CFG.GALLERY_LABELS,
            loader.gallery_labels
        )

        # =====================================================
        # REBUILD FAISS
        # =====================================================

        embeddings_copy = loader.gallery_embeddings.copy()

        faiss.normalize_L2(
            embeddings_copy
        )

        loader.faiss_index = faiss.IndexFlatIP(
            CFG.EMBEDDING_DIM
        )

        loader.faiss_index.add(
            embeddings_copy
        )

        return {

            "success": True,

            "personCode": person_code,

            "imagesUsed": len(embeddings),

            "totalTemplates": loader.faiss_index.ntotal,

            "message": "Enrollment completed successfully."

        }


enrollment_service = EnrollmentService()
