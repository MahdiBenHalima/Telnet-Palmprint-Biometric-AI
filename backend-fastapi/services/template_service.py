import numpy as np


class TemplateService:

    # ---------------------------------------------------------

    def create_template(
            self,
            embeddings: list[np.ndarray]
    ) -> np.ndarray:

        if len(embeddings) == 0:
            raise ValueError("No embeddings provided.")

        embeddings = np.vstack(embeddings)

        if not np.isfinite(embeddings).all() or np.any(np.linalg.norm(embeddings, axis=1) == 0):
            raise ValueError('Invalid embedding vectors.')

        template = np.mean(
            embeddings,
            axis=0,
            keepdims=True
        )

        norm = np.linalg.norm(template)

        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('Invalid template norm.')
        template = template / norm

        return template.astype(np.float32)

    # ---------------------------------------------------------

    def similarity(
            self,
            embedding: np.ndarray,
            template: np.ndarray
    ) -> float:

        if not np.isfinite(embedding).all() or not np.isfinite(template).all() or np.linalg.norm(embedding) == 0 or np.linalg.norm(template) == 0:
            raise ValueError('Invalid similarity vectors.')
        embedding = embedding / np.linalg.norm(embedding)

        template = template / np.linalg.norm(template)

        similarity = np.dot(
            embedding.flatten(),
            template.flatten()
        )

        return float(similarity)


template_service = TemplateService()
