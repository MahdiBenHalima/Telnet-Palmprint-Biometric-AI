from core.config import CFG
from core.model_loader import loader
from services.embedding_service import embedding_service


class FaissService:

    def search_person(
            self,
            image_path,
            top_k=CFG.TOP_K
    ):

        if loader.faiss_index is None:
            return []

        if loader.faiss_index.ntotal == 0:
            return []

        embedding = embedding_service.image_to_embedding(
            image_path
        )

        if embedding is None:
            return []

        similarities, indices = loader.faiss_index.search(
            embedding,
            top_k
        )

        results = []

        for rank in range(top_k):

            idx = int(indices[0][rank])

            if idx < 0:
                continue

            similarity = float(similarities[0][rank])

            label = str(loader.gallery_labels[idx])

            results.append({

                "rank": rank + 1,

                "galleryIndex": idx,

                "personCode": label,

                "similarity": similarity

            })

        return results


faiss_service = FaissService()
