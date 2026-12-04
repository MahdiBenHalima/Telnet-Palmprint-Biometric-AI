from core.config import CFG
from services.faiss_service import faiss_service


class VerificationService:

    def verify(self, image_path):

        results = faiss_service.search_person(

            image_path=image_path,

            top_k=1

        )

        if not results:

            return {

                "success": False,

                "personCode": None,

                "similarity": 0.0,

                "granted": False,

                "message": "Palm not detected."

            }

        best = results[0]

        similarity = float(best["similarity"])

        granted = similarity >= CFG.VERIFY_THRESHOLD

        return {

            "success": True,

            "personCode": best["personCode"],

            "similarity": round(similarity, 4),

            "granted": granted,

            "message":

                "ACCESS GRANTED"

                if granted

                else

                "ACCESS DENIED"

        }


verification_service = VerificationService()
