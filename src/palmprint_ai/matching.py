"""Normalized vector matching and enrollment; no real biometric data."""
from dataclasses import dataclass
import numpy as np

DIMENSION = 512
ENROLLMENT_COUNT = 20

def unit_rows(values):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != DIMENSION or not len(x):
        raise ValueError("Expected nonempty matrix with 512 columns")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite embedding")
    norms = np.linalg.norm(x.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero embedding")
    return (x / norms).astype(np.float32)

def build_template(values):
    x = unit_rows(values)
    if len(x) != ENROLLMENT_COUNT:
        raise ValueError("Exactly 20 embeddings required")
    return unit_rows(x.mean(axis=0))[0]

@dataclass(frozen=True)
class Match:
    label: str
    similarity: float

class Gallery:
    def __init__(self, labels, embeddings, backend="numpy"):
        self.labels = tuple(labels)
        self.vectors = unit_rows(embeddings)
        if len(self.labels) != len(self.vectors) or len(set(self.labels)) != len(self.labels):
            raise ValueError("Gallery requires one unique label per vector")
        if backend not in ("numpy", "faiss"):
            raise ValueError("Unknown backend")
        self.index = None
        if backend == "faiss":
            import faiss
            self.index = faiss.IndexFlatIP(DIMENSION)
            self.index.add(self.vectors)

    def search(self, query, k=5):
        q = unit_rows(query)
        if len(q) != 1 or k < 1:
            raise ValueError("Expected one query and positive k")
        k = min(k, len(self.labels))
        if self.index is not None:
            scores, ids = self.index.search(q, k)
            return [Match(self.labels[int(i)], float(np.clip(s,-1,1))) for s,i in zip(scores[0],ids[0])]
        scores = self.vectors @ q[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [Match(self.labels[int(i)], float(np.clip(scores[i],-1,1))) for i in order]

    def decide(self, query, threshold=0.80):
        if not -1 <= threshold <= 1:
            raise ValueError("Invalid cosine threshold")
        best = self.search(query, 1)[0]
        return {"label": best.label if best.similarity >= threshold else None,
                "similarity": best.similarity, "accepted": best.similarity >= threshold}
