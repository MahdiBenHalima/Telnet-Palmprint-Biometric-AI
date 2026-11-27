"""Deterministic artificial vectors, not images or learned biometric features."""
import numpy as np
from .matching import Gallery, build_template

def synthetic_gallery(backend="numpy"):
    rng = np.random.default_rng(42)
    centers = np.eye(512,dtype=np.float32)[:3]
    templates = [build_template(c + rng.normal(0,.005,(20,512))) for c in centers]
    return Gallery(["synthetic-A","synthetic-B","synthetic-C"],templates,backend)

def run():
    gallery = synthetic_gallery()
    known = np.eye(512)[0]
    unknown = np.eye(512)[10]
    return {"mode":"synthetic_vectors_only","known":gallery.decide(known),"unknown":gallery.decide(unknown)}

if __name__ == "__main__":
    import json
    print(json.dumps(run(),indent=2))
