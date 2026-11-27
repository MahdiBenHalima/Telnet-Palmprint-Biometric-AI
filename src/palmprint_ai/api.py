"""Local demonstration API; not an authentication service."""
from fastapi import FastAPI
from .demo import run

app = FastAPI(title="Palmprint AI portfolio",version="0.1.0")

@app.get("/health")
def health():
    return {"status":"ok","mode":"synthetic_vectors_only"}

@app.get("/demo/recognition")
def recognition():
    return run()
