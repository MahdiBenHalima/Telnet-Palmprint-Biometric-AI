from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.enroll import router as enroll_router
from api.verify import router as verify_router
from api.health import router as health_router

from core.config import CFG
from core.init_project import initialize_project
from core.model_loader import loader
from core.seed import set_seed


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("=" * 60)
    print("Starting Palm Recognition API...")
    print("=" * 60)

    set_seed()

    initialize_project()

    loader.load_all()

    print(f"Device              : {CFG.DEVICE}")
    print(f"YOLO Model          : {CFG.YOLO_MODEL}")
    print(f"Embedding Model     : {CFG.EMBEDDING_MODEL}")
    print(f"Templates Loaded    : {loader.faiss_index.ntotal}")

    print("=" * 60)
    print("API Ready.")
    print("=" * 60)

    yield

    print("=" * 60)
    print("Stopping API...")
    print("=" * 60)


app = FastAPI(

    title=CFG.PROJECT_NAME,

    version=CFG.VERSION,

    lifespan=lifespan

)

app.add_middleware(

    CORSMiddleware,

    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],

    allow_credentials=False,

    allow_methods=["*"],

    allow_headers=["*"]

)

app.include_router(health_router)

app.include_router(enroll_router)

app.include_router(verify_router)


@app.get("/")
def root():

    return {

        "application": CFG.PROJECT_NAME,

        "version": CFG.VERSION,

        "status": "Running"

    }
