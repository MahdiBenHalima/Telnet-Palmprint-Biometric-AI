# Palmprint Biometric AI

Independent AI engineering portfolio inspired by a two-month TELNET internship in computer vision and palmprint recognition.

[![CI](https://github.com/MahdiBenHalima/Telnet-Palmprint-Biometric-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiBenHalima/Telnet-Palmprint-Biometric-AI/actions/workflows/ci.yml)

## Overview

A modular reconstruction of the AI pipeline: palm region localization, image preprocessing, deep feature extraction, biometric template aggregation and vector similarity search. The public repository intentionally excludes original proprietary code, trained weights, real biometric images and identity galleries. It provides executable synthetic-vector demonstrations and optional local image inference adapters.

## Architecture

```mermaid
flowchart TD
 A[Input image] --> B[YOLO detection]
 B --> C[Highest-confidence ROI]
 C --> D[224x224 RGB and ImageNet normalization]
 D --> E[ResNet50 encoder]
 E --> F[512D L2 normalized embedding]
 F --> G[FAISS or NumPy cosine search]
 H[20 enrollment embeddings] --> I[Mean and L2 normalize]
 I --> G
 G --> J[Top-K ranking and threshold decision]
```

## Technical design

| Component | Design |
|---|---|
| Detection | YOLO adapter, confidence 0.10, IoU 0.45 |
| ROI | Highest-confidence detection, clipped bounding box |
| Input | 224 × 224 RGB, ImageNet normalization |
| Encoder | ResNet50, linear projection, BatchNorm, 512 dimensions |
| Metric learning | Original runtime expects an ArcFace-named checkpoint; training not reproduced |
| Enrollment | 20 embeddings, normalized mean template |
| Matching | FAISS IndexFlatIP or NumPy exact cosine reference |
| Retrieval | Top-5 default; Top-1 decision |
| Threshold | 0.80 historical research setting, not calibrated |
| API | FastAPI, synthetic read-only demonstration |

## Quick start

Python 3.11 recommended.

```bash
python -m venv .venv
# Activate the environment for your operating system.
pip install -e ".[test]"
python -m palmprint_ai.demo
pytest -q
uvicorn palmprint_ai.api:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000/docs or GET /demo/recognition. The deterministic demonstration compares artificial known and unknown vectors. It does not identify people or measure recognition accuracy.

## Optional image pipeline

```bash
pip install -e ".[vision,test]"
```

Use only trusted, authorized local detector and encoder weights. The encoder is randomly initialized unless a compatible checkpoint is loaded. No checkpoint is supplied.

```python
from palmprint_ai.vision import ImagePipeline
import cv2

pipeline = ImagePipeline("local_detector.pt", "local_encoder.pth")
embedding = pipeline.embed(cv2.imread("authorized_local_image.png"))
```

## Repository layout

```text
src/palmprint_ai/
  vision.py      # ROI, preprocessing, encoder, inference adapter
  matching.py    # normalization, template aggregation, ranking
  demo.py        # deterministic synthetic vectors
  api.py         # local FastAPI demonstration
tests/           # core and optional vision tests
docs/            # traceability, evaluation, security
.github/workflows/ci.yml
pyproject.toml
```

## Quality and evaluation

CI is configured for core tests and optional CPU vision dependencies. Tests check template normalization, malformed vectors, ranking, threshold behavior, API responses, ROI clipping, encoder shape and FAISS parity. Consult the Actions tab for actual run status.

The original training notebook and trained artifacts were not available for verification. No real-world rank-1 accuracy, classification accuracy, FAR, FRR or EER is claimed. Synthetic checks are not biometric performance measurements.

- [Traceability and implementation scope](docs/TRACEABILITY.md)
- [Evaluation protocol and limitations](docs/EVALUATION.md)
- [Privacy and security notice](docs/SECURITY_NOTICE.md)

## Professional context

Mahdi Ben Halima — ICT engineering student, Cloud Computing, ENET'Com. This portfolio highlights computer vision, deep learning inference, metric-learning concepts, vector retrieval and AI service engineering. It is an independent demonstration, not an official TELNET product or production access-control system.
