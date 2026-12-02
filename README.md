# Palmprint Biometric AI
### Computer Vision, Deep Embeddings & Vector Similarity Search

**AI Engineering · Deep Learning · Biometric Recognition · Model Inference**

[![CI](https://github.com/MahdiBenHalima/Telnet-Palmprint-Biometric-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiBenHalima/Telnet-Palmprint-Biometric-AI/actions/workflows/ci.yml)

During my two-month engineering internship at **TELNET**, I worked on a palmprint recognition system combining image localization, deep feature extraction and biometric similarity search within a web and mobile application architecture.

This repository is an independently authored reconstruction of the AI pipeline, based on the technical behavior of the internship implementation. It focuses on **computer vision and AI service engineering**, not the full business application. Original proprietary source, real biometric records and trained checkpoints are not distributed.

---

## At a glance

| AI capability | Implementation | Purpose |
| --- | --- | --- |
| Palm localization | YOLO adapter · OpenCV | Locate the palm region of interest (ROI) |
| Image preprocessing | 224 × 224 RGB · ImageNet normalization | Standardize encoder input |
| Deep feature extraction | PyTorch · ResNet50 · Linear projection · BatchNorm | Generate a 512-dimensional representation |
| Metric learning | Independent ArcFace training example on artificial textures | Demonstrate angular-margin training without private data |
| Template aggregation | Mean of 20 normalized embeddings · L2 normalization | Represent multiple enrollment samples |
| Vector retrieval | FAISS IndexFlatIP · NumPy reference | Exact cosine-similarity ranking |
| Recognition decision | Top-K search · Configurable threshold | Demonstrate acceptance and rejection logic |
| AI service | FastAPI · Automated tests · GitHub Actions | Expose and validate a reproducible local demo |

**Tech stack:** Python · PyTorch · torchvision · OpenCV · Ultralytics YOLO · NumPy · FAISS · FastAPI · pytest · GitHub Actions

## 1. System architecture

```mermaid
flowchart TD
    A["Palm image (authorized local input)"] --> B["YOLO palm detection"]
    B --> C["Highest-confidence bounding box"]
    C --> D["ROI clipping and 224 × 224 RGB preprocessing"]
    D --> E["ResNet50 + linear projection + BatchNorm"]
    E --> F["512D L2-normalized embedding"]
    F --> G["Enrollment: aggregate 20 embeddings"]
    F --> H["Probe embedding"]
    G --> I["Normalized gallery templates"]
    I --> J["FAISS / NumPy exact cosine search"]
    H --> J
    J --> K["Top-K ranking and threshold decision"]
```

The image inference adapter requires authorized detector and encoder weights. The default executable demonstration bypasses image inference and uses deterministic artificial vectors to exercise the actual template and matching code. The public FastAPI application exposes that synthetic demonstration only.

## 2. My technical contributions

### Internship scope

- Worked on palm region detection, extraction and image preprocessing for biometric recognition.
- Explored deep learning feature extraction and representation learning, including ResNet-based encoders and ArcFace-related metric-learning methods.
- Integrated embedding generation and FAISS-based similarity retrieval into the AI inference workflow.
- Contributed to the integration of AI capabilities through FastAPI within a broader application architecture.

The original project also explored ConvNeXt and Transformer architectures, according to its documentation. Optional untrained ConvNeXt and ViT backbones are provided for new experiments on artificial textures; original comparative performance is not reproduced.

### Public engineering reconstruction

- Reconstructed the ROI extraction and image normalization pipeline with optional YOLO and PyTorch adapters.
- Implemented validated 512-dimensional vector normalization, template aggregation and exact similarity ranking with NumPy and optional FAISS.
- Added deterministic fixtures, a local demonstration API, automated tests and continuous integration.
- Documented the correspondence to the original runtime, evaluation limitations and privacy boundaries.

## 3. Computer vision pipeline

The optional image pipeline selects the detection with the highest confidence, clips its bounding box to image boundaries and rejects empty or invalid regions. The ROI is resized to 224 × 224 pixels, converted from OpenCV BGR to RGB, scaled to [0, 1], and normalized using ImageNet channel statistics.

| Parameter | Implemented setting |
| --- | --- |
| YOLO confidence | 0.10 |
| YOLO IoU | 0.45 |
| ROI selection | Highest-confidence detection |
| Input tensor | 1 × 3 × 224 × 224 |
| RGB mean | 0.485, 0.456, 0.406 |
| RGB standard deviation | 0.229, 0.224, 0.225 |

These are implementation settings, not experimentally optimized operating points.

## 4. Deep learning and biometric representations

The encoder uses ResNet50 with its original classification layer replaced by a linear projection and batch normalization. Its output is L2-normalized.

```text
RGB tensor (N, 3, 224, 224)
            |
            v
      ResNet50 backbone
            |
            v
     Linear: 2048 -> 512
            |
            v
     Batch normalization
            |
            v
     L2 normalization
            |
            v
   Embedding (N, 512)
```

**Metric learning:** ArcFace introduces an additive angular margin during supervised training to encourage separation between identity classes. It is a training objective, not an additional inference-stage classifier. The original runtime references an ArcFace-named checkpoint; the training notebook and trained weights were unavailable for verification. This public implementation now includes an independently authored ArcFace head and training loop on generated geometric textures, plus the local checkpoint-loading interface. No pretrained recognition model is supplied.

An untrained encoder is useful for validating tensor shapes and numerical behavior, not recognition quality.

## 5. Biometric template and matching engine

### Enrollment

The template builder normalizes each of 20 input embeddings, averages them and normalizes the resulting vector again.

```text
e_i = z_i / ||z_i||_2
m   = (1/20) * sum(e_i)
t   = m / ||m||_2
```

Malformed, nonfinite and zero vectors are rejected. Gallery labels must be unique.

### Vector retrieval

For normalized probe q and template t, cosine similarity is the inner product:

```text
similarity(q, t) = q · t
```

The NumPy implementation provides an exact reference, while FAISS IndexFlatIP provides an optional exact inner-product index. The default search returns up to five candidates. The decision function compares the best candidate with a configurable threshold (default 0.80).

This is a historical research setting, **not a calibrated security threshold**. The ranking decision is one-to-many identification with rejection, not a separately validated one-to-one identity verification system.

## 6. Source code structure

```text
Telnet-Palmprint-Biometric-AI/
├── src/palmprint_ai/
│   ├── __init__.py
│   ├── vision.py        # ROI, preprocessing, encoder, local inference
│   ├── matching.py      # Normalization, templates and vector retrieval
│   ├── demo.py          # Deterministic artificial-vector demonstration
│   ├── api.py           # Local FastAPI endpoints
│   ├── synthetic.py     # Artificial vector and texture generation
│   ├── evaluation.py    # Rank-K and threshold sweep
│   ├── metric_learning.py # ArcFace head
│   ├── backbones.py     # ResNet50, ConvNeXt and ViT factories
│   └── train_synthetic.py # Reproducible texture training
├── notebooks/           # Three executable research examples
├── examples/
├── Dockerfile
├── tests/
│   ├── test_matching.py # Vector, ranking, decision and API tests
│   └── test_vision.py   # ROI, tensor, encoder and FAISS parity checks
├── docs/
│   ├── TRACEABILITY.md
│   ├── EVALUATION.md
│   └── SECURITY_NOTICE.md
├── .github/workflows/ci.yml
├── .gitignore
├── pyproject.toml
└── README.md
```

## 7. Running the project

**Requirements:** Python 3.10 or newer (3.11 recommended). No real biometric data, model downloads or GPU are needed for the default demonstration.

```bash
git clone https://github.com/MahdiBenHalima/Telnet-Palmprint-Biometric-AI.git
cd Telnet-Palmprint-Biometric-AI
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[test]"
python -m palmprint_ai.demo
pytest -q
```

The demonstration constructs three artificial gallery templates from seeded numerical vectors and exercises both a known-like probe and an unknown-like probe. Expected behavior: the first is accepted as synthetic-A, the second is rejected. These are controlled functional checks, not biometric accuracy measurements.

### Local API

```bash
uvicorn palmprint_ai.api:app --host 127.0.0.1 --port 8000
```

| Method | Route | Function |
| --- | --- | --- |
| GET | /health | Service status and synthetic-only mode |
| GET | /demo/recognition | Deterministic matching and rejection demonstration |
| GET | /docs | Interactive Swagger documentation |

```bash
curl http://127.0.0.1:8000/demo/recognition
```

The response contains mode, known and unknown fields; each decision includes label, similarity and accepted. The API has no image upload or enrollment endpoint and does not identify people.

### Optional local image inference

```bash
pip install -e ".[vision,test]"
```

Only use trusted, independently authorized checkpoints and consented local images. The detector and encoder files are mandatory for ImagePipeline; the encoder checkpoint must match the architecture.

```python
import cv2
from palmprint_ai.vision import ImagePipeline

pipeline = ImagePipeline("local_detector.pt", "local_encoder.pth")
image = cv2.imread("authorized_local_image.png")
if image is None:
    raise ValueError("Could not read image")
embedding = pipeline.embed(image)
if embedding is not None:
    print(embedding.shape)  # (512,)
```

No compatible trained checkpoints are supplied or claimed to have been validated with the public code.

## Reproducible research experiments

```bash
python -m palmprint_ai.evaluation --output evaluation.json
pip install -e '.[vision,test]'
python -m palmprint_ai.train_synthetic --epochs 2
```

Three notebooks cover ROI preprocessing, metric learning and synthetic retrieval evaluation. The optional backbone factory supports ResNet50, ConvNeXt Tiny and ViT-B/16 without downloading weights. Training uses artificial geometric textures, not biometric images. See [research workflow](docs/RESEARCH_WORKFLOW.md). Run the notebooks with a local Jupyter installation.

```bash
docker build -t palmprint-ai .
docker run --rm -p 127.0.0.1:8000:8000 palmprint-ai
```

## 8. Automated testing and continuous integration

GitHub Actions runs two jobs on pushes, pull requests and manual dispatch: core functionality and optional CPU vision dependencies.

| Validation area | Coverage |
| --- | --- |
| Embedding validation | Shape, nonfinite and zero vectors |
| Enrollment | Sample count and normalized template |
| Retrieval | Ranking, duplicate labels and Top-K bounds |
| Decision | Known-like acceptance and unknown-like rejection |
| API | Health and demo response |
| Computer vision | ROI clipping, missing detection and input tensor shape |
| Deep learning | Encoder output shape and finite values |
| Vector index | NumPy/FAISS agreement on a controlled fixture |

See [GitHub Actions](https://github.com/MahdiBenHalima/Telnet-Palmprint-Biometric-AI/actions) for actual run results. These checks validate software behavior, not trained detector performance, biometric accuracy or production readiness.

## 9. Experimental evaluation

A real biometric evaluation would require authorized datasets, documented training and evaluation partitions, separate enrollment and probe samples, and threshold calibration using validation data only.

| Metric | Meaning |
| --- | --- |
| Rank-1 / Rank-K | Correct identity retrieval within the first K candidates |
| FAR | False acceptance rate under a defined protocol |
| FRR | False rejection rate under a defined protocol |
| EER | Operating point where FAR and FRR are equal or approximately equal |
| Failure to acquire | Proportion of samples that cannot produce a usable template |

The original training artifacts and evaluation results were not available for independent verification. **No real-world accuracy, FAR, FRR, EER or latency result is asserted.** See [evaluation protocol](docs/EVALUATION.md) for the proposed validation methodology.

## 10. Traceability and responsible use

The public implementation reconstructs general AI methods observed in the private project rather than distributing its original source. See [implementation traceability](docs/TRACEABILITY.md) for the correspondence and exclusions.

- No original company code, personal palm images, real identity galleries, biometric templates or trained checkpoints are intentionally included.
- The original Spring Boot, Angular and Android application components are outside the public scope.
- The demonstration is not a production authentication or access-control system. Liveness detection, spoof resistance, secure template storage, access control and independent operational evaluation are outside its scope.
- Use only authorized models and data. Untrusted model checkpoints can pose security risks.

Read the [privacy and security notice](docs/SECURITY_NOTICE.md) before adapting the project.

---

**Author:** Mahdi Ben Halima — ICT Engineering, Cloud Computing, ENET'Com  
**Context:** Two-month engineering internship — TELNET  
**Focus:** Computer Vision · Deep Learning · Embedding Engineering · Vector Retrieval · AI Model Integration

Independent portfolio project; not an official TELNET product.
