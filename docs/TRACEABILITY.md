# Traceability and scope

The root portfolio package is an independently authored reconstruction. The separate ml-research and backend-fastapi directories now contain sanitized source-derived research and inference code. Original artifacts remain private.

| Observed original behavior | Public implementation | Status |
|---|---|---|
| YOLO best confidence ROI, clipped box, 224px resize | vision.crop_roi / ImagePipeline | Reconstructed; detector weights absent |
| RGB and ImageNet normalization | vision.preprocess | Reconstructed |
| ResNet50, linear + batch normalization, 512D L2 | vision.PalmEncoder | Reconstructed; trained checkpoint absent |
| ArcFace-named encoder checkpoint | optional local encoder loading | Independent ArcFace texture-training example added; original training not reproduced |
| 20 images and mean normalized template | matching.build_template | Reconstructed; rejects invalid vectors |
| FAISS flat inner product | matching.Gallery | Optional FAISS; NumPy reference |
| Top-K 5 and 0.80 decision | matching.Gallery | Research defaults, not calibrated |
| FastAPI enroll/verify endpoints | api.py | Synthetic read-only API, not original service |
| Persistent gallery and mobile integration | excluded | Privacy and scope |

The original private code was reviewed for architectural behavior. The source-only training notebook has now been retrieved and restored with historical outputs, identifiers and private metadata removed. No claim of reproduced classification accuracy, identification accuracy, FAR or FRR is made. See [research provenance](../ml-research/PROVENANCE.md).

The new backbone factories, synthetic evaluation, notebooks and training loop are independently authored experiments, not copies of private artifacts.
