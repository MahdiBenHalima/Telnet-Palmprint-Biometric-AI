# Reproducible research workflow

This expansion is independently authored, inspired by the architecture of the original internship. No original source, notebook, checkpoint or biometric record is included.

1. Install core and test dependencies with pip install -e '.[test]'.
2. Run python -m palmprint_ai.demo and python -m palmprint_ai.evaluation.
3. Install optional vision dependencies with pip install -e '.[vision,test]'.
4. Run python -m palmprint_ai.train_synthetic --epochs 2.
5. Optionally select resnet50, convnext_tiny or vit_b_16. These are untrained research alternatives, not reproduced internship models.

The evaluation uses seeded artificial 512-dimensional vectors, independent enrollment and probe draws, and unknown-class probes. The threshold sweep is illustrative; it is not a calibrated operating threshold. The image training example uses geometric textures, not palm images. Texture classification accuracy is not biometric accuracy. The optional preexisting image adapter is local-only and requires independently authorized weights.

The Docker image exposes the existing synthetic demonstration API. It does not implement access control or real identity enrollment.
