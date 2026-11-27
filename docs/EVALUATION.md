# Evaluation protocol

The synthetic tests verify normalization, template averaging, vector ranking, threshold decisions and API behavior. They do not measure palmprint recognition accuracy. Optional tests verify ROI clipping, input tensor and encoder shape and NumPy/FAISS agreement.

A real evaluation requires authorized data, independent enrollment/probe splits, subject-disjoint training and evaluation where appropriate, threshold selection on validation data only, and final reporting of rank-1/rank-k, FAR/FRR, EER and operating-point confidence intervals. Include dataset and split details, checkpoint provenance and failure-to-acquire rate. No trained artifacts or real metrics are available in this public version.
