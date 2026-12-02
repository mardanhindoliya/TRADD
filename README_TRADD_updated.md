# TRADD

### Temporal Reliability-Aware Deepfake Detection

TRADD is a deepfake video detection framework that combines **spatial**,
**frequency-domain**, and **temporal** information to classify videos as
**REAL** or **FAKE**. It also includes a reliability-aware decision
mechanism that can abstain from making a prediction when confidence is
insufficient.

The project compares three model configurations: an RGB baseline, an
RGB + DCT hybrid model, and an RGB + DCT + GRU temporal model.

------------------------------------------------------------------------

## 1. Project Overview

The framework investigates whether combining different types of
information can improve deepfake detection.

### Model components

-   **Spatial feature extraction (RGB):** MobileNetV3 Small extracts
    visual features from face frames. This branch learns
    appearance-based patterns such as facial details and visual
    inconsistencies.
-   **Frequency feature extraction (DCT):** The Discrete Cosine
    Transform (DCT) represents image information in the frequency
    domain. The frequency branch is intended to capture
    manipulation-related patterns that may not be as apparent in
    ordinary RGB images.
-   **Temporal modelling (GRU):** A Gated Recurrent Unit (GRU) processes
    a sequence of frame-level features to learn how visual information
    changes across a video.

### Compared configurations

  -----------------------------------------------------------------------
  Configuration           What it uses            Purpose
  ----------------------- ----------------------- -----------------------
  **RGB**                 MobileNetV3 spatial     Baseline for
                          features                frame-level visual
                                                  information

  **RGB + DCT**           RGB spatial features +  Tests whether frequency
                          DCT frequency features  information adds value

  **RGB + DCT + GRU**     RGB + DCT features +    Tests whether temporal
                          GRU sequence modelling  modelling improves
                                                  video-level
                                                  classification
  -----------------------------------------------------------------------

The three configurations are compared using the same reported evaluation
metrics. The GRU configuration adds temporal modelling to the combined
spatial and frequency representation.

------------------------------------------------------------------------

## 2. Dataset

Experiments were conducted using **FaceForensics++ (c23)**.

  Dataset detail        Count
  ------------------- -------
  Total videos            500
  Real videos             100
  Fake videos             400
  Frames per video         10
  Training videos         300
  Validation videos       100
  Testing videos          100

The dataset is not included in this repository. Users must obtain
FaceForensics++ separately and configure the dataset paths for their
environment.

------------------------------------------------------------------------

## 3. Experimental Results

The following table reports the latest model comparison results.

  --------------------------------------------------------------------------------------------------------------
  Model       Validation     Test AUC   Threshold       Test     Balanced    Precision       Recall     Macro F1
                     AUC                            Accuracy     Accuracy                           
  --------- ------------ ------------ ----------- ---------- ------------ ------------ ------------ ------------
  **RGB**         0.8125   **0.8594**        0.78       0.75       0.8062   **0.9661**       0.7125       0.7052

  **RGB +         0.8175       0.8562        0.67       0.85   **0.8312**       0.9452       0.8625       0.7914
  DCT**                                                                                             

  **RGB +     **0.8219**       0.8538        0.55   **0.87**       0.8062       0.9241   **0.9125**   **0.8006**
  DCT +                                                                                             
  GRU**                                                                                             
  --------------------------------------------------------------------------------------------------------------

### Interpretation

-   **RGB baseline:** It achieved the highest test ROC-AUC (0.8594) and
    precision (0.9661). This indicates strong ranking performance and
    high precision at its selected threshold, but its recall was lower
    than the other configurations.
-   **RGB + DCT:** It achieved the highest balanced accuracy (0.8312).
    Its precision and recall were comparatively balanced, suggesting
    that the frequency branch contributed useful information alongside
    RGB features.
-   **RGB + DCT + GRU:** It achieved the highest test accuracy (0.87),
    recall (0.9125), and macro F1 (0.8006). It detected more fake
    examples at the selected threshold, although its precision and
    balanced accuracy were below those of RGB + DCT.

### Overall observation

There is no single model that leads on every metric. RGB has the highest
test AUC, RGB + DCT has the highest balanced accuracy, and RGB + DCT +
GRU has the highest accuracy, recall, and macro F1.

The test AUC values are close (0.8538--0.8594), so the results do not
establish a large improvement in ranking performance from adding DCT or
GRU. The selected thresholds also differ across models; therefore,
threshold-dependent metrics should be interpreted with that difference
in mind. The test set contains 100 videos, so each individual prediction
can noticeably affect the reported percentages. Further evaluation with
multiple random seeds and external datasets would be useful to assess
generalisation.

------------------------------------------------------------------------

## 4. Reliability-Aware Prediction

TRADD includes a class-wise thresholding mechanism designed to support
**selective prediction**.

Instead of forcing a REAL or FAKE label for every video, the mechanism
can return **UNCERTAIN** when the prediction does not meet the selected
confidence requirements.

The intended workflow is:

1.  Generate class probabilities from the model.
2.  Select class-specific decision thresholds using validation data.
3.  Apply those thresholds during evaluation or inference.
4.  Return REAL or FAKE when the corresponding decision rule is met;
    otherwise abstain with UNCERTAIN.
5.  Report coverage and selective performance to show the trade-off
    between the number of predictions made and their accuracy.

The thresholds are selected using validation data. This mechanism should
be understood as a selective-prediction approach, **not as proof that
model probabilities are calibrated or that uncertainty is formally
guaranteed**. Reliability metrics should be reported from the latest
generated evaluation files rather than copied from older experiments.

------------------------------------------------------------------------

## 5. Technologies Used

-   Python
-   PyTorch
-   OpenCV
-   NumPy
-   Pandas
-   Matplotlib
-   Scikit-learn
-   MobileNetV3 Small
-   Discrete Cosine Transform (DCT)
-   Gated Recurrent Unit (GRU)

------------------------------------------------------------------------

## 6. Project Structure

The repository structure may evolve as the project is developed. The
following is the intended high-level organisation:

``` text
TRADD/
├── datasets/
├── models/
├── final_models/
├── notebook/
├── src/
│   ├── models/
│   ├── training/
│   └── evaluation/
├── results/
│   ├── figures/
│   └── tables/
├── reports/
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
```

------------------------------------------------------------------------

## 7. Reproducibility and Notes

-   The dataset is not bundled with this repository.
-   Configure dataset and output paths to match your local or Colab
    environment.
-   Install the required packages listed in `requirements.txt`.
-   Run the notebook or training scripts in the intended order.
-   Keep validation-based threshold selection separate from final test
    evaluation.
-   The metrics in this README describe the reported experiment. Re-run
    the evaluation pipeline if the dataset split, preprocessing,
    checkpoint, or model configuration changes.

------------------------------------------------------------------------

## 8. Conclusion

The experiments show that the three configurations offer different
trade-offs. The RGB baseline achieved the highest test AUC, the RGB +
DCT model achieved the highest balanced accuracy, and the RGB + DCT +
GRU model achieved the highest accuracy, recall, and macro F1 in the
reported comparison.

These findings support further investigation of spatial,
frequency-domain, and temporal information for deepfake detection.
However, the close AUC values and the limited test-set size mean that
additional experiments are needed before claiming that one configuration
is consistently superior.
