# Project Sentinel — Hazardous Asteroid Prediction AI

A supervised machine learning project that classifies near-Earth asteroid observations as potentially hazardous or non-hazardous using physical and encounter-related features.

## Project overview

- Explores 90,836 observations spanning 27,423 unique asteroid IDs.
- Compares Logistic Regression, Decision Tree and Random Forest pipelines.
- Uses stratified group-aware splitting by asteroid ID to keep repeated observations of the same asteroid out of both training and test partitions.
- Uses median imputation, class-weighted classifiers and validation-based threshold selection.
- Analyzes Random Forest feature importance and includes a prediction function in the notebook.

## Evaluation

The saved notebook reports the following results for the final Random Forest on the held-out test partition at the validation-selected threshold of 0.1:

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.9002 |
| Recall | 84.75% |
| Precision | 29.48% |
| F1 score | 0.4375 |

The lower classification threshold prioritizes identifying potentially hazardous observations, with a trade-off in false positives. Results are from the supplied notebook and have not been independently reproduced here.

## Inputs

- Estimated minimum diameter
- Relative velocity
- Miss distance
- Absolute magnitude

## Getting started

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Open [`Untitled.ipynb`](Untitled.ipynb) in Jupyter. For training and evaluation, place the original dataset (`neo (3).csv`) in the notebook directory. The dataset was not included with the supplied files.

## Pretrained model

The original 161 MiB pretrained Random Forest pipeline is stored as a losslessly compressed archive in 12 numbered parts under [`model/parts/`](model/parts/). After cloning the repository, run:

```bash
python restore_model.py
```

This restores `hazardous_asteroid_model.pkl` in the repository root and verifies its SHA-256 checksum. No retraining or external download is needed. The saved model is a joblib-serialized scikit-learn 1.7.2 pipeline.

To load the restored model:

```python
import joblib
import pandas as pd

model = joblib.load("hazardous_asteroid_model.pkl")
observation = pd.DataFrame([{
    "est_diameter_min": 0.5,
    "relative_velocity": 45000,
    "miss_distance": 30000000,
    "absolute_magnitude": 22
}])
score = model.predict_proba(observation)[0, 1]
label = "Potentially Hazardous" if score >= 0.1 else "Non-Hazardous"
print(label, score)
```

Only load pickle/joblib files that you trust.

## Limitations

This is an educational machine learning classification project. The model's classification scores are not collision probabilities or official astronomical risk assessments.
