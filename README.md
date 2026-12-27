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

Open `Untitled.ipynb` in Jupyter. For training and evaluation, place the original dataset (`neo (3).csv`) in the notebook directory. The dataset was not included with the supplied files.

The saved model is a joblib-serialized scikit-learn pipeline. Only load pickle/joblib files that you trust.

## Limitations

This is an educational machine learning classification project. The model's classification scores are not collision probabilities or official astronomical risk assessments.
