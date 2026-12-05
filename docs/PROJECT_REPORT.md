# Project Report

**Title:** Credit Card Fraud Detection Using Machine Learning with Explainable AI and Real-Time Risk Monitoring

## Abstract

This project builds a complete fraud screening demonstration: exploratory analysis, a leakage-controlled training pipeline, comparison of supervised and unsupervised models, calibrated scoring with a configurable threshold, per-transaction explanations, risk bands, a REST API, SQLite persistence, drift monitoring and a dashboard. The experiments reported here use synthetic data, because the public European dataset was not reachable from the build environment. The numbers show that the system works end to end and are not evidence of real-world detection performance.

## 1. Introduction

Card fraud screening has two costs that pull against each other. A missed fraud loses money. A false alert delays a genuine customer and takes analyst time. Fraud is also very rare, so common habits such as reporting accuracy mislead. The project is organised around those facts.

## 2. Objectives

1. Prepare card transaction data without leaking information from evaluation sets.
2. Compare several algorithms with metrics suited to rare events.
3. Pick a model and threshold by a rule written down before looking at test results.
4. Explain individual decisions.
5. Deliver the model through an API and dashboard with history and monitoring.

## 3. Data

The target dataset is the ULB European card dataset (284,807 transactions, 492 fraud, features anonymised by PCA). The shipped run used a generator that produces the same columns: 60,000 rows including 120 exact duplicates, 360 fraud rows (0.600%), an imbalance of about 166 to 1, and no missing values. Components are heavy-tailed noise with decreasing scale. Fraud rows are shifted in V3, V4, V10, V11, V12, V14, V16 and V17 with varying strength, some barely at all, and a small share of legitimate rows are shifted too, so the classes overlap.

## 4. Exploratory analysis

The analysis covers types, missing values, duplicates, class balance, amount and time distributions, correlation, outliers and feature distributions. In the synthetic set the strongest linear correlations with the class are V17 (-0.171), V14 (-0.168) and V12 (-0.137). Amount has almost none (0.011), with a lower median for fraud (13.65 against 22.26) but a higher mean (89.50 against 64.56). These patterns were put there by the generator.

Outliers are not removed. In fraud data the unusual rows are often the cases of interest.

## 5. Method

**Splitting.** Duplicates are removed, then a stratified split gives 35,928 training, 11,976 validation and 11,976 test rows with 215, 72 and 72 fraud cases. Validation and test keep the natural class balance.

**Preprocessing.** Four engineered inputs are added or derived (amount, log amount, cyclic hour), followed by median imputation and robust scaling, all fitted on training data.

**Imbalance.** No resampling, balanced class weights and SMOTE are compared inside cross-validation.

**Models.** Logistic Regression, Decision Tree, Random Forest, histogram Gradient Boosting and Isolation Forest. XGBoost and LightGBM are supported but were not installed.

**Selection.** Highest validation PR-AUC among supervised models; models within 0.005 are separated by weighted error cost.

**Threshold.** Maximum F2 on validation, which weights recall above precision.

## 6. Results

Logistic Regression was selected (C = 0.01, no resampling, threshold 0.0615). On the test split it detected 54 of 72 fraud cases with 45 false alerts: precision 0.546, recall 0.750, F1 0.632, ROC-AUC 0.980, PR-AUC 0.693 with a 95% bootstrap interval of 0.591 to 0.780. Full comparisons are in the Model Evaluation Report.

The lesson that carries over to real data is methodological: accuracy was nearly identical across models that differ greatly in the fraud they catch, and ROC-AUC looked far more flattering than PR-AUC.

## 7. System

The prediction service applies the saved preprocessing and model, compares the score with the threshold, assigns a risk band, stores the record and explains the score. The API and dashboard are thin layers over it. Monitoring compares recent inputs and scores with a training reference using PSI and reports precision and recall once actual outcomes are recorded.

## 8. Testing

Automated tests cover data loading, validation, splitting, SMOTE, metrics, threshold rules, training, model loading, risk bands, explanations, database behaviour, HTTP endpoints and error handling. Result in the build environment: 61 passed and 8 skipped. Details and the list of unexecuted parts are in `VERIFICATION.md`.

## 9. Limitations

Synthetic results; anonymised features; no temporal validation; no customer history; small fraud counts in evaluation sets; single-machine design; no user authentication; FastAPI, Streamlit, SHAP, boosted-tree libraries, Docker and Windows scripts not executed in the build environment.

## 10. Conclusion and future work

The project delivers a working pipeline and service with honest evaluation. The next steps are to train on the real dataset, verify the FastAPI and Streamlit layers on the target machine, add time-ordered validation, and make the decision rule depend on the transaction amount.

## References

See the reference list in the README.
