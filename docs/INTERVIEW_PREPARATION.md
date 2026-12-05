# Interview Preparation

Metrics quoted here come from the synthetic run. Say so whenever you mention them. If you retrain on real data, replace the numbers with your own.

## Technical questions

**1. What is class imbalance?** One class is far rarer than the other. Here fraud is a fraction of a percent, so loss functions and accuracy are dominated by legitimate rows.

**2. Why is accuracy misleading?** Predicting "legitimate" for everything scored 0.9940 on our test split and caught nothing. Accuracy counts every row equally, and almost every row is legitimate.

**3. Define precision and recall.** Precision is TP / (TP + FP): of the alerts, how many were fraud. Recall is TP / (TP + FN): of the fraud, how much was caught.

**4. What is F1, and what is F-beta?** F1 is the harmonic mean of precision and recall. F-beta weights recall beta times as much as precision. We use F2 for the threshold because a miss is usually worse than a false alert.

**5. ROC-AUC against PR-AUC?** ROC plots recall against false positive rate. With a huge negative class, many false alerts barely move that rate. PR plots precision, which falls directly with false alerts. Our selected model had ROC-AUC 0.980 and PR-AUC 0.693.

**6. What is the baseline for PR-AUC?** The fraud prevalence, about 0.006 here, against 0.5 for ROC-AUC.

**7. What is specificity?** TN / (TN + FP), equal to one minus the false positive rate.

**8. What is balanced accuracy?** The mean of recall and specificity, so each class counts equally.

**9. What does SMOTE do?** It creates new minority points by interpolating between a minority point and one of its nearest minority neighbours.

**10. Why only on training data?** Validation and test must look like the traffic the model will meet. Resampling them changes precision and gives meaningless results. Resampling before splitting also places points built from test rows into training.

**11. Risks of SMOTE?** It can create unrealistic points where classes overlap, adds no new information and distorts predicted probabilities.

**12. Alternatives to SMOTE?** Class weights, undersampling, threshold moving, anomaly detection, or collecting more fraud labels.

**13. What is data leakage?** Information unavailable at prediction time influencing training or evaluation. Examples: scaling on all data, duplicates across splits, tuning on test.

**14. Why stratify?** To keep the fraud share similar in each split and fold, which matters when there are few positives.

**15. Train, validation, test: what is each for?** Fit parameters; make choices; estimate performance once the choices are made.

**16. What is cross-validation?** Rotating which fold is held out and averaging, which reduces dependence on one split.

**17. What is nested cross-validation?** An outer loop estimates performance while an inner loop tunes. We do not use it, so our CV score for the chosen settings is slightly optimistic.

**18. Why RobustScaler?** It uses median and interquartile range, so large amounts do not dominate the scaling.

**19. Do trees need scaling?** No. They split on order. Scaling is there for Logistic Regression and does no harm to trees.

**20. What is probability calibration?** Making a score of 0.2 correspond to about 20% observed fraud. Resampling and class weights break this. We fit a sigmoid on out-of-fold scores.

**21. Why not use 0.5 as the threshold?** It has no business meaning, especially with rare events. At 0.5 our validation recall was 0.361 against 0.653 at the chosen 0.061.

**22. Bias and variance?** Bias is error from too simple a model; variance is sensitivity to the particular sample. Depth and regularisation trade one for the other.

**23. What is regularisation?** A penalty that discourages large weights or complex trees. In scikit-learn's Logistic Regression, smaller C means stronger regularisation.

**24. Bagging against boosting?** Bagging trains models independently on resamples and averages them, reducing variance. Boosting trains them in sequence, each correcting the previous ones.

**25. What is a Shapley value?** A feature's average marginal contribution over all orders of adding features. Contributions sum to the difference between the prediction and a baseline.

**26. Permutation importance against Shapley importance?** Permutation measures how much a metric drops when a column is shuffled. Mean absolute Shapley measures how much a feature moves predictions. One is about performance, the other about behaviour.

**27. What is data drift? And concept drift?** Data drift is a change in input distributions. Concept drift is a change in the relation between inputs and fraud. PSI can see the first; the second needs labels.

**28. How is PSI computed?** Bin the reference data, then sum (current share - reference share) * ln(current share / reference share). We warn at 0.1 and alert at 0.25, which are conventions, not laws.

**29. Why do fraud labels arrive late?** Fraud is confirmed through disputes and chargebacks, which can take weeks, so live recall is always behind.

**30. How would you serve this at scale?** Stateless scoring services behind a load balancer, a feature store, asynchronous logging, explanations computed outside the authorisation path, a server database and a model registry with rollback.

## Project-specific questions

**P1. Walk through the pipeline.** Load, analyse, remove duplicates, stratified 60/20/20 split, per-model search with preprocessing and sampling inside folds, calibration, threshold and selection on validation, test report, save, serve.

**P2. Which data did you train on?** Be exact. The shipped artifacts use a synthetic generator with the same columns as the European dataset.

**P3. How was the final model selected?** Highest validation PR-AUC among supervised models, with ties within 0.005 broken by weighted error cost. Logistic Regression had 0.537 and nothing else was within the band.

**P4. Why did a linear model beat the ensembles?** The synthetic fraud signal is an additive shift, which suits a linear model, and there are only 215 training fraud cases. The differences from Gradient Boosting and Random Forest are within sampling noise.

**P5. Why did every strategy choice not end in SMOTE?** Cross-validation chose per model. Only Random Forest preferred SMOTE. Resampling is a hypothesis to test.

**P6. Why is the threshold so low?** Scores are calibrated, so they reflect a low base rate, and F2 favours recall.

**P7. Why drop raw Time?** It is seconds since the start of a two-day window and cannot generalise. The cyclic hour keeps the daily pattern.

**P8. Why keep outliers?** Unusual values are where fraud tends to be.

**P9. How are explanations produced without the shap package?** A sampled Shapley estimator; a test checks it is exact for a linear function.

**P10. What happens if a transaction is flagged but scores below 0.10?** It is raised to Medium Risk so the band never contradicts the decision.

**P11. How do you prevent storing sensitive data?** The schema accepts only the 30 features and rejects any other field, and errors do not echo values.

**P12. How is performance monitored after deployment?** Labelled uploads or `/feedback` supply outcomes; precision and recall are computed from stored decisions.

**P13. What breaks if scikit-learn is upgraded?** Pickled models may fail or behave differently. The version is pinned, recorded in metadata and checked on load. Retrain after upgrading.

**P14. What did not get verified?** FastAPI, Streamlit rendering, SHAP, XGBoost, LightGBM, Docker and batch scripts in the build environment. Verify them yourself before claiming them.

**P15. What would you do next?** Train on real data, split by time, include amount in the decision cost, and add behavioural features where identifiers exist.

## Algorithms

| Algorithm | How it works | Strengths | Weaknesses |
| --- | --- | --- | --- |
| Logistic Regression | Weighted sum passed through a sigmoid | Fast, stable, readable weights | Linear boundary |
| Decision Tree | Recursive splits that reduce impurity | Easy to follow, handles interactions | High variance |
| Random Forest | Average of trees on bootstrap samples and random feature subsets | Strong default, low variance | Larger and slower |
| Gradient Boosting | Shallow trees added to correct the current error | Accurate on tabular data | Sensitive to settings |
| XGBoost | Regularised boosting using second-order gradients | Efficient, well regularised | Many settings |
| LightGBM | Histogram boosting with leaf-wise growth | Very fast on large data | Can overfit small data |
| Isolation Forest | Random splits; anomalies are isolated in fewer splits | Needs no labels | Unusual is not the same as fraud |

## Why each metric matters

| Metric | Question it answers |
| --- | --- |
| Recall / FNR | How much fraud do we catch or miss? |
| Precision | How trustworthy is an alert? |
| F1 | Single balance of the two |
| PR-AUC | How good is the ranking for the rare class? |
| ROC-AUC | Does fraud rank above legitimate in general? |
| Specificity / FPR | How many genuine customers are disturbed? |
| Balanced accuracy | Average success per class |
| Confusion matrix | The actual counts behind every ratio |
| Accuracy | Little, on its own |

## Known limitations and improvements

| Limitation | Improvement |
| --- | --- |
| Synthetic results | Train on the real dataset and report again |
| Random split | Time-ordered validation |
| Few fraud cases | Repeated cross-validation and intervals |
| Anonymised features | Business features in a setting that has them |
| Fixed threshold | Amount-aware expected cost |
| No authentication on the dashboard | Identity provider and roles |
