# Technical Documentation

## Configuration

| Key | Meaning |
| --- | --- |
| `seed` | Seed for splitting, sampling, models and explanations |
| `synthetic.*` | Size and fraud rate of generated data |
| `split.*` | Validation and test fractions |
| `sampling.smote_ratio` | Fraud to legitimate ratio after SMOTE |
| `tuning.folds`, `max_candidates`, `max_rows` | Search size. `max_rows` limits the rows used to compare candidates; all fraud rows are kept |
| `selection.tolerance` | PR-AUC band within which validation error cost decides |
| `threshold.*` | Threshold strategy and costs |
| `risk.*` | Lower bounds of the Medium, High and Critical bands |
| `explainability.*` | Background size, permutations, factors shown |
| `monitoring.*` | Minimum rows and PSI limits |
| `api.*` | Batch and body size limits |

Environment variables: `FRAUD_API_HOST`, `FRAUD_API_PORT`, `FRAUD_DASHBOARD_PORT`, `FRAUD_API_KEY`, `FRAUD_THRESHOLD`, `FRAUD_MODEL_DIR`, `FRAUD_DATABASE`, `FRAUD_CONFIG`.

## Features

`TransactionFeatureBuilder` turns the 30 inputs into 32 model features: `V1`-`V28`, `Amount`, `LogAmount`, `HourSin`, `HourCos`. The hour is `Time mod 86400`. `Time` starts at the first recorded transaction, so this is a position in a 24-hour cycle, not necessarily clock time.

## Tuning

For each supervised model the candidates are the product of its grid and the three imbalance strategies, sampled down to `max_candidates`. For each fold the preprocessor is fitted on the fold's training part, sampling is applied to that part only, and PR-AUC is measured on the untouched part. If the training split exceeds `max_rows`, candidates are compared on a subsample with a higher fraud share, so those PR-AUC values are only comparable with each other. The reported cross-validation score is recomputed on the full training split for the chosen candidate.

This is not nested cross-validation. The reported CV score of the chosen candidate is mildly optimistic. Validation and test are separate from the search.

## Calibration and threshold

A logistic regression on the log-odds of out-of-fold scores maps raw scores to calibrated ones. This matters because class weights and SMOTE inflate raw scores. Calibration is monotonic and does not change ranking. With very few fraud cases, treat the score as approximate.

Threshold strategies: `f_beta` maximises F-beta, `cost` minimises `FN * false_negative_cost + FP * false_positive_cost`, `minimum_recall` takes the most precise threshold that reaches the target recall.

The Isolation Forest score is the percentile of the anomaly score among training rows. It is not a probability.

## Model bundle

A joblib dictionary: `model`, `model_key`, `threshold`, `background` (rows used for explanations), `reference` (training sample for drift, final model only) and `metadata`. The bundle contains up to 5,000 rows derived from training data. Keep that in mind before sharing a model trained on restricted data.

## Explanations

The built-in estimator samples feature orderings in antithetic pairs. Starting from a background row, it switches features to the explained transaction's values one at a time and records the change in score. Contributions sum to `score - base_value`, where the base value is the mean score of the background rows used. With 200 permutations the values are estimates. Correlated features can be mixed into unrealistic combinations, a known property of this family of methods.

## Monitoring

- **PSI** over 10 reference quantile bins for amount, hour, each component and the model score.
- **Kolmogorov-Smirnov** statistic and p-value are reported for context. Levels are based on PSI.
- **Performance** uses predictions that have an actual class, from labelled batch uploads or `POST /feedback`. It evaluates the decision made at the time, with whatever threshold was in force.
- The drift and activity window is the latest 5,000 predictions from all sources, including test uploads.

## Database

One table, `predictions`: id, created_at (UTC), source, transaction_time, amount, features_json, fraud_probability, predicted_class, risk_level, threshold, model_name, actual_class. Writes for a batch are one transaction. Only the 30 model features are stored; there is no field for card numbers or credentials. There is no automatic retention or deletion.

## Security

- Strict schemas reject unknown fields, and validation errors do not echo submitted values.
- Parameterised SQL.
- Body size and batch size limits.
- Optional `X-API-Key` on prediction, history, feedback and monitoring routes. It is off by default.
- Binds to `127.0.0.1` by default.
- No rate limiting, TLS or user accounts.

## Performance notes

Scoring is vectorised. An explanation evaluates about 6,200 perturbed rows. Training took under five minutes on the synthetic data on a 2-core machine; the evaluation report records the time of the shipped run.
