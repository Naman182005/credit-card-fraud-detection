# Credit Card Fraud Detection Using Machine Learning with Explainable AI and Real-Time Risk Monitoring

A local, end-to-end fraud detection system: data preparation, model comparison, per-transaction explanations, risk scoring, a REST API, SQLite history, drift monitoring and a Streamlit dashboard. It is a demonstration and is not connected to any bank or payment network.

> **Read this first.** The model artifacts and metrics shipped here were produced from **synthetic data**, because the real dataset could not be downloaded in the build environment. The FastAPI app, the Streamlit dashboard, SHAP, XGBoost, LightGBM, Docker and the Windows scripts were written but **not executed** there. See [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Quick start (Windows 10/11)

Install Python 3.12 or 3.13 (3.11 is the minimum), open Command Prompt in this folder, then:

```bat
setup.bat
train.bat
test.bat
run.bat
```

| Service | URL |
| --- | --- |
| Dashboard | http://127.0.0.1:8501 |
| API | http://127.0.0.1:8000 |
| Interactive API documentation (FastAPI) | http://127.0.0.1:8000/docs |

Linux: `./setup.sh && ./train.sh && ./test.sh && ./run.sh`

Run `train.bat` after setup even though models are included. Saved models are tied to library versions, and retraining avoids loading problems.

## 1. Project overview

The system trains several classifiers on card transactions, chooses one with a stated rule, and serves it. Each prediction returns a score, a decision, a risk band, a recommended review action and the features that moved the score.

## 2. Problem statement

Fraud is rare. In the European dataset it is 492 of 284,807 transactions (0.17%). A model that approves everything is more than 99.8% accurate and useless. The task is to rank fraud above legitimate activity and choose an operating point that balances missed fraud against false alerts.

## 3. Objectives

- Build a leakage-free training pipeline for heavily imbalanced data.
- Compare supervised models with an unsupervised baseline.
- Explain individual decisions in plain language.
- Expose the model through an API and a dashboard.
- Record predictions and watch for drift and performance changes.

## 4. Real-world applications

Card authorisation screening, analyst alert queues, merchant risk review and post-transaction investigation use the same ideas. A production system would also need account history, device and merchant data, strict latency limits and regulatory controls that are outside this project.

## 5. System architecture

```mermaid
flowchart LR
    A[creditcard.csv or synthetic generator] --> B[EDA]
    A --> C[Deduplicate and stratified split]
    C --> D[Tune, calibrate, threshold, select]
    D --> E[(Model bundle)]
    D --> R[Reports and figures]
    E --> S[Prediction service]
    S --> API[REST API]
    S --> UI[Streamlit dashboard]
    S --> DB[(SQLite)]
    DB --> M[Drift and performance monitoring]
    M --> S
```

More detail is in [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md).

```text
app/            api (FastAPI, fallback server), dashboard views, shared components
src/            data, preprocessing, features, models, evaluation, explainability, monitoring, prediction
database/       SQLite repository
configs/        config.yaml
scripts/        train, run_eda, download_data, init_database, serve_api, run, check_api
tests/          unit, integration and end-to-end tests
artifacts/      trained models and reports
data/           raw, processed, sample
notebooks/      walkthrough notebook
docs/           reports and reference documents
```

## 6. Dataset

Source: [Credit Card Fraud Detection, ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Columns are `Time` (seconds since the first transaction), `V1` to `V28` (anonymised PCA components), `Amount` and `Class` (1 is fraud).

**Using the real data**

1. Either run `.venv\Scripts\python -m scripts.download_data` with the Kaggle CLI configured (`pip install kaggle`, API token in `%USERPROFILE%\.kaggle\kaggle.json`), or download the archive from the page above and extract `creditcard.csv`.
2. Place it at `data\raw\creditcard.csv`.
3. Run `train.bat --source real`.

The loader labels a file as the European dataset only if it has 284,807 rows and 492 frauds. Any other file is reported as unverified.

**Synthetic fallback.** Without the file, training generates 60,000 rows (about 0.6% fraud) with the same columns. Its fraud pattern was designed by hand, so results on it only show that the code works.

With a real-data model, sample files are written to and read from `data/sample/local_only/`, which is excluded from Git and Docker images. In a Docker container the example selector is therefore empty for such a model.

## 7. Data preprocessing

- Exact duplicate rows are removed before splitting, so a copy cannot appear in both training and test.
- Stratified 60/20/20 train, validation and test split with a fixed seed.
- Features: `V1` to `V28`, `Amount`, `log(1+Amount)` and the sine and cosine of the time of day. Raw elapsed time is dropped.
- Median imputation and `RobustScaler`, fitted on training data only.
- Imbalance handling (none, balanced weights or SMOTE) is chosen per model by cross-validation. SMOTE is applied only inside training folds.

Uploaded transactions with missing values are rejected rather than silently filled. The imputer protects training on incomplete files.

EDA output: `artifacts/reports/eda_report.md`, `eda_summary.json` and `eda/`.

## 8. Algorithms

Logistic Regression, Decision Tree, Random Forest, histogram Gradient Boosting, Isolation Forest, and XGBoost and LightGBM when installed. XGBoost and LightGBM were not available in the build environment, so the shipped results do not include them.

## 9. Evaluation methodology

Hyperparameters are chosen by stratified 3-fold PR-AUC on training data. Scores are calibrated on out-of-fold predictions. The threshold (F2 by default) and the final model are chosen on validation. The test set is only reported.

Shipped results on the **synthetic** test split (11,976 rows, 72 fraud):

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression (selected) | 0.546 | 0.750 | 0.632 | 0.980 | 0.693 |
| Gradient Boosting | 0.524 | 0.750 | 0.617 | 0.982 | 0.673 |
| Random Forest | 0.615 | 0.708 | 0.658 | 0.979 | 0.639 |
| Decision Tree | 0.495 | 0.639 | 0.558 | 0.925 | 0.467 |
| Isolation Forest | 0.339 | 0.306 | 0.321 | 0.864 | 0.188 |

Full tables: [docs/MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md). Figures are in `artifacts/reports/`.

Threshold settings live under `threshold:` in `configs/config.yaml` (`f_beta`, `cost` or `minimum_recall`). Set `FRAUD_THRESHOLD` to override the operating point without retraining. A lower threshold misses less fraud and raises more false alerts.

## 10. Explainable AI

Each explanation lists signed contributions of the input features to the model score. If the `shap` package is installed, its permutation explainer is used. Otherwise a built-in sampled Shapley estimator is used, and the method is named in every response. Global importance is shown two ways: mean absolute Shapley value and permutation importance. `V1` to `V28` are anonymised, so explanations cannot say what they mean in business terms.

## 11. Risk scoring

| Score | Category | Demonstration action |
| --- | --- | --- |
| below 0.10 | Low Risk | Approve, routine monitoring |
| 0.10 to below 0.40 | Medium Risk | Analyst review |
| 0.40 to below 0.75 | High Risk | Hold and verify |
| 0.75 and above | Critical Risk | Hold and escalate |

Bands are set under `risk:` in the configuration. A transaction at or above the decision threshold is never shown as Low Risk. These are model-based demonstration categories, not bank policy.

## 12. API

`GET /`, `/health`, `/model-info`, `/metrics`, `/prediction-history`, `/monitoring`; `POST /predict`, `/predict-batch`, `/feedback`.

```bat
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @docs/example_request.json
```

See [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md).

## 13. Dashboard screenshots

None are included. Streamlit was not available where the project was built, so the dashboard has not been seen running. After `run.bat`, capture the seven pages (Overview, Transaction Detection, Batch Prediction, Model Performance, Explainable AI, Monitoring, About) into `docs/screenshots/` and link them here.

## 14. Installation

`setup.bat` or `setup.sh` creates `.venv`, installs `requirements.txt`, tries each optional package (`xgboost`, `lightgbm`, `shap`) separately, copies `.env.example` to `.env` and creates the database. An optional package that fails to install is skipped. Optional packages can change the installed NumPy version, which is another reason to train after setup.

Manual equivalent:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-optional.txt
```

## 15. Execution

```bat
.venv\Scripts\python -m scripts.run_eda
.venv\Scripts\python -m scripts.train
.venv\Scripts\python -m scripts.serve_api
.venv\Scripts\python -m streamlit run app/dashboard/streamlit_app.py
.venv\Scripts\python -m scripts.check_api
```

Run the last command in a second window while the API is up. The dashboard loads the model directly and does not need the API. Restart both after retraining.

## 16. Testing

`test.bat` or `./test.sh`. In the build environment: 61 passed, 8 skipped (FastAPI and Streamlit not installed). With both installed, the skipped FastAPI module and Streamlit page tests run; they have never been run, so check their output.

## 17. Deployment

```bash
docker compose up --build
```

This starts the API on port 8000 and the dashboard on 8501, bound to the local machine, with a shared volume for the database. The images copy whatever is in `artifacts/`, so train first.

Hosting publicly needs more than this: TLS and authentication in a reverse proxy, a long random `FRAUD_API_KEY`, rate limiting, a managed database and a decision on data retention. The dashboard has no login of its own and calls the model and database directly, so the API key does not protect it. Never expose it publicly without an authenticating proxy.

## 18. Limitations

- Shipped metrics are from synthetic data.
- The real dataset covers two days in 2013 with anonymised features.
- A random split does not measure performance on later periods.
- No account, merchant or device history, so no behavioural features.
- Validation and test sets hold few fraud cases, so estimates have wide intervals.
- SQLite and in-process scoring suit one machine only.
- Model files are pickle based. Load only files you created.

## 19. Future improvements

Time-ordered validation, behavioural aggregates where identifiers exist, cost-sensitive decisions that use the transaction amount, scheduled drift checks with alerting, a model registry, and authentication with roles.

## 20. References

- Dal Pozzolo, Caelen, Johnson, Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. IEEE SSCI, 2015.
- Chawla, Bowyer, Hall, Kegelmeyer. SMOTE: Synthetic Minority Over-sampling Technique. JAIR 16, 2002.
- Lundberg, Lee. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.
- Liu, Ting, Zhou. Isolation Forest. ICDM, 2008.
- Saito, Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE, 2015.
- scikit-learn, FastAPI and Streamlit official documentation.
