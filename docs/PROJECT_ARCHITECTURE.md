# Project Architecture

## Layers

| Layer | Location | Responsibility |
| --- | --- | --- |
| Data | `src/data` | Loading, source labelling, download, synthetic generation, EDA |
| Features and preprocessing | `src/features`, `src/preprocessing` | Input validation, feature building, splitting, sampling |
| Modelling | `src/models`, `src/evaluation` | Registry, tuning, training, selection, persistence, reports |
| Inference | `src/prediction`, `src/explainability` | Scoring, risk bands, explanations, request schemas |
| Monitoring | `src/monitoring` | Drift and labelled performance |
| Persistence | `database` | SQLite repository |
| Interfaces | `app/api`, `app/dashboard` | HTTP and web interfaces |

Both interfaces call `FraudDetectionService`. Neither contains model logic, and the API runs without the dashboard.

```mermaid
flowchart TB
    subgraph Interfaces
        F[FastAPI app/api/main.py]
        G[Starlette fallback app/api/fallback.py]
        D[Streamlit app/dashboard]
    end
    H[app/api/handlers.py]
    S[FraudDetectionService]
    F --> H
    G --> H
    H --> S
    D --> S
    S --> M[FraudModel]
    S --> X[FraudExplainer]
    S --> P[RiskPolicy]
    S --> R[(PredictionRepository)]
    S --> DR[drift_report]
```

## Training flow

```mermaid
flowchart TD
    A[Load dataset] --> B[Remove duplicates]
    B --> C{Stratified split}
    C --> T[Train 60%]
    C --> V[Validation 20%]
    C --> E[Test 20%]
    T --> K[Cross-validated search: parameters and imbalance strategy]
    K --> L[Out-of-fold scores fit calibrator]
    L --> N[Refit on all training data]
    N --> O[Choose threshold]
    V --> O
    O --> Q[Select model]
    Q --> W[Save bundles]
    E --> Z[Report only]
    N --> Z
```

## Prediction flow

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant S as Service
    participant M as Model
    participant D as SQLite
    C->>A: POST /predict
    A->>A: Check key, size, schema
    A->>S: predict_one
    S->>M: predict_score
    S->>S: threshold and risk band
    S->>D: insert prediction
    S->>M: perturbed rows for explanation
    S-->>A: result and explanation
    A-->>C: JSON
```

## Design decisions

- **One preprocessing object travels with the estimator.** Training and inference cannot apply different transformations.
- **Framework-neutral handlers.** The FastAPI app and the fallback server share request schemas and behaviour. The fallback exists so the HTTP layer can run where FastAPI is not installed.
- **Own SMOTE implementation.** About twenty lines on top of nearest neighbours, which removes a dependency and makes it easy to test that only training rows are used.
- **Configuration in one file.** `configs/config.yaml`, with a few environment overrides listed in `.env.example`.
