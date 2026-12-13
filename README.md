# Credit-Card Customer Churn Prediction

An end-to-end machine learning system for credit-card customer churn prediction (`BankChurners`, 10,127 rows, 16.07% churn rate), combining leakage-audited tabular modeling, calibrated XGBoost classification, an exploratory **dependency-aware selective prediction** pilot for missing behavioral feature groups, and a **FastAPI + HTML/JS** web application for live inference.

---

## Key Features

- **Leakage-Audited Baseline Pipeline (`src/audited_baselines.py`)**: Evaluates Logistic Regression, Random Forest, and XGBoost across imbalance strategies (`none`, `class_weight`, `smotenc`) with IQR winsorization, ordinal encoding, `SMOTENC` (applied before one-hot encoding), one-hot encoding, and `SelectKBest(mutual_info_classif, k=25)` fitted strictly inside each stratified CV fold.
- **Calibrated Final Classifier (`src/final_model.py`)**: Fixed-configuration class-weighted XGBoost with 3 engineered behavioral ratios (`Avg_Trans_Value`, `Trans_Ct_per_Product`, `Spend_to_Limit`), training-only sigmoid probability calibration (`CalibratedClassifierCV`), and an out-of-fold F1-optimal decision threshold (`0.441`), saved to `models/final_model.joblib`.
- **Dependency-Aware Selective Prediction Pilot (`src/dependency_selective.py`)**: Controlled block-masking experiment comparing 4 abstention strategies and 2 component ablations at matched 80% coverage, combining out-of-fold group predictive loss with a training-only correlation recoverability proxy (`models/selective_model.joblib`).
- **Zero-Retrain Web Deployment (`app/`)**: FastAPI backend (`GET /health`, `POST /predict`, `POST /predict/selective`, Swagger `/docs`) with Pydantic v2 validation, exact single-row preprocessing parity (`max_diff = 0.0` vs `X_test.csv`), and a plain HTML/CSS/JavaScript frontend supporting both standard and selective-prediction modes.

---

## Results Snapshot

### 1. Primary Leakage-Audited Comparison (2-Fold Stratified CV)

Source: [`results/tables/audited_baseline_results.csv`](results/tables/audited_baseline_results.csv)

| Model | Strategy | CV F1 | CV PR-AUC | Test F1 (Supp.) | Test PR-AUC (Supp.) | Test ROC-AUC (Supp.) |
|---|---|---:|---:|---:|---:|---:|
| LogisticRegression | `none` | 0.6765 | 0.7769 | 0.6922 | 0.7768 | 0.9345 |
| LogisticRegression | `class_weight` | 0.6615 | 0.7741 | 0.6594 | 0.7671 | 0.9350 |
| LogisticRegression | `smotenc` | 0.6789 | 0.7700 | 0.6574 | 0.7525 | 0.9297 |
| RandomForest | `none` | 0.8271 | 0.9288 | 0.8548 | 0.9364 | 0.9810 |
| RandomForest | `class_weight` | 0.8430 | 0.9198 | 0.8544 | 0.9334 | 0.9845 |
| RandomForest | `smotenc` | 0.8581 | 0.9256 | 0.8373 | 0.9324 | 0.9838 |
| **XGBoost** | **`none`** | **0.8656** | **0.9451** | **0.8696** | **0.9513** | **0.9884** |
| XGBoost | `class_weight` | 0.8506 | 0.9394 | 0.8436 | 0.9481 | 0.9871 |
| XGBoost | `smotenc` | 0.8516 | 0.9316 | 0.8506 | 0.9300 | 0.9831 |

### 2. Calibrated Final XGBoost (`models/final_model.joblib`, Supplementary Holdout)

Source: [`results/tables/final_test_results.csv`](results/tables/final_test_results.csv)

| Threshold | Precision | Recall | F1 | PR-AUC | Brier Score | Confusion Matrix (`[TN, FP, FN, TP]`) |
|---|---:|---:|---:|---:|---:|---|
| Default `0.500` | 0.9355 | 0.8923 | 0.9134 | 0.9692 | 0.0226 | `[1681, 20, 35, 290]` |
| **OOF `0.441`** | **0.9299** | **0.8985** | **0.9139** | **0.9692** | **0.0226** | `[1679, 22, 33, 292]` |

### 3. Selective Prediction Pilot at Matched 80% Coverage

Source: [`results/tables/dependency_aware_selective_results.csv`](results/tables/dependency_aware_selective_results.csv) and [`results/tables/selective_bootstrap_uncertainty.csv`](results/tables/selective_bootstrap_uncertainty.csv)

| Method | Accepted Error `[95% CI]` | Accepted F1 | Churn Coverage | Accepted Brier | Accepted AP |
|---|---|---:|---:|---:|---:|
| `imputation_confidence` | 0.0481 `[0.0382–0.0592]` | 0.4730 | 34.8% | 0.0471 | 0.4492 |
| `missingness_aware_confidence` | 0.0450 `[0.0358–0.0555]` | 0.3178 | 27.7% | 0.0444 | 0.4240 |
| `missing_amount` | 0.0888 `[0.0746–0.1030]` | 0.6636 | 81.8% | 0.0730 | 0.8102 |
| **`dependency_aware`** | **0.0716** `[0.0586–0.0845]` | **0.7184** | **75.1%** | **0.0560** | **0.8480** |
| `ablation_predictive_benefit_only` | 0.0833 `[0.0709–0.0969]` | 0.6868 | 80.9% | 0.0668 | 0.8386 |
| `ablation_recoverability_only` | 0.0919 `[0.0777–0.1055]` | 0.6410 | 80.9% | 0.0769 | 0.7886 |

---

## Project Structure

```text
.
├── app/
│   ├── backend/
│   │   ├── build_selective_artifact.py   # Offline builder for models/selective_model.joblib
│   │   ├── main.py                       # FastAPI app (/health, /predict, /predict/selective, /docs)
│   │   ├── preprocessing.py              # Single-row training-parity preprocessor & group masking
│   │   └── schemas.py                    # Pydantic v2 validation & response schemas
│   └── frontend/
│       ├── app.js                        # Dual-mode API client, presets, and validation display
│       ├── index.html                    # Single-page UI (Standard + Selective modes)
│       └── styles.css                    # Layout and status styling
├── data/
│   ├── raw/BankChurners.csv              # Source dataset (10,127 rows, 21 columns)
│   └── processed/                        # Cleaned data, fixed 80/20 splits, preprocessing_summary.json
├── docs/
│   ├── ARCHITECTURE.md                   # Detailed system architecture, schemas, and API reference
│   └── SELECTIVE_EXPERIMENT_NOTES.md     # Experimental protocol & honesty notes for selective pilot
├── models/
│   ├── final_model.joblib                # Calibrated XGBoost bundle (34 features, threshold 0.4412)
│   ├── selective_model.joblib            # Calibrated RF selective bundle (35 features, cutoff 0.6128)
│   └── *_*.joblib                        # Historical baseline models
├── notebooks/                            # Exploratory & runner notebooks (01–06)
├── results/
│   ├── figures/                          # 20 EDA, model, calibration, and selective-risk plots
│   └── tables/                           # 19 evaluation, ablation, audit, and bootstrap CSVs
├── src/
│   ├── config.py                         # Paths, column lists, constants
│   ├── preprocess.py                     # Deduplication, IQR capping, collinearity drop, split
│   ├── eda.py                            # Statistical tests & visualizations
│   ├── feature_engineering.py            # 3 safe behavioral ratios
│   ├── train_baseline.py                 # Historical 3 x 3 baseline comparison
│   ├── final_model.py                    # Feature-engineering ablation & calibrated XGBoost
│   ├── audited_baselines.py              # Leakage-audited CV + SMOTENC + capped vs uncapped
│   └── dependency_selective.py           # Controlled masking & dependency-aware selective pilot
├── .gitignore
├── requirements.txt
└── run_all.py                            # Sequential pipeline runner
```

---

## Quickstart: Running the Web Application

Python 3.10+ is required (tested with Python 3.11 / 3.12). Both saved models (`models/final_model.joblib` and `models/selective_model.joblib`) are already included, so the API loads them directly at startup without retraining.

### 1. Create a virtual environment & install dependencies

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the FastAPI backend (Terminal 1)

From the project root:
```bash
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Health check:** http://127.0.0.1:8000/health
- **Interactive Swagger UI:** http://127.0.0.1:8000/docs

### 3. Start the web frontend (Terminal 2)

From the project root:
```bash
python -m http.server 8501 --directory app/frontend
```

- **Web UI:** http://127.0.0.1:8501

Use the mode tabs at the top of the UI to switch between **Standard Churn Prediction (XGBoost)** and **Selective Prediction (Research Gap)**, or load any of the three preset profiles (`Low-Risk Existing Customer`, `High-Risk Attrited Customer`, `Borderline Customer`).

---

## Reproducing the ML Pipeline

Run the full pipeline sequentially from the project root:
```bash
python run_all.py
```

Or execute individual stages:
```bash
python src/preprocess.py
python src/eda.py
python src/final_model.py
python src/audited_baselines.py
python src/dependency_selective.py
python -m app.backend.build_selective_artifact
```

---

## Dataset & Methodological Notes

- **Dataset:** Kaggle *Credit Card Customer Churn* ([BankChurners](https://www.kaggle.com/datasets/dhruvloveskaggling/credit-card-customer-churn/data)) — 10,127 rows, 21 columns (`CLIENTNUM` excluded; no `Naive_Bayes_Classifier` columns present; 8,500 Existing, 1,627 Attrited). Original bank identity, sampling frame, and exact event dates are undocumented.
- **Primary vs. Supplementary Evidence:** Because the fixed test split was inspected during iterative development, holdout metrics are treated as supplementary/exploratory; the fold-fitted CV metrics in [`results/tables/audited_baseline_results.csv`](results/tables/audited_baseline_results.csv) serve as the primary comparative benchmark.
- **Selective Prediction Scope:** The dependency-aware abstention method is an **exploratory controlled-masking pilot**, not a proven universal improvement. At 80% coverage, it improves accepted-case F1 (`0.718`) and churn-class coverage (`75.1%`) over confidence-only baselines, at the trade-off of a higher accepted-case error rate (`0.072` vs `0.045–0.048`). Cross-group correlation is a linear recoverability proxy, not causal proof of feature reconstruction.

---

## Further Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Detailed technical architecture, data & feature lifecycle, API contracts, and serving parity design.
- [`docs/SELECTIVE_EXPERIMENT_NOTES.md`](docs/SELECTIVE_EXPERIMENT_NOTES.md) — Experimental notes, ablations, and statistical uncertainty framing for the selective-prediction pilot.
