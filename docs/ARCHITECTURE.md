# System Architecture & Technical Reference

This document describes the end-to-end architecture, data transformations, offline modeling & audit pipelines, selective-prediction research module, and online serving layer for the **Credit-Card Customer Churn Prediction** project.

---

## 1. System Architecture Overview

The repository separates **offline experimentation & artifact generation** (`src/`, `app/backend/build_selective_artifact.py`) from **online zero-retrain inference** (`app/backend/`, `app/frontend/`).

```mermaid
flowchart LR
    RAW["data/raw/BankChurners.csv<br/>(10,127 rows x 21 cols)"] --> PREP["src/preprocess.py<br/>Clean, 80/20 split, IQR caps,<br/>drop Avg_Open_To_Buy, OHE"]
    PREP --> PROC["data/processed/<br/>X_train, X_test, summary.json"]
    RAW --> AUDIT["src/audited_baselines.py<br/>2-fold CV: FoldPreprocessor +<br/>SMOTENC + SelectKBest(k=25)"]
    PROC --> FE["src/feature_engineering.py<br/>+3 behavioral ratios"]
    FE --> FINAL["src/final_model.py<br/>Fixed XGBoost + Sigmoid Cal<br/>+ OOF threshold (0.441)"]
    FE --> SEL["src/dependency_selective.py<br/>Controlled group masking +<br/>OOF loss & corr proxy"]
    FINAL --> M1["models/final_model.joblib<br/>(34 features)"]
    SEL --> BUILD["app/backend/build_selective_artifact.py"]
    BUILD --> M2["models/selective_model.joblib<br/>(35 features, cutoff 0.6128)"]

    M1 --> API["FastAPI Backend (:8000)<br/>app/backend/main.py"]
    M2 --> API
    PROC --> API
    UI["HTML/JS Frontend (:8501)<br/>app/frontend/"] <-->|"JSON / CORS"| API
```

---

## 2. Repository & Module Map

### Offline ML Pipeline (`src/`)

| File | Responsibility | Key Inputs | Key Outputs |
|---|---|---|---|
| `src/config.py` | Central paths, `RANDOM_STATE=42`, `TEST_SIZE=0.20`, column groups, `OUTLIER_COLS`, `CORR_THRESHOLD=0.90` | — | Constants imported across `src/` and `app/backend/` |
| `src/preprocess.py` | Deduplication, target binarization (`Attrition_Flag -> Churn`), hidden `"Unknown"` audit, stratified 80/20 split, train-fitted IQR winsorization, collinearity filter, OHE, MI ranking | `data/raw/BankChurners.csv` | `data/processed/*`, `preprocessing_summary.json`, `hidden_missing_unknown.csv`, `outlier_report_iqr.csv`, `correlated_pairs.csv`, `mutual_information_ranking.csv` |
| `src/eda.py` | Descriptive stats, Mann-Whitney U + rank-biserial tests, Chi-square + Cramér's V, and 9 exploratory plots | `data/raw/BankChurners.csv` | `results/tables/eda_*.csv`, `results/figures/01–09_*.png` |
| `src/feature_engineering.py` | Creates 3 safe behavioral ratio features (`_safe_ratio` converts 0 denominators to `NaN`) | DataFrame with base predictors | Adds `Avg_Trans_Value`, `Trans_Ct_per_Product`, `Spend_to_Limit` |
| `src/train_baseline.py` | Historical 5-fold CV 3×3 benchmark (LogReg, RF, XGBoost × `none`, `class_weight`, `smote`); SMOTE on OHE retained as exploratory | `data/processed/X_train.csv`, `X_test.csv` | `models/*_*.joblib`, `best_baseline_model.joblib`, `baseline_results.csv`, `results/figures/10–13_*.png` |
| `src/final_model.py` | 3-fold CV feature-engineering ablation (31 vs 34 features); fits fixed class-weighted XGBoost + sigmoid `CalibratedClassifierCV` + OOF F1 threshold | `data/processed/*`, `src/feature_engineering.py` | `models/final_model.joblib`, `final_feature_engineering_ablation.csv`, `final_test_results.csv`, `results/figures/14,15,20_*.png` |
| `src/audited_baselines.py` | Leakage-audited 2-fold stratified CV directly on raw CSV (fold-fitted capping, ordinal encoding, `SMOTENC`, OHE, `SelectKBest(k=25)`) + capped vs uncapped XGBoost ablation | `data/raw/BankChurners.csv` | `audited_baseline_results.csv`, `capped_vs_uncapped.csv` |
| `src/dependency_selective.py` | Controlled missing-information pilot comparing 4 core strategies + 2 component ablations using calibrated RandomForests, risk–coverage curves, and 1,000-resample paired bootstrap CIs | `data/processed/*` (reconstructs `Avg_Open_To_Buy`) | `dependency_aware_selective_results.csv`, `dependency_group_audit.csv`, `selective_risk_coverage.csv`, `selective_bootstrap_uncertainty.csv`, `results/figures/18–19_*.png` |

### Online Deployment (`app/`)

| File | Responsibility |
|---|---|
| `app/backend/build_selective_artifact.py` | One-time offline builder importing `src/dependency_selective.py` to persist `models/selective_model.joblib` |
| `app/backend/schemas.py` | Pydantic v2 models (`CustomerInput`, `SelectiveCustomerInput`, `PredictionResponse`, `SelectivePredictionResponse`, `HealthResponse`, `GroupLossDetail`) with `extra="forbid"` and domain bounds |
| `app/backend/preprocessing.py` | `ChurnPreprocessor` class handling single-row standard preprocessing (`transform`) and selective group masking (`transform_selective`) |
| `app/backend/main.py` | FastAPI application loading both `.joblib` bundles in `lifespan`, configuring CORS, formatting HTTP 422 errors, and serving `/health`, `/predict`, `/predict/selective`, and `/docs` |
| `app/frontend/index.html` | Single-page UI with mode switcher, 18 labeled customer inputs, missing-group checkboxes, and result panels |
| `app/frontend/styles.css` | Responsive two-column card layout, mode tabs, masked-field dimming, and risk/decision banners |
| `app/frontend/app.js` | Fetches `/health`, manages Standard vs Selective modes, applies 3 verified test presets, and renders predictions or field-level validation errors |

---

## 3. Data Schema & Feature Lifecycle

### 3.1 Raw Dataset Profile
- **Source:** `data/raw/BankChurners.csv` — `10,127` rows × `21` columns (`0` duplicates).
- **Target (`Attrition_Flag -> Churn`):** `8,500` Existing (`0`, `83.93%`) vs `1,627` Attrited (`1`, `16.07%`).
- **Excluded Identifier:** `CLIENTNUM` is dropped prior to modeling.
- **Hidden Missingness (`"Unknown"` category):**
  - `Education_Level`: `1,519` rows (`15.00%`; churn rate `16.85%` unknown vs `15.93%` known)
  - `Income_Category`: `1,112` rows (`10.98%`; churn rate `16.82%` unknown vs `15.97%` known)
  - `Marital_Status`: `749` rows (`7.40%`; churn rate `17.22%` unknown vs `15.97%` known)
  - `"Unknown"` is preserved as an explicit category rather than imputed.

### 3.2 Train/Test Split & Train-Fitted Winsorization
- Stratified 80/20 split (`random_state=42`): `8,101` training rows (`16.07%` churn) and `2,026` test rows (`16.04%` churn).
- Train-fitted 1.5×IQR winsorization bounds saved in `data/processed/preprocessing_summary.json`:

| Column | Lower Cap | Upper Cap |
|---|---:|---:|
| `Customer_Age` | `24.5` | `68.5` |
| `Credit_Limit` | `-10,054.5` | `23,589.5` |
| `Avg_Open_To_Buy` | `-11,302.5` | `22,381.5` |
| `Total_Amt_Chng_Q4_Q1` | `0.2865` | `1.2025` |
| `Total_Trans_Amt` | `-1,764.0` | `8,644.0` |
| `Total_Trans_Ct` | `-9.0` | `135.0` |
| `Total_Ct_Chng_Q4_Q1` | `0.2255` | `1.1735` |

### 3.3 Collinearity Filter, Encoding & Feature Progression
1. **Collinearity Drop (`|r| > 0.90`):** Drops `Avg_Open_To_Buy` (`Avg_Open_To_Buy = Credit_Limit - Total_Revolving_Bal` in the source CSV).
2. **One-Hot Encoding:** 5 categorical columns (`Gender`, `Education_Level`, `Marital_Status`, `Income_Category`, `Card_Category`) encoded with `drop_first=True` → `31` base features in `X_train.csv` / `X_test.csv`.
3. **Engineered Ratios (`src/feature_engineering.py`):** Computed **after** IQR capping:
   - `Avg_Trans_Value = Total_Trans_Amt / Total_Trans_Ct`
   - `Trans_Ct_per_Product = Total_Trans_Ct / Total_Relationship_Count`
   - `Spend_to_Limit = Total_Trans_Amt / Credit_Limit`
4. **Final Feature Counts:**
   - Standard XGBoost (`models/final_model.joblib`): **`34` features** (`31` base + `3` engineered).
   - Selective RandomForest (`models/selective_model.joblib`): **`35` features** (`31` base + reconstructed `Avg_Open_To_Buy` + `3` engineered).

---

## 4. Offline ML & Audit Pipelines

### 4.1 Leakage-Audited CV (`src/audited_baselines.py`)
To eliminate preprocessing and resampling leakage, `audited_baselines.py` runs directly from `BankChurners.csv` using 2-fold stratified CV where every fold fits its own `ImbPipeline`:
1. `FoldPreprocessor(cap=True)`: computes fold-level IQR caps, imputes numeric medians, and ordinal-encodes categoricals.
2. `SMOTENC` (when `strategy == "smotenc"`): oversamples minority class on native ordinal-encoded categoricals *before* one-hot expansion.
3. `ColumnTransformer`: scales numerics (for Logistic Regression only) and one-hot encodes categoricals.
4. `SelectKBest(mutual_info_classif, k=25)`: selects top 25 features inside the fold.
5. Classifier (`LogisticRegression`, `RandomForestClassifier`, or `XGBClassifier`).

- **Primary CV Winner:** `XGBoost` (`none`) achieves **0.9451 CV PR-AUC** and **0.8656 CV F1**.
- **Capped vs. Uncapped Ablation (`capped_vs_uncapped.csv`):** Train-fold IQR capping vs uncapped `XGBoost` (`class_weight`) yields identical **0.9400 CV PR-AUC** (`0.9461` vs `0.9348` supplementary test PR-AUC).

### 4.2 Fixed-Configuration Calibrated Final Model (`src/final_model.py`)
- Uses fixed class-weighted `XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, scale_pos_weight=pos_weight)` without hyperparameter search.
- Wrapped in `CalibratedClassifierCV(method="sigmoid", cv=3)` fitted on training data only.
- Decision threshold **`0.4412`** (`0.4412298402730097`) chosen by maximizing F1 on training out-of-fold probabilities.
- **Bundle Contents (`models/final_model.joblib`):** `{"model", "threshold", "features", "configuration", "calibration"}`.

---

## 5. Selective Prediction Research Architecture

### 5.1 Behavioral Feature Groups & Derived Dependencies
The pilot in `src/dependency_selective.py` splits the `8,101` training rows 75/25 into development (`Xa`, `ya`) and validation (`Xv`, `yv`), and defines four behavioral groups:

| Group | Masked Columns (incl. Derived Dependencies) |
|---|---|
| `transaction_activity` | `Total_Trans_Amt`, `Total_Trans_Ct`, `Total_Amt_Chng_Q4_Q1`, `Total_Ct_Chng_Q4_Q1`, `Avg_Trans_Value`, `Trans_Ct_per_Product`, `Spend_to_Limit` |
| `credit_utilization` | `Credit_Limit`, `Total_Revolving_Bal`, `Avg_Open_To_Buy`, `Avg_Utilization_Ratio`, `Spend_to_Limit` |
| `available_credit_field_only` | `Avg_Open_To_Buy` |
| `engagement` | `Months_Inactive_12_mon`, `Contacts_Count_12_mon`, `Total_Relationship_Count` |

Mixed corruption assigns one primary group per customer plus a second independent group to 35% of rows (`seed=101` validation, `seed=202` test).

### 5.2 Dependency-Aware Scoring Formula
1. **OOF Predictive Loss (`benefits[g]`):** Computed on `(Xa, ya)` via 3-fold CV as `max(0, full_oof_ap - masked_oof_ap[g])` (`full_oof_ap = 0.9364`), then normalized across groups (`benefit[g]`).
2. **Correlation Recoverability Proxy (`recover[g]`):** Training-only mean across group features of `max(|corr(c, other)|)` for all features outside group `g`.
3. **Irrecoverable Loss Score:**
   $$\text{loss}[g] = \text{benefit}[g] \times (1 - \text{recover}[g])$$
4. **Instance Risk Score & Cutoff:**
   $$\text{Score}(x) = \sum_{g \in G_{\text{missing}}(x)} \text{loss}[g] + 0.05 \times (1 - \max(\hat{p}(x), 1 - \hat{p}(x)))$$
   Instances with $\text{Score}(x) \le \tau_{0.80}$ (the 80th percentile validation cutoff: `0.6089` in `src/dependency_selective.py`, `0.612773` in `models/selective_model.joblib`) are **ACCEPTED**; higher scores are **DEFERRED** for human review.

### 5.3 Group Audit Summary (`results/tables/dependency_group_audit.csv`)

| Group | OOF AP Loss | Correlation Recoverability Proxy | Irrecoverable Loss Score |
|---|---:|---:|---:|
| `transaction_activity` | 0.4985 | 33.8% | 0.6083 |
| `engagement` | 0.0305 | 31.2% | 0.0387 |
| `credit_utilization` | 0.0121 | 33.0% | 0.0150 |
| `available_credit_field_only` | 0.0016 | 99.4% | 0.00002 |

---

## 6. Online Serving & Frontend Architecture (`app/`)

### 6.1 Startup & Single-Row Preprocessing Parity
- FastAPI `lifespan` loads `models/final_model.joblib`, `models/selective_model.joblib`, and `data/processed/preprocessing_summary.json` once into `app.state`.
- **Single-Row One-Hot Encoding Pitfall Avoided:** Calling `pd.get_dummies(..., drop_first=True)` on a 1-row DataFrame would drop the active category and leave zeroed columns. `ChurnPreprocessor` instead calls `pd.get_dummies(..., drop_first=False, dtype=int)` and `.reindex(columns=self.base_features, fill_value=0)`, matching multi-row training encoding with **`max_diff = 0.0`** across verified `X_test.csv` rows.

### 6.2 API Endpoints & Contracts

#### `GET /health`
Returns service readiness and metadata for both loaded models:
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "models/final_model.joblib",
  "threshold": 0.4412,
  "n_features": 34,
  "configuration": "fixed XGBoost; no hyperparameter search",
  "calibration": "sigmoid CV on training only",
  "selective_model_loaded": true,
  "selective_cutoff": 0.612773
}
```

#### `POST /predict`
Validates all 18 predictors via `CustomerInput` (`extra="forbid"`, whitespace-trimmed `Literal` categories, numeric bounds), runs `ChurnPreprocessor.transform()`, and returns calibrated XGBoost predictions:
```json
{
  "prediction": 1,
  "predicted_class": "Attrited Customer",
  "churn_probability": 0.9589,
  "confidence": 0.9589,
  "threshold": 0.4412,
  "risk_level": "High"
}
```
- `risk_level`: `"High"` if `churn_probability >= 0.70`, `"Moderate"` if `>= threshold`, else `"Low"`.

#### `POST /predict/selective`
Validates `SelectiveCustomerInput` (`missing_groups` list + customer fields; fields belonging to selected `missing_groups` may be `null`, while all unmasked required fields remain enforced via `@model_validator`). Returns `ACCEPT` or `DEFER`:
```json
{
  "decision": "DEFER",
  "should_defer": true,
  "prediction": null,
  "predicted_class": "Deferred for Human Review",
  "churn_probability": 0.0072,
  "confidence": 0.9928,
  "model_uncertainty": 0.0072,
  "dependency_risk_score": 0.612807,
  "deferral_cutoff": 0.612773,
  "missing_groups": ["transaction_activity"],
  "masked_columns": [
    "Avg_Trans_Value",
    "Spend_to_Limit",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Ct_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Trans_Ct_per_Product"
  ],
  "group_breakdown": [
    {
      "group": "transaction_activity",
      "oof_predictive_loss": 0.5029,
      "correlation_recoverability_proxy": 0.3376,
      "irrecoverable_loss_score": 0.6124
    }
  ],
  "reason": "Dependency risk score (0.612807) exceeds the 80%-coverage cutoff (0.612773) due to irrecoverable missing information (transaction_activity).",
  "pilot_note": "Exploratory controlled-masking pilot (calibrated RandomForest, median imputation). Correlation recoverability is a training-only proxy, not proof of exact reconstruction."
}
```

#### Structured Validation Errors (`HTTP 422`)
A custom `RequestValidationError` handler converts Pydantic failures into uniform, UI-friendly JSON:
```json
{
  "error": "Invalid input",
  "message": "Customer_Age: Input should be greater than or equal to 18",
  "details": [
    {
      "field": "Customer_Age",
      "message": "Input should be greater than or equal to 18",
      "type": "greater_than_equal"
    }
  ]
}
```

### 6.3 Frontend Behavior (`app/frontend/`)
- **Mode Switcher:** Toggles between **Standard Churn Prediction (XGBoost)** (`POST /predict`) and **Selective Prediction (Research Gap)** (`POST /predict/selective`).
- **Interactive Masking:** Checking a missing group in Selective mode visually dims its corresponding form fields (`.field-masked`) and transmits `null` for those inputs.
- **Presets & Health Indicator:** Polls `GET /health` on load, links directly to `/docs`, and includes three verified test-split customer profiles (`Low-Risk`, `High-Risk`, `Borderline`).

---

## 7. Verification & Limitations

### Verification Summary
- **Preprocessing Parity:** 10 test-split records compared between `ChurnPreprocessor.transform()` and `X_test.csv` + `add_features()` yielded `max_diff = 0.0`.
- **API & Live HTTP Checks:** Verified `GET /health` (`200`), `GET /docs` (`200`), `GET /openapi.json` (`200`), `POST /predict` (3 valid profiles + 5 invalid `422` cases), `POST /predict/selective` (`ACCEPT` on `[]`, `available_credit_field_only`, and `engagement` with `null` fields; `DEFER` on `transaction_activity` with `null` fields; `422` on invalid groups or missing unmasked fields), and frontend serving (`200`).

### Known Limitations
1. **Supplementary Holdout:** The test split was inspected during earlier development; fold-fitted CV metrics (`audited_baseline_results.csv`) are the primary comparative evidence.
2. **Controlled Artificial Masking:** Selective prediction simulates group dropouts rather than observing live banking system failures.
3. **Correlation Recoverability Proxy:** Linear cross-group correlation does not guarantee reconstructability under non-linear dependencies.
4. **Single-Split Uncertainty:** Paired bootstrap intervals (1,000 resamples) condition on one fixed split and score ranking rather than repeated multi-seed splits.
5. **Minor Artifact Variance:** `models/selective_model.joblib` built under `scikit-learn 1.9.1` yields a `0.6128` 80%-coverage cutoff vs `0.6089` in the earlier `scikit-learn 1.8.0` run (`diff = 0.0038`), while preserving identical `ACCEPT` / `DEFER` group behavior.
