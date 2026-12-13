"""Data cleaning, outlier handling, feature selection and train/test split.

Run:  python src/preprocess.py
Outputs (data/processed/): bank_churn_cleaned.csv, bank_churn_preprocessed.csv,
X_train.csv, X_test.csv, y_train.csv, y_test.csv  and tables in results/tables/.
"""
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

from config import *  # noqa: F401,F403


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_PATH)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop ID, remove duplicates, create binary target."""
    df = df.copy()
    df = df.drop_duplicates()
    df[TARGET_BIN] = (df[TARGET] == "Attrited Customer").astype(int)
    df = df.drop(columns=[TARGET, ID_COL])
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    return df


def hidden_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """'Unknown' is the dataset's encoding of missing values."""
    rows = []
    for c in CATEGORICAL:
        n = int((df[c] == "Unknown").sum())
        if n:
            churn_unknown = df.loc[df[c] == "Unknown", TARGET_BIN].mean()
            churn_known = df.loc[df[c] != "Unknown", TARGET_BIN].mean()
            rows.append(dict(column=c, unknown_count=n,
                             unknown_pct=round(100 * n / len(df), 2),
                             churn_rate_unknown=round(churn_unknown, 4),
                             churn_rate_known=round(churn_known, 4)))
    return pd.DataFrame(rows)


def iqr_bounds(s: pd.Series, k: float = 1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def outlier_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in OUTLIER_COLS:
        lo, hi = iqr_bounds(df[c])
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append(dict(column=c, lower=round(lo, 3), upper=round(hi, 3),
                         n_outliers=n, pct=round(100 * n / len(df), 2),
                         skew=round(df[c].skew(), 3)))
    return pd.DataFrame(rows)


def fit_caps(train: pd.DataFrame) -> dict:
    return {c: iqr_bounds(train[c]) for c in OUTLIER_COLS}


def apply_caps(df: pd.DataFrame, caps: dict) -> pd.DataFrame:
    df = df.copy()
    for c, (lo, hi) in caps.items():
        df[c] = df[c].clip(lo, hi)
    return df


def correlated_drop_list(df: pd.DataFrame, thr: float = CORR_THRESHOLD):
    """Return (columns_to_drop, pairs) for |Pearson r| > thr among numeric features."""
    corr = df[NUMERIC].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = [(a, b, round(float(upper.loc[a, b]), 4))
             for a in upper.index for b in upper.columns
             if pd.notna(upper.loc[a, b]) and upper.loc[a, b] > thr]
    drop = sorted({b for _, b, _ in pairs})
    return drop, pairs


def encode(df: pd.DataFrame) -> pd.DataFrame:
    cats = [c for c in CATEGORICAL if c in df.columns]
    return pd.get_dummies(df, columns=cats, drop_first=True, dtype=int)


def run():
    raw = load_raw()
    df = clean(raw)
    df.to_csv(PROC_DIR / "bank_churn_cleaned.csv", index=False)

    hidden_missing_report(df).to_csv(TAB_DIR / "hidden_missing_unknown.csv", index=False)
    outlier_report(df).to_csv(TAB_DIR / "outlier_report_iqr.csv", index=False)

    # stratified split BEFORE any fitted transformation (no leakage)
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET_BIN],
                                   random_state=RANDOM_STATE)
    caps = fit_caps(train)
    train_c, test_c = apply_caps(train, caps), apply_caps(test, caps)

    # feature selection 1: multicollinearity filter (fitted on train)
    drop_cols, pairs = correlated_drop_list(train_c)
    train_c = train_c.drop(columns=drop_cols)
    test_c = test_c.drop(columns=drop_cols)
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "abs_corr"]).to_csv(
        TAB_DIR / "correlated_pairs.csv", index=False)

    train_e, test_e = encode(train_c), encode(test_c)
    test_e = test_e.reindex(columns=train_e.columns, fill_value=0)
    X_train, y_train = train_e.drop(columns=[TARGET_BIN]), train_e[TARGET_BIN]
    X_test, y_test = test_e.drop(columns=[TARGET_BIN]), test_e[TARGET_BIN]

    # feature selection 2: mutual information ranking (train only)
    mi = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)
    mi_df = (pd.DataFrame({"feature": X_train.columns, "mutual_info": mi})
             .sort_values("mutual_info", ascending=False))
    mi_df.to_csv(TAB_DIR / "mutual_information_ranking.csv", index=False)

    X_train.to_csv(PROC_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROC_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROC_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROC_DIR / "y_test.csv", index=False)
    pd.concat([pd.concat([X_train, y_train], axis=1).assign(split="train"),
               pd.concat([X_test, y_test], axis=1).assign(split="test")]
              ).to_csv(PROC_DIR / "bank_churn_preprocessed.csv", index=False)

    with open(PROC_DIR / "preprocessing_summary.json", "w") as f:
        json.dump({"raw_shape": list(raw.shape), "cleaned_shape": list(df.shape),
                   "train_shape": list(X_train.shape), "test_shape": list(X_test.shape),
                   "dropped_for_correlation": drop_cols,
                   "caps_fitted_on_train": {k: [float(v[0]), float(v[1])] for k, v in caps.items()},
                   "train_churn_rate": float(y_train.mean()),
                   "test_churn_rate": float(y_test.mean())}, f, indent=2)
    print("Preprocessing complete.")
    print("Dropped (collinear):", drop_cols)
    print("Train:", X_train.shape, "Test:", X_test.shape)
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    run()
