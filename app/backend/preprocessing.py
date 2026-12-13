"""Inference preprocessing matching the training pipeline in src/preprocess.py and src/final_model.py."""
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Tuple
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CATEGORICAL  # noqa: E402
from feature_engineering import ENGINEERED, add_features  # noqa: E402


class ChurnPreprocessor:
    """Apply train-fitted capping, collinearity drop, one-hot encoding, and feature engineering."""

    def __init__(
        self,
        caps_fitted_on_train: Dict[str, Iterable[float]],
        dropped_for_correlation: Iterable[str],
        expected_features: List[str],
    ) -> None:
        self.caps: Dict[str, Tuple[float, float]] = {
            col: (float(bounds[0]), float(bounds[1]))
            for col, bounds in caps_fitted_on_train.items()
        }
        self.drop_cols: List[str] = list(dropped_for_correlation)
        self.expected_features: List[str] = list(expected_features)
        self.base_features: List[str] = [
            f for f in self.expected_features if f not in ENGINEERED
        ]

    def transform(self, record: dict) -> pd.DataFrame:
        """Transform a single validated customer dictionary into the 34-feature model matrix."""
        df = pd.DataFrame([record])

        for col in CATEGORICAL:
            df[col] = df[col].astype(str).str.strip()

        for col, (lo, hi) in self.caps.items():
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lo, hi)

        cols_to_drop = [c for c in self.drop_cols if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        # Use drop_first=False for single-row inference, then align to the training
        # drop_first=True column list so reference categories remain all-zero.
        df = pd.get_dummies(df, columns=CATEGORICAL, drop_first=False, dtype=int)
        df = df.reindex(columns=self.base_features, fill_value=0)
        df = add_features(df)
        return df[self.expected_features]

    def transform_selective(
        self,
        record: dict,
        missing_groups: Iterable[str],
        selective_features: List[str],
        groups_map: Dict[str, List[str]],
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Preprocess and mask behavioral feature groups matching src/dependency_selective.py."""
        clean_record = {k: v for k, v in record.items() if k != "missing_groups"}
        df = pd.DataFrame([clean_record])

        for col in CATEGORICAL:
            df[col] = df[col].astype(str).str.strip()

        for col, (lo, hi) in self.caps.items():
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").clip(lo, hi)

        cols_to_drop = [c for c in self.drop_cols if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        df = pd.get_dummies(df, columns=CATEGORICAL, drop_first=False, dtype=int)
        df = df.reindex(columns=self.base_features, fill_value=0)
        df["Avg_Open_To_Buy"] = df["Credit_Limit"] - df["Total_Revolving_Bal"]
        df = add_features(df)

        masked_cols = set()
        for group in missing_groups:
            cols = [c for c in groups_map.get(group, []) if c in df.columns]
            for col in cols:
                df[col] = df[col].astype(float)
                df.loc[:, col] = np.nan
                masked_cols.add(col)
            if group in ("transaction_activity", "credit_utilization") and "Spend_to_Limit" in df.columns:
                df["Spend_to_Limit"] = np.nan
                masked_cols.add("Spend_to_Limit")

        return df[selective_features], sorted(masked_cols)
