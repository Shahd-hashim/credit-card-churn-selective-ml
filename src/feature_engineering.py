"""Feature engineering: three interpretable behavioural ratios.

Division by zero is converted to NaN and handled by the downstream imputer.
"""
import numpy as np
import pandas as pd

def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    den = pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)
    num = pd.to_numeric(numerator, errors="coerce")
    return num / den

def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["Avg_Trans_Value"] = _safe_ratio(X["Total_Trans_Amt"], X["Total_Trans_Ct"])
    X["Trans_Ct_per_Product"] = _safe_ratio(X["Total_Trans_Ct"], X["Total_Relationship_Count"])
    X["Spend_to_Limit"] = _safe_ratio(X["Total_Trans_Amt"], X["Credit_Limit"])
    return X

ENGINEERED = ["Avg_Trans_Value", "Trans_Ct_per_Product", "Spend_to_Limit"]
