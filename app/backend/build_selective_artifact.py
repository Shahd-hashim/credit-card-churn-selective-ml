"""Build and save the dependency-aware selective prediction bundle once.

Imports directly from src/dependency_selective.py so the saved artifact matches
the documented research-gap pilot without retraining on FastAPI startup.

Run from project root:
    python -m app.backend.build_selective_artifact
"""
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dependency_selective import (  # noqa: E402
    GROUPS,
    apply_mixed_mask,
    dependency_scores,
    load,
)

OUTPUT_PATH = ROOT / "models" / "selective_model.joblib"


def build_and_save() -> Path:
    """Fit the calibrated selective-prediction RandomForest and save the bundle."""
    Xtr, _, ytr, _ = load()
    Xa, Xv, ya, _ = train_test_split(
        Xtr, ytr, test_size=0.25, stratify=ytr, random_state=42
    )

    base_cal = CalibratedClassifierCV(
        estimator=Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=80,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        method="sigmoid",
        cv=2,
    )
    base_cal.fit(Xa, ya)

    benefits, recover, loss, oof_full_ap = dependency_scores(Xa, ya)

    V, _, vsets = apply_mixed_mask(Xv, seed=101)
    pv = base_cal.predict_proba(V)[:, 1]
    uv = 1.0 - np.maximum(pv, 1.0 - pv)
    vdep = np.array([sum(loss[g] for g in gs) for gs in vsets]) + 0.05 * uv
    cutoff = float(np.quantile(vdep, 0.80))

    bundle = {
        "model": base_cal,
        "features": list(Xa.columns),
        "groups": GROUPS,
        "oof_predictive_loss": {k: float(v) for k, v in benefits.items()},
        "correlation_recoverability_proxy": {k: float(v) for k, v in recover.items()},
        "irrecoverable_loss_score": {k: float(v) for k, v in loss.items()},
        "full_oof_average_precision": float(oof_full_ap),
        "validation_80pct_cutoff": cutoff,
        "uncertainty_weight": 0.05,
        "threshold": 0.5,
        "model_family": "Calibrated RandomForest (sigmoid CV=2, median imputation)",
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUTPUT_PATH, compress=3)
    return OUTPUT_PATH


if __name__ == "__main__":
    out = build_and_save()
    saved = joblib.load(out)
    print("Saved:", out)
    print("Features count:", len(saved["features"]))
    print("Validation 80% cutoff:", round(saved["validation_80pct_cutoff"], 6))
    print("Irrecoverable loss scores:", saved["irrecoverable_loss_score"])
