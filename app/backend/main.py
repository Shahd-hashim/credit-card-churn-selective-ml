"""FastAPI backend serving the saved calibrated XGBoost churn model."""
from contextlib import asynccontextmanager
import json
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.backend.preprocessing import ChurnPreprocessor
from app.backend.schemas import (
    CustomerInput,
    GroupLossDetail,
    HealthResponse,
    PredictionResponse,
    SelectiveCustomerInput,
    SelectivePredictionResponse,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "final_model.joblib"
SELECTIVE_MODEL_PATH = ROOT / "models" / "selective_model.joblib"
PREPROC_SUMMARY_PATH = ROOT / "data" / "processed" / "preprocessing_summary.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the saved model bundles and training preprocessing artifacts once on startup."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model bundle not found: {MODEL_PATH}")
    if not SELECTIVE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Selective model bundle not found: {SELECTIVE_MODEL_PATH}")
    if not PREPROC_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Preprocessing summary not found: {PREPROC_SUMMARY_PATH}")

    bundle = joblib.load(MODEL_PATH)
    selective_bundle = joblib.load(SELECTIVE_MODEL_PATH)
    with open(PREPROC_SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    app.state.model = bundle["model"]
    app.state.threshold = float(bundle["threshold"])
    app.state.features = list(bundle["features"])
    app.state.configuration = str(bundle.get("configuration", "unknown"))
    app.state.calibration = str(bundle.get("calibration", "unknown"))
    app.state.selective_bundle = selective_bundle
    app.state.preprocessor = ChurnPreprocessor(
        caps_fitted_on_train=summary["caps_fitted_on_train"],
        dropped_for_correlation=summary["dropped_for_correlation"],
        expected_features=app.state.features,
    )
    yield


app = FastAPI(
    title="Credit-Card Customer Churn Prediction API",
    description=(
        "Serves the trained, calibrated XGBoost churn model from models/final_model.joblib "
        "with the exact train-fitted preprocessing and 3 engineered features."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return clear, structured error details for invalid request payloads."""
    details = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", []) if part != "body"]
        field = ".".join(loc) if loc else "request"
        details.append(
            {
                "field": field,
                "message": err.get("msg", "Invalid value"),
                "type": err.get("type", "validation_error"),
            }
        )
    summary_text = "; ".join(f"{d['field']}: {d['message']}" for d in details)
    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid input",
            "message": summary_text or "Input validation failed.",
            "details": details,
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Verify the service is running and the serialized models are loaded."""
    model = getattr(app.state, "model", None)
    selective_bundle = getattr(app.state, "selective_bundle", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    selective_loaded = selective_bundle is not None
    selective_cutoff = (
        round(float(selective_bundle["validation_80pct_cutoff"]), 6)
        if selective_loaded
        else None
    )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_path=str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
        threshold=round(app.state.threshold, 4),
        n_features=len(app.state.features),
        configuration=app.state.configuration,
        calibration=app.state.calibration,
        selective_model_loaded=selective_loaded,
        selective_cutoff=selective_cutoff,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_churn(payload: CustomerInput) -> PredictionResponse:
    """Preprocess customer attributes and return a calibrated churn prediction."""
    model = getattr(app.state, "model", None)
    preprocessor = getattr(app.state, "preprocessor", None)
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor is not loaded.")

    features_df = preprocessor.transform(payload.model_dump())
    churn_prob = float(model.predict_proba(features_df)[0, 1])
    threshold = float(app.state.threshold)
    prediction = int(churn_prob >= threshold)
    predicted_class = "Attrited Customer" if prediction == 1 else "Existing Customer"
    confidence = churn_prob if prediction == 1 else (1.0 - churn_prob)

    if churn_prob >= 0.70:
        risk_level = "High"
    elif churn_prob >= threshold:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    return PredictionResponse(
        prediction=prediction,
        predicted_class=predicted_class,
        churn_probability=round(churn_prob, 4),
        confidence=round(confidence, 4),
        threshold=round(threshold, 4),
        risk_level=risk_level,
    )


@app.post(
    "/predict/selective",
    response_model=SelectivePredictionResponse,
    tags=["Selective Prediction (Research Gap)"],
)
def predict_selective(payload: SelectiveCustomerInput) -> SelectivePredictionResponse:
    """Evaluate dependency-aware selective prediction under missing behavioral feature groups."""
    selective_bundle = getattr(app.state, "selective_bundle", None)
    preprocessor = getattr(app.state, "preprocessor", None)
    if selective_bundle is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Selective model or preprocessor is not loaded.")

    sel_model = selective_bundle["model"]
    sel_features = selective_bundle["features"]
    groups_map = selective_bundle["groups"]
    benefits = selective_bundle["oof_predictive_loss"]
    recover = selective_bundle["correlation_recoverability_proxy"]
    loss = selective_bundle["irrecoverable_loss_score"]
    cutoff = float(selective_bundle["validation_80pct_cutoff"])
    uncertainty_weight = float(selective_bundle["uncertainty_weight"])
    threshold = float(selective_bundle.get("threshold", 0.5))

    X_sel, masked_columns = preprocessor.transform_selective(
        record=payload.model_dump(),
        missing_groups=payload.missing_groups,
        selective_features=sel_features,
        groups_map=groups_map,
    )

    churn_prob = float(sel_model.predict_proba(X_sel)[0, 1])
    confidence = max(churn_prob, 1.0 - churn_prob)
    uncertainty = 1.0 - confidence
    dep_score = sum(float(loss[g]) for g in payload.missing_groups) + uncertainty_weight * uncertainty
    should_defer = dep_score > cutoff

    breakdown = [
        GroupLossDetail(
            group=g,
            oof_predictive_loss=round(float(benefits[g]), 4),
            correlation_recoverability_proxy=round(float(recover[g]), 4),
            irrecoverable_loss_score=round(float(loss[g]), 4),
        )
        for g in payload.missing_groups
    ]

    if should_defer:
        decision = "DEFER"
        prediction = None
        predicted_class = "Deferred for Human Review"
        reason = (
            f"Dependency risk score ({dep_score:.6f}) exceeds the 80%-coverage cutoff "
            f"({cutoff:.6f}) due to irrecoverable missing information ({', '.join(payload.missing_groups)})."
        )
    else:
        decision = "ACCEPT"
        prediction = int(churn_prob >= threshold)
        predicted_class = "Attrited Customer" if prediction == 1 else "Existing Customer"
        if payload.missing_groups:
            reason = (
                f"Dependency risk score ({dep_score:.6f}) is within the 80%-coverage cutoff "
                f"({cutoff:.6f}); missing group(s) ({', '.join(payload.missing_groups)}) have low "
                f"irrecoverable predictive loss."
            )
        else:
            reason = (
                f"All behavioral feature groups are present; dependency risk score ({dep_score:.6f}) "
                f"is well below the 80%-coverage cutoff ({cutoff:.6f})."
            )

    return SelectivePredictionResponse(
        decision=decision,
        should_defer=should_defer,
        prediction=prediction,
        predicted_class=predicted_class,
        churn_probability=round(churn_prob, 4),
        confidence=round(confidence, 4),
        model_uncertainty=round(uncertainty, 6),
        dependency_risk_score=round(dep_score, 6),
        deferral_cutoff=round(cutoff, 6),
        missing_groups=list(payload.missing_groups),
        masked_columns=masked_columns,
        group_breakdown=breakdown,
        reason=reason,
        pilot_note=(
            "Exploratory controlled-masking pilot (calibrated RandomForest, median imputation). "
            "Correlation recoverability is a training-only proxy, not proof of exact reconstruction."
        ),
    )
