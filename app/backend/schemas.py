"""Pydantic schemas for the Credit-Card Customer Churn Prediction API."""
from typing import Dict, List, Literal, Optional, Set
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MissingGroupName = Literal[
    "transaction_activity",
    "credit_utilization",
    "available_credit_field_only",
    "engagement",
]

GROUP_RAW_FIELDS: Dict[str, Set[str]] = {
    "transaction_activity": {
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Ct_Chng_Q4_Q1",
    },
    "credit_utilization": {
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Avg_Open_To_Buy",
        "Avg_Utilization_Ratio",
    },
    "available_credit_field_only": {"Avg_Open_To_Buy"},
    "engagement": {
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Total_Relationship_Count",
    },
}

_REQUIRED_UNLESS_MASKED: Set[str] = {
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
}


class CustomerInput(BaseModel):
    """Validated customer record matching raw BankChurners predictor columns."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Customer_Age": 39,
                "Gender": "M",
                "Dependent_count": 2,
                "Education_Level": "Unknown",
                "Marital_Status": "Married",
                "Income_Category": "$120K +",
                "Card_Category": "Blue",
                "Months_on_book": 36,
                "Total_Relationship_Count": 6,
                "Months_Inactive_12_mon": 3,
                "Contacts_Count_12_mon": 3,
                "Credit_Limit": 34516.0,
                "Total_Revolving_Bal": 2517,
                "Total_Amt_Chng_Q4_Q1": 1.052,
                "Total_Trans_Amt": 7866,
                "Total_Trans_Ct": 63,
                "Total_Ct_Chng_Q4_Q1": 0.75,
                "Avg_Utilization_Ratio": 0.073,
            }
        },
    )

    Customer_Age: int = Field(..., ge=18, le=100, description="Customer age in years (18-100).")
    Gender: Literal["F", "M"] = Field(..., description="Customer gender ('F' or 'M').")
    Dependent_count: int = Field(..., ge=0, le=20, description="Number of dependents (0-20).")
    Education_Level: Literal[
        "College",
        "Doctorate",
        "Graduate",
        "High School",
        "Post-Graduate",
        "Uneducated",
        "Unknown",
    ] = Field(..., description="Highest recorded education level.")
    Marital_Status: Literal["Divorced", "Married", "Single", "Unknown"] = Field(
        ..., description="Marital status category."
    )
    Income_Category: Literal[
        "$120K +",
        "$40K - $60K",
        "$60K - $80K",
        "$80K - $120K",
        "Less than $40K",
        "Unknown",
    ] = Field(..., description="Annual income bracket.")
    Card_Category: Literal["Blue", "Gold", "Platinum", "Silver"] = Field(
        ..., description="Credit card tier."
    )
    Months_on_book: int = Field(..., ge=1, le=120, description="Tenure with the bank in months (1-120).")
    Total_Relationship_Count: int = Field(
        ..., ge=1, le=20, description="Total number of bank products held (1-20)."
    )
    Months_Inactive_12_mon: int = Field(
        ..., ge=0, le=12, description="Inactive months in the last 12 months (0-12)."
    )
    Contacts_Count_12_mon: int = Field(
        ..., ge=0, le=20, description="Customer service contacts in the last 12 months (0-20)."
    )
    Credit_Limit: float = Field(..., gt=0, le=500000, description="Credit card limit (> 0).")
    Total_Revolving_Bal: float = Field(..., ge=0, le=500000, description="Total revolving balance (>= 0).")
    Total_Amt_Chng_Q4_Q1: float = Field(
        ..., ge=0, le=20, description="Ratio of Q4 to Q1 transaction amount (>= 0)."
    )
    Total_Trans_Amt: float = Field(
        ..., ge=0, le=500000, description="Total transaction amount over the last 12 months (>= 0)."
    )
    Total_Trans_Ct: int = Field(
        ..., ge=1, le=1000, description="Total transaction count over the last 12 months (>= 1)."
    )
    Total_Ct_Chng_Q4_Q1: float = Field(
        ..., ge=0, le=20, description="Ratio of Q4 to Q1 transaction count (>= 0)."
    )
    Avg_Utilization_Ratio: float = Field(
        ..., ge=0.0, le=1.0, description="Average card utilization ratio (0.0-1.0)."
    )
    Avg_Open_To_Buy: Optional[float] = Field(
        default=None,
        ge=0,
        description="Optional; dropped during preprocessing due to collinearity with Credit_Limit.",
    )

    @field_validator(
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
        mode="before",
    )
    @classmethod
    def _strip_category_whitespace(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value


class PredictionResponse(BaseModel):
    """Prediction output with calibrated churn probability and decision metadata."""

    prediction: int = Field(..., description="Binary class label (1 = Attrited Customer, 0 = Existing Customer).")
    predicted_class: Literal["Existing Customer", "Attrited Customer"]
    churn_probability: float = Field(..., description="Calibrated probability of churn.")
    confidence: float = Field(..., description="Calibrated probability of the predicted class.")
    threshold: float = Field(..., description="OOF F1-optimal classification threshold.")
    risk_level: Literal["Low", "Moderate", "High"]


class HealthResponse(BaseModel):
    """Service health and loaded model metadata."""

    status: str
    model_loaded: bool
    model_path: str
    threshold: float
    n_features: int
    configuration: str
    calibration: str
    selective_model_loaded: bool
    selective_cutoff: Optional[float] = None


class SelectiveCustomerInput(BaseModel):
    """Customer record plus simulated missing behavioral feature groups."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "missing_groups": ["transaction_activity"],
                "Customer_Age": 39,
                "Gender": "M",
                "Dependent_count": 2,
                "Education_Level": "Unknown",
                "Marital_Status": "Married",
                "Income_Category": "$120K +",
                "Card_Category": "Blue",
                "Months_on_book": 36,
                "Total_Relationship_Count": 6,
                "Months_Inactive_12_mon": 3,
                "Contacts_Count_12_mon": 3,
                "Credit_Limit": 34516.0,
                "Total_Revolving_Bal": 2517,
                "Total_Amt_Chng_Q4_Q1": None,
                "Total_Trans_Amt": None,
                "Total_Trans_Ct": None,
                "Total_Ct_Chng_Q4_Q1": None,
                "Avg_Utilization_Ratio": 0.073,
            }
        },
    )

    missing_groups: List[MissingGroupName] = Field(
        default_factory=list,
        description="Behavioral feature groups simulated as unavailable/missing.",
    )
    Customer_Age: int = Field(..., ge=18, le=100, description="Customer age in years (18-100).")
    Gender: Literal["F", "M"] = Field(..., description="Customer gender ('F' or 'M').")
    Dependent_count: int = Field(..., ge=0, le=20, description="Number of dependents (0-20).")
    Education_Level: Literal[
        "College",
        "Doctorate",
        "Graduate",
        "High School",
        "Post-Graduate",
        "Uneducated",
        "Unknown",
    ] = Field(..., description="Highest recorded education level.")
    Marital_Status: Literal["Divorced", "Married", "Single", "Unknown"] = Field(
        ..., description="Marital status category."
    )
    Income_Category: Literal[
        "$120K +",
        "$40K - $60K",
        "$60K - $80K",
        "$80K - $120K",
        "Less than $40K",
        "Unknown",
    ] = Field(..., description="Annual income bracket.")
    Card_Category: Literal["Blue", "Gold", "Platinum", "Silver"] = Field(
        ..., description="Credit card tier."
    )
    Months_on_book: int = Field(..., ge=1, le=120, description="Tenure with the bank in months (1-120).")
    Total_Relationship_Count: Optional[int] = Field(
        default=None, ge=1, le=20, description="Total number of bank products held (1-20)."
    )
    Months_Inactive_12_mon: Optional[int] = Field(
        default=None, ge=0, le=12, description="Inactive months in the last 12 months (0-12)."
    )
    Contacts_Count_12_mon: Optional[int] = Field(
        default=None, ge=0, le=20, description="Customer service contacts in the last 12 months (0-20)."
    )
    Credit_Limit: Optional[float] = Field(
        default=None, gt=0, le=500000, description="Credit card limit (> 0)."
    )
    Total_Revolving_Bal: Optional[float] = Field(
        default=None, ge=0, le=500000, description="Total revolving balance (>= 0)."
    )
    Total_Amt_Chng_Q4_Q1: Optional[float] = Field(
        default=None, ge=0, le=20, description="Ratio of Q4 to Q1 transaction amount (>= 0)."
    )
    Total_Trans_Amt: Optional[float] = Field(
        default=None, ge=0, le=500000, description="Total transaction amount over the last 12 months (>= 0)."
    )
    Total_Trans_Ct: Optional[int] = Field(
        default=None, ge=1, le=1000, description="Total transaction count over the last 12 months (>= 1)."
    )
    Total_Ct_Chng_Q4_Q1: Optional[float] = Field(
        default=None, ge=0, le=20, description="Ratio of Q4 to Q1 transaction count (>= 0)."
    )
    Avg_Utilization_Ratio: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Average card utilization ratio (0.0-1.0)."
    )
    Avg_Open_To_Buy: Optional[float] = Field(
        default=None,
        ge=0,
        description="Optional; derived/dropped during preprocessing.",
    )

    @field_validator(
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
        mode="before",
    )
    @classmethod
    def _strip_category_whitespace(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("missing_groups", mode="after")
    @classmethod
    def _deduplicate_groups(cls, value: List[MissingGroupName]) -> List[MissingGroupName]:
        seen = set()
        deduped = []
        for g in value:
            if g not in seen:
                seen.add(g)
                deduped.append(g)
        return deduped

    @model_validator(mode="after")
    def _require_unmasked_fields(self) -> "SelectiveCustomerInput":
        masked_raw_fields: Set[str] = set()
        for group in self.missing_groups:
            masked_raw_fields.update(GROUP_RAW_FIELDS[group])
        missing_required = sorted(
            field
            for field in (_REQUIRED_UNLESS_MASKED - masked_raw_fields)
            if getattr(self, field) is None
        )
        if missing_required:
            raise ValueError(
                f"Missing required field(s) not covered by missing_groups: {', '.join(missing_required)}"
            )
        return self


class GroupLossDetail(BaseModel):
    """Out-of-fold predictive loss and recoverability proxy for one missing group."""

    group: MissingGroupName
    oof_predictive_loss: float
    correlation_recoverability_proxy: float
    irrecoverable_loss_score: float


class SelectivePredictionResponse(BaseModel):
    """Selective-prediction output deciding whether to accept or defer to human review."""

    decision: Literal["ACCEPT", "DEFER"]
    should_defer: bool
    prediction: Optional[int] = Field(
        default=None,
        description="Binary class label when accepted (1 = Attrited, 0 = Existing), or null when deferred.",
    )
    predicted_class: Literal[
        "Existing Customer", "Attrited Customer", "Deferred for Human Review"
    ]
    churn_probability: float
    confidence: float
    model_uncertainty: float
    dependency_risk_score: float
    deferral_cutoff: float
    missing_groups: List[MissingGroupName]
    masked_columns: List[str]
    group_breakdown: List[GroupLossDetail]
    reason: str
    pilot_note: str
