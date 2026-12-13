"""Central configuration for the Credit-Card Customer Churn Prediction pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "BankChurners.csv"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Attrition_Flag"          # raw target column
TARGET_BIN = "Churn"               # 1 = Attrited Customer, 0 = Existing Customer
ID_COL = "CLIENTNUM"

CATEGORICAL = ["Gender", "Education_Level", "Marital_Status",
               "Income_Category", "Card_Category"]
NUMERIC = ["Customer_Age", "Dependent_count", "Months_on_book",
           "Total_Relationship_Count", "Months_Inactive_12_mon",
           "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
           "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt",
           "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio"]

# Continuous, skewed variables that are winsorised (IQR rule, train-fitted)
OUTLIER_COLS = ["Customer_Age", "Credit_Limit", "Avg_Open_To_Buy",
                "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct",
                "Total_Ct_Chng_Q4_Q1"]
CORR_THRESHOLD = 0.90              # drop one of a pair with |r| above this

for d in (PROC_DIR, MODEL_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)
