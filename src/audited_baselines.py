"""Leakage-audited raw-data model comparison.

All learned preprocessing, feature selection, and SMOTENC are fitted inside each CV fold.
The same fixed stratified holdout is reserved for final reporting. The legacy baseline
table is retained as historical/exploratory because its one-hot SMOTE was not SMOTENC.
"""
from pathlib import Path
import sys, time
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from config import RANDOM_STATE, TEST_SIZE, TARGET, ID_COL, CATEGORICAL, NUMERIC
OUT=ROOT/"results"/"tables"; OUT.mkdir(parents=True,exist_ok=True)
NUM=NUMERIC.copy()
CAT=CATEGORICAL
CAT_START=len(NUM); CAT_END=CAT_START+len(CAT)

class FoldPreprocessor(BaseEstimator,TransformerMixin):
    def __init__(self, cap=True):
        self.cap=cap
    def fit(self,X,y=None):
        X=X.copy()
        self.numeric_=NUM.copy()
        self.categorical_=CAT.copy()
        self.caps_={}
        if self.cap:
            for c in self.numeric_:
                q1,q3=X[c].quantile(.25),X[c].quantile(.75)
                iqr=q3-q1
                self.caps_[c]=(q1-1.5*iqr,q3+1.5*iqr)
        self.encoder_=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1)
        self.encoder_.fit(X[self.categorical_].astype(str).fillna("Unknown"))
        self.medians_=X[self.numeric_].median()
        return self
    def transform(self,X):
        X=X.copy()
        n=X[self.numeric_].copy()
        for c,(lo,hi) in self.caps_.items(): n[c]=n[c].clip(lo,hi)
        n=n.fillna(self.medians_)
        c=self.encoder_.transform(X[self.categorical_].astype(str).fillna("Unknown"))
        return np.column_stack([n.to_numpy(dtype=float),c.astype(float)])

def make_model(name,strategy,cap=True,pos_weight=1.0):
    sampler=SMOTENC(categorical_features=list(range(CAT_START,CAT_END)),
                    random_state=RANDOM_STATE,k_neighbors=5) if strategy=="smotenc" else "passthrough"
    scale=StandardScaler() if name=="LogisticRegression" else "passthrough"
    enc=ColumnTransformer([
        ("num",scale,list(range(CAT_START))),
        ("cat",OneHotEncoder(handle_unknown="ignore"),list(range(CAT_START,CAT_END)))
    ])
    if name=="LogisticRegression":
        clf=LogisticRegression(max_iter=2000,class_weight="balanced" if strategy=="class_weight" else None,
                               random_state=RANDOM_STATE)
    elif name=="RandomForest":
        clf=RandomForestClassifier(n_estimators=60,min_samples_leaf=2,
              class_weight="balanced" if strategy=="class_weight" else None,
              n_jobs=-1,random_state=RANDOM_STATE)
    else:
        ratio=pos_weight
        clf=XGBClassifier(n_estimators=60,max_depth=4,learning_rate=.08,subsample=.9,
              colsample_bytree=.9,eval_metric="logloss",n_jobs=4,
              scale_pos_weight=ratio if strategy=="class_weight" else 1.0,
              random_state=RANDOM_STATE)
    return Pipeline([("prep",FoldPreprocessor(cap=cap)),("sampler",sampler),
                     ("encode",enc),("select",SelectKBest(mutual_info_classif,k=25)),
                     ("clf",clf)])

def main():
    raw=pd.read_csv(ROOT/"data"/"raw"/"BankChurners.csv").drop_duplicates()
    y=(raw[TARGET]=="Attrited Customer").astype(int)
    X=raw.drop(columns=[TARGET,ID_COL],errors="ignore")
    X[CAT]=X[CAT].astype(str).fillna("Unknown")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=TEST_SIZE,stratify=y,random_state=RANDOM_STATE)
    cv=StratifiedKFold(n_splits=2,shuffle=True,random_state=RANDOM_STATE)
    rows=[]
    for name in ["LogisticRegression","RandomForest","XGBoost"]:
        for strat in ["none","class_weight","smotenc"]:
            t=time.time()
            pos_weight=float((ytr==0).sum()/(ytr==1).sum())
            pipe=make_model(name,strat,cap=True,pos_weight=pos_weight)
            cvres=cross_validate(pipe,Xtr,ytr,cv=cv,
              scoring={"f1":"f1","recall":"recall","precision":"precision","pr_auc":"average_precision"},
              n_jobs=1)
            pipe.fit(Xtr,ytr)
            p=pipe.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
            rows.append({"model":name,"strategy":strat,
              "cv_f1":cvres["test_f1"].mean(),"cv_f1_std":cvres["test_f1"].std(),
              "cv_pr_auc":cvres["test_pr_auc"].mean(),"cv_pr_auc_std":cvres["test_pr_auc"].std(),
              "test_precision":precision_score(yte,pred,zero_division=0),
              "test_recall":recall_score(yte,pred,zero_division=0),
              "test_f1":f1_score(yte,pred,zero_division=0),
              "test_pr_auc":average_precision_score(yte,p),
              "test_roc_auc":roc_auc_score(yte,p),"seconds":round(time.time()-t,1)})
            print(rows[-1])
    pd.DataFrame(rows).round(4).to_csv(OUT/"audited_baseline_results.csv",index=False)
    # Uncapped-data baseline: same model and split, only train-fitted IQR capping changes.
    urows=[]
    for cap in [True,False]:
        pipe=make_model("XGBoost","class_weight",cap=cap,pos_weight=float((ytr==0).sum()/(ytr==1).sum()))
        cvres=cross_validate(pipe,Xtr,ytr,cv=cv,scoring="average_precision",n_jobs=1)
        pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
        urows.append({"outlier_capping":"train-fold IQR capping" if cap else "uncapped",
          "cv_pr_auc_mean":cvres["test_score"].mean(),
          "test_pr_auc":average_precision_score(yte,p),
          "test_precision":precision_score(yte,pred,zero_division=0),
          "test_recall":recall_score(yte,pred,zero_division=0),
          "test_f1":f1_score(yte,pred,zero_division=0)})
    pd.DataFrame(urows).round(4).to_csv(OUT/"capped_vs_uncapped.csv",index=False)
    print("CAPPED VS UNCAPPED",urows)
if __name__=="__main__": main()
