"""Fixed-configuration calibrated final model (no hyperparameter search).

Uses the predeclared XGBoost configuration, feature-engineering ablation,
training-only out-of-fold threshold selection, and one supplementary holdout report.
The supplied holdout was inspected earlier in development and is NOT described as untouched.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
    average_precision_score, confusion_matrix, precision_recall_curve, f1_score,
    precision_score, recall_score, brier_score_loss)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from config import *
from feature_engineering import add_features, ENGINEERED
from train_baseline import load_data, build_model

CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

def main():
    X_tr, X_te, y_tr, y_te = load_data()
    Xf_tr, Xf_te = add_features(X_tr), add_features(X_te)
    pos_w = float((y_tr == 0).sum() / (y_tr == 1).sum())
    rows=[]
    for model_name in ["LogisticRegression", "RandomForest", "XGBoost"]:
        for label, A, B in [("original", X_tr, X_te), ("with engineered features", Xf_tr, Xf_te)]:
            pipe=build_model(model_name, "class_weight", pos_w)
            cvres=cross_validate(pipe,A,y_tr,cv=CV,scoring={"f1":"f1","pr_auc":"average_precision"},n_jobs=1)
            pipe.fit(A,y_tr); prob=pipe.predict_proba(B)[:,1]; pred=(prob>=.5).astype(int)
            rows.append(dict(model=model_name,features=label,n_features=A.shape[1],
                cv_f1=cvres["test_f1"].mean(),cv_pr_auc=cvres["test_pr_auc"].mean(),
                holdout_precision=precision_score(y_te,pred,zero_division=0),
                holdout_recall=recall_score(y_te,pred,zero_division=0),
                holdout_f1=f1_score(y_te,pred,zero_division=0),
                holdout_pr_auc=average_precision_score(y_te,prob)))
    abl=pd.DataFrame(rows).round(4); abl.to_csv(TAB_DIR/"final_feature_engineering_ablation.csv",index=False)
    # Fixed model configuration; no search/tuning is performed.
    best=build_model("XGBoost","class_weight",pos_w)
    # Threshold selection uses out-of-fold probabilities from calibrated models.
    calibrated=CalibratedClassifierCV(estimator=best,method="sigmoid",cv=CV,n_jobs=1)
    oof=cross_val_predict(calibrated,Xf_tr,y_tr,cv=CV,method="predict_proba",n_jobs=1)[:,1]
    prec,rec,thr=precision_recall_curve(y_tr,oof)
    f1s=2*prec[:-1]*rec[:-1]/(prec[:-1]+rec[:-1]+1e-12)
    threshold=float(thr[int(np.argmax(f1s))])
    calibrated.fit(Xf_tr,y_tr)
    proba=calibrated.predict_proba(Xf_te)[:,1]
    out=[]
    for label,t in [("default 0.5",.5),(f"OOF threshold {threshold:.3f}",threshold)]:
        pred=(proba>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y_te,pred).ravel()
        out.append(dict(model="XGBoost_fixed_config_calibrated",threshold=label,
            precision=precision_score(y_te,pred,zero_division=0),recall=recall_score(y_te,pred,zero_division=0),
            f1=f1_score(y_te,pred,zero_division=0),pr_auc=average_precision_score(y_te,proba),
            brier_score=brier_score_loss(y_te,proba),TN=tn,FP=fp,FN=fn,TP=tp))
    pd.DataFrame(out).round(4).to_csv(TAB_DIR/"final_test_results.csv",index=False)
    joblib.dump({"model":calibrated,"threshold":threshold,"features":list(Xf_tr.columns),
        "configuration":"fixed XGBoost; no hyperparameter search","calibration":"sigmoid CV on training only"},
        MODEL_DIR/"final_model.joblib",compress=3)
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    ConfusionMatrixDisplay.from_predictions(y_te,(proba>=threshold).astype(int),ax=ax,
        display_labels=["Existing","Attrited"],colorbar=False)
    ax.set_title(f"Calibrated XGBoost – supplementary holdout (threshold {threshold:.2f})")
    fig.tight_layout();fig.savefig(FIG_DIR/"14_final_confusion_matrix.png",dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    PrecisionRecallDisplay.from_predictions(y_te,proba,ax=ax,name="Calibrated XGBoost")
    ax.set_title("Supplementary holdout precision-recall curve")
    fig.tight_layout();fig.savefig(FIG_DIR/"15_final_pr_curve.png",dpi=130);plt.close(fig)
    frac,mean=calibration_curve(y_te,proba,n_bins=10,strategy="quantile")
    fig,ax=plt.subplots(figsize=(5.5,4.5));ax.plot(mean,frac,marker="o");ax.plot([0,1],[0,1],"k--")
    ax.set_xlabel("Mean predicted probability");ax.set_ylabel("Observed positive fraction")
    ax.set_title("Calibrated XGBoost reliability (supplementary holdout)")
    fig.tight_layout();fig.savefig(FIG_DIR/"20_final_calibration.png",dpi=130);plt.close(fig)
    print("Feature engineering ablation:\n",abl.to_string(index=False))
    print("Supplementary calibrated holdout results:\n",pd.DataFrame(out).to_string(index=False))
    print("No hyperparameter tuning was performed.")

if __name__=="__main__": main()
