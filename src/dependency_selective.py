"""Dependency-aware selective prediction pilot for controlled feature-group loss.

This is a controlled missing-information experiment, not evidence of real bank-system outages.
All decision scores are computed without test labels. The same RandomForest classifier family
is used for all four strategies; the missingness-aware variant is trained on augmented masked data.
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, f1_score)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import add_features
RNG = np.random.RandomState(42)
OUT = ROOT / "results" / "tables"; FIG = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

def load():
    Xtr = pd.read_csv(ROOT/"data/processed/X_train.csv")
    Xte = pd.read_csv(ROOT/"data/processed/X_test.csv")
    ytr = pd.read_csv(ROOT/"data/processed/y_train.csv").squeeze().astype(int)
    yte = pd.read_csv(ROOT/"data/processed/y_test.csv").squeeze().astype(int)
    Xtr["Avg_Open_To_Buy"] = Xtr["Credit_Limit"] - Xtr["Total_Revolving_Bal"]
    Xte["Avg_Open_To_Buy"] = Xte["Credit_Limit"] - Xte["Total_Revolving_Bal"]
    return add_features(Xtr), add_features(Xte), ytr, yte

GROUPS = {
    "transaction_activity": ["Total_Trans_Amt","Total_Trans_Ct","Total_Amt_Chng_Q4_Q1",
                             "Total_Ct_Chng_Q4_Q1","Avg_Trans_Value","Trans_Ct_per_Product"],
    "credit_utilization": ["Credit_Limit","Total_Revolving_Bal","Avg_Open_To_Buy","Avg_Utilization_Ratio","Spend_to_Limit"],
    "available_credit_field_only": ["Avg_Open_To_Buy"],
    "engagement": ["Months_Inactive_12_mon","Contacts_Count_12_mon","Total_Relationship_Count"]
}

def mask_group(X, group):
    Z=X.copy()
    cols=[c for c in GROUPS[group] if c in Z.columns]
    Z[cols]=Z[cols].astype(float)
    Z.loc[:,cols]=np.nan
    # Derived feature dependencies: remove Spend_to_Limit when either source is hidden;
    # Avg_Trans_Value and Trans_Ct_per_Product are removed with their source information.
    if group=="transaction_activity":
        Z["Spend_to_Limit"]=np.nan
    if group=="credit_utilization":
        Z["Spend_to_Limit"]=np.nan
    return Z

def fit_rf(X,y):
    imp=SimpleImputer(strategy="median", add_indicator=False)
    A=imp.fit_transform(X)
    model=RandomForestClassifier(n_estimators=80,min_samples_leaf=2,max_features="sqrt",
                                 class_weight="balanced",n_jobs=-1,random_state=42)
    model.fit(A,y)
    return imp,model

def probs(imp,model,X):
    return model.predict_proba(imp.transform(X))[:,1]

def top_coverage_mask(score, coverage=.80):
    # Accept the lowest-risk rows; no labels are used in selecting the cutoff.
    cutoff=np.quantile(score,1-coverage)
    accept=score<=cutoff
    # Resolve ties deterministically to achieve exact coverage.
    n=int(round(len(score)*coverage))
    order=np.argsort(score,kind="stable")
    accept=np.zeros(len(score),dtype=bool); accept[order[:n]]=True
    return accept

def dependency_scores(Xtrain, ytrain):
    # Out-of-fold development predictions estimate observed predictive loss when a
    # complete behavioral group is withheld. This avoids using the final test labels.
    from sklearn.metrics import average_precision_score
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
    yall=np.asarray(ytrain)
    full_oof=np.zeros(len(Xtrain))
    masked_oof={g:np.zeros(len(Xtrain)) for g in GROUPS}
    for tr,va in cv.split(Xtrain,ytrain):
        imp,model=fit_rf(Xtrain.iloc[tr],ytrain.iloc[tr])
        full_oof[va]=probs(imp,model,Xtrain.iloc[va])
        for g in GROUPS:
            masked_oof[g][va]=probs(imp,model,mask_group(Xtrain.iloc[va],g))
    full_ap=average_precision_score(yall,full_oof)
    benefits={}
    for g in GROUPS:
        masked_ap=average_precision_score(yall,masked_oof[g])
        benefits[g]=max(0.0,float(full_ap-masked_ap))
    # Recoverability proxy from training-only cross-group correlations.
    corr=Xtrain.corr(numeric_only=True).abs()
    recover={}
    for g,cols in GROUPS.items():
        cols=[c for c in cols if c in corr.columns]
        vals=[]
        for c in cols:
            others=[x for x in corr.columns if x not in cols and x!=c]
            vals.append(float(corr.loc[c,others].max()) if others else 0.0)
        recover[g]=float(np.mean(vals)) if vals else 0.0
    total=sum(benefits.values()) or 1.0
    benefit={g:v/total for g,v in benefits.items()}
    loss={g:benefit[g]*(1-recover[g]) for g in GROUPS}
    return benefits,recover,loss,full_ap

def apply_mixed_mask(X, seed=42):
    rng=np.random.RandomState(seed)
    groups=list(GROUPS)
    primary=np.array([groups[i % len(groups)] for i in rng.permutation(len(X))])
    # Randomly add a second independent group to 35% of customers.
    extra=rng.rand(len(X))<0.35
    masked=X.copy()
    group_sets=[]
    for i,g in enumerate(primary):
        chosen=[g]
        if extra[i]:
            alternatives=[x for x in groups if x!=g]
            chosen.append(alternatives[rng.randint(len(alternatives))])
        for gg in chosen:
            masked.iloc[i,:]=mask_group(masked.iloc[[i]],gg).iloc[0]
        group_sets.append(chosen)
    return masked,primary,group_sets

def main():
    Xtr,Xte,ytr,yte=load()
    Xa,Xv,ya,yv=train_test_split(Xtr,ytr,test_size=.25,stratify=ytr,random_state=42)
    imp,base=fit_rf(Xa,ya)
    base_cal=CalibratedClassifierCV(estimator=Pipeline([("imputer",SimpleImputer(strategy="median")),("rf",RandomForestClassifier(n_estimators=80,min_samples_leaf=2,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=42))]), method="sigmoid", cv=2)
    base_cal.fit(Xa,ya)
    augX=[Xa.copy()]; augy=[ya.copy()]
    for g in GROUPS:
        m=mask_group(Xa,g).copy()
        for c in list(Xa.columns): m[c+"__missing"]=m[c].isna().astype(int)
        augX.append(m); augy.append(ya.copy())
    aug=pd.concat(augX,ignore_index=True).fillna(0)
    miss_pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("rf",RandomForestClassifier(n_estimators=80,min_samples_leaf=2,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=42))])
    miss_cal=CalibratedClassifierCV(estimator=miss_pipe,method="sigmoid",cv=2)
    miss_cal.fit(aug,pd.concat(augy,ignore_index=True))
    feature_names=list(Xa.columns)
    benefits,recover,loss,oof_full_ap=dependency_scores(Xa,ya)

    # Validation corruption is generated from training data only.
    V, vprimary, vsets=apply_mixed_mask(Xv,seed=101)
    pv=base_cal.predict_proba(V)[:,1]
    uv=1-np.maximum(pv,1-pv)
    mv=V.copy()
    for c in feature_names: mv[c+"__missing"]=mv[c].isna().astype(int)
    mv=mv.reindex(columns=aug.columns,fill_value=0)
    pmv=miss_cal.predict_proba(mv)[:,1]
    umv=1-np.maximum(pmv,1-pmv)
    vamount=V.isna().mean(axis=1).to_numpy()
    vdep=np.array([sum(loss[g] for g in gs) for gs in vsets])+0.05*uv
    # Validation thresholds for a nominal 80% operational coverage.
    validation_thresholds={
        "imputation_confidence":float(np.quantile(uv,.80)),
        "missingness_aware_confidence":float(np.quantile(umv,.80)),
        "missing_amount":float(np.quantile(vamount,.80)),
        "dependency_aware":float(np.quantile(vdep,.80))
    }

    T,tprimary,tsets=apply_mixed_mask(Xte,seed=202)
    p=base_cal.predict_proba(T)[:,1]
    u=1-np.maximum(p,1-p)
    mt=T.copy()
    for c in feature_names: mt[c+"__missing"]=mt[c].isna().astype(int)
    mt=mt.reindex(columns=aug.columns,fill_value=0)
    pm=miss_cal.predict_proba(mt)[:,1]
    um=1-np.maximum(pm,1-pm)
    amount=T.isna().mean(axis=1).to_numpy()
    dep=np.array([sum(loss[g] for g in gs) for gs in tsets])+0.05*u
    # Ablations isolate each component of the proposed dependency score.
    benefit_only=np.array([sum((max(0.0,benefits[g]) for g in gs)) for gs in tsets])
    recoverability_only=np.array([sum((1.0-recover[g] for g in gs)) for gs in tsets])
    scores={"imputation_confidence":u,"missingness_aware_confidence":um,
            "missing_amount":amount,"dependency_aware":dep,
            "ablation_predictive_benefit_only":benefit_only,
            "ablation_recoverability_only":recoverability_only}
    methods=list(scores)
    yy=yte.to_numpy()
    # Full risk-coverage curves: select by scores only, labels are used only for risk.
    curve_rows=[]; summary_rows=[]
    for method,score in scores.items():
        pred=(pm>=.5).astype(int) if method=="missingness_aware_confidence" else (p>=.5).astype(int)
        pp=pm if method=="missingness_aware_confidence" else p
        for cov in [0.50,0.60,0.70,0.80,0.90,1.00]:
            accept=top_coverage_mask(score,cov)
            err=float(np.mean(pred[accept]!=yy[accept]))
            curve_rows.append({"method":method,"coverage":float(accept.mean()),"risk":err})
        accept=top_coverage_mask(score,.80)
        a_y=yy[accept]; a_pred=pred[accept]; a_prob=pp[accept]
        summary_rows.append({
            "method":method,"coverage":float(accept.mean()),
            "accepted_error_rate":float(np.mean(a_pred!=a_y)),
            "accepted_precision":float(precision_score(a_y,a_pred,zero_division=0)),
            "accepted_recall":float(recall_score(a_y,a_pred,zero_division=0)),
            "accepted_f1":float(f1_score(a_y,a_pred,zero_division=0)),
            "churn_class_coverage":float(np.sum(accept & (yy==1))/max(1,np.sum(yy==1))),
            "churners_referred":int(np.sum((~accept)&(yy==1))),
            "total_referred":int(np.sum(~accept)),
            "accepted_brier":float(brier_score_loss(a_y,a_prob)),
            "accepted_average_precision":float(average_precision_score(a_y,a_prob)) if len(np.unique(a_y))>1 else np.nan,
            "validation_80pct_score_cutoff":validation_thresholds.get(method, np.nan)
        })
    result=pd.DataFrame(summary_rows)
    result.to_csv(OUT/"dependency_aware_selective_results.csv",index=False)
    curves=pd.DataFrame(curve_rows); curves.to_csv(OUT/"selective_risk_coverage.csv",index=False)
    # Paired percentile-bootstrap intervals at the predeclared 80% coverage.
    # The decision scores and accepted sets are fixed before this descriptive uncertainty step.
    rng=np.random.RandomState(2026); B=1000; boot_rows=[]
    accepted_masks={m:top_coverage_mask(sc,.80) for m,sc in scores.items()}
    pred_map={m:((pm>=.5).astype(int) if m=="missingness_aware_confidence" else (p>=.5).astype(int)) for m in scores}
    for method in scores:
        idx=np.where(accepted_masks[method])[0]
        vals=[]
        for _ in range(B):
            sample=rng.choice(idx,size=len(idx),replace=True)
            vals.append(np.mean(pred_map[method][sample] != yy[sample]))
        boot_rows.append({"method":method,"metric":"accepted_error_rate","estimate":float(np.mean(pred_map[method][idx]!=yy[idx])),
                          "ci_2_5":float(np.quantile(vals,.025)),"ci_97_5":float(np.quantile(vals,.975)),"bootstrap_replicates":B})
    # Paired difference: dependency-aware accepted error minus each core comparator.
    for comparator in ["imputation_confidence","missingness_aware_confidence","missing_amount"]:
        common=accepted_masks["dependency_aware"] & accepted_masks[comparator]
        idx=np.where(common)[0]
        if len(idx):
            diffs=[]
            for _ in range(B):
                sample=rng.choice(idx,size=len(idx),replace=True)
                e_dep=np.mean(pred_map["dependency_aware"][sample]!=yy[sample])
                e_cmp=np.mean(pred_map[comparator][sample]!=yy[sample])
                diffs.append(e_dep-e_cmp)
            point=np.mean(pred_map["dependency_aware"][idx]!=yy[idx])-np.mean(pred_map[comparator][idx]!=yy[idx])
            boot_rows.append({"method":f"dependency_aware_minus_{comparator}","metric":"paired_error_difference_on_common_accepted_cases",
                "estimate":float(point),"ci_2_5":float(np.quantile(diffs,.025)),"ci_97_5":float(np.quantile(diffs,.975)),"bootstrap_replicates":B})
    pd.DataFrame(boot_rows).to_csv(OUT/"selective_bootstrap_uncertainty.csv",index=False)
    pd.DataFrame([{"group":g,"oof_predictive_loss":benefits[g],
                   "correlation_recoverability_proxy":recover[g],
                   "irrecoverable_predictive_loss_score":loss[g],"full_oof_average_precision":oof_full_ap} for g in GROUPS]).to_csv(
                       OUT/"dependency_group_audit.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for method,sub in curves.groupby("method"):
        ax.plot(sub.coverage,sub.risk,marker="o",label=method)
    ax.set_xlabel("Prediction coverage"); ax.set_ylabel("Risk (error rate among accepted cases)")
    ax.set_title("Risk–coverage curves under mixed behavioral information loss")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIG/"18_selective_risk_coverage.png",dpi=150); plt.close(fig)
    # Reliability diagram and Brier scores on validation predictions, with masked cases.
    from sklearn.calibration import calibration_curve
    fig,ax=plt.subplots(figsize=(6,5))
    for name,prob in [("Imputation + confidence",pv),("Missingness-aware",pmv)]:
        frac,mean=calibration_curve(yv,prob,n_bins=10,strategy="quantile")
        ax.plot(mean,frac,marker="o",label=name)
    ax.plot([0,1],[0,1],"k--",lw=1); ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction"); ax.set_title("Calibration on training validation masks")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG/"19_selective_calibration.png",dpi=150); plt.close(fig)
    print(result.to_string(index=False))
    print("\\nGroup audit:\\n",pd.read_csv(OUT/"dependency_group_audit.csv").to_string(index=False))

if __name__=="__main__": main()
