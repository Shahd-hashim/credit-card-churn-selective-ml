"""Baseline models for churn prediction with three imbalance strategies.

Models:      Logistic Regression, Random Forest, XGBoost
Strategies:  none | class_weight (cost-sensitive) | SMOTE (inside CV pipeline)
Run:  python src/train_baseline.py   (needs data/processed/* from preprocess.py)
Outputs: models/*.joblib, results/tables/baseline_*.csv, results/figures/1x_*.png
"""
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve, accuracy_score, balanced_accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import *  # noqa: F401,F403


def load_data():
    X_tr = pd.read_csv(PROC_DIR / "X_train.csv"); X_te = pd.read_csv(PROC_DIR / "X_test.csv")
    y_tr = pd.read_csv(PROC_DIR / "y_train.csv").squeeze(); y_te = pd.read_csv(PROC_DIR / "y_test.csv").squeeze()
    return X_tr, X_te, y_tr, y_te


def build_model(name: str, strategy: str, pos_weight: float):
    cw = "balanced" if strategy == "class_weight" else None
    if name == "LogisticRegression":
        clf = LogisticRegression(max_iter=2000, class_weight=cw, random_state=RANDOM_STATE)
        steps = [("scaler", StandardScaler())]
    elif name == "RandomForest":
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight=cw,
                                     n_jobs=-1, random_state=RANDOM_STATE)
        steps = []
    elif name == "XGBoost":
        clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
                            colsample_bytree=0.9, eval_metric="logloss", n_jobs=4,
                            scale_pos_weight=pos_weight if strategy == "class_weight" else 1.0,
                            random_state=RANDOM_STATE)
        steps = []
    else:
        raise ValueError(name)
    if strategy == "smote":
        steps = [("smote", SMOTE(random_state=RANDOM_STATE))] + steps
    return ImbPipeline(steps + [("clf", clf)])


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), balanced_acc=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred), recall=recall_score(y, pred),
                f1=f1_score(y, pred), roc_auc=roc_auc_score(y, proba),
                pr_auc=average_precision_score(y, proba)), proba, pred


def main():
    X_tr, X_te, y_tr, y_te = load_data()
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"f1": "f1", "recall": "recall", "precision": "precision",
               "roc_auc": "roc_auc", "pr_auc": "average_precision"}
    models = ["LogisticRegression", "RandomForest", "XGBoost"]
    strategies = ["none", "class_weight", "smote"]

    rows, probas, fitted = [], {}, {}
    for m in models:
        for s in strategies:
            t0 = time.time()
            pipe = build_model(m, s, pos_weight)
            cvres = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
            pipe.fit(X_tr, y_tr)
            test, proba, pred = evaluate(pipe, X_te, y_te)
            row = dict(model=m, strategy=s,
                       **{f"cv_{k}": cvres[f"test_{k}"].mean() for k in scoring},
                       **{f"cv_{k}_std": cvres[f"test_{k}"].std() for k in ("f1", "pr_auc")},
                       **{f"test_{k}": v for k, v in test.items()},
                       tn_fp_fn_tp=str(confusion_matrix(y_te, pred).ravel().tolist()),
                       seconds=round(time.time() - t0, 1))
            rows.append(row); probas[(m, s)] = proba; fitted[(m, s)] = pipe
            joblib.dump(pipe, MODEL_DIR / f"{m}_{s}.joblib", compress=3)
            print(f"{m:19s} {s:12s} cvF1={row['cv_f1']:.3f} testF1={row['test_f1']:.3f} "
                  f"testRecall={row['test_recall']:.3f} PR-AUC={row['test_pr_auc']:.3f} ({row['seconds']}s)")

    res = pd.DataFrame(rows).round(4)
    res.to_csv(TAB_DIR / "baseline_results.csv", index=False)

    # best model by CV PR-AUC (selection never uses the test set)
    best = res.sort_values("cv_pr_auc", ascending=False).iloc[0]
    best_key = (best["model"], best["strategy"])
    joblib.dump(fitted[best_key], MODEL_DIR / "best_baseline_model.joblib", compress=3)
    print("Best by CV PR-AUC:", best_key)

    # ---- figures ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for (m, s), p in probas.items():
        if s != "class_weight":
            continue
        fpr, tpr, _ = roc_curve(y_te, p); pr, rc, _ = precision_recall_curve(y_te, p)
        axes[0].plot(fpr, tpr, label=f"{m} (AUC={roc_auc_score(y_te, p):.3f})")
        axes[1].plot(rc, pr, label=f"{m} (AP={average_precision_score(y_te, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=.8); axes[0].set_title("ROC curves (class-weighted, test set)")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend()
    axes[1].axhline(y_te.mean(), color="k", ls="--", lw=.8); axes[1].set_title("Precision-Recall curves (class-weighted, test set)")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "10_roc_pr_curves.png", dpi=130); plt.close(fig)

    piv = res.pivot(index="model", columns="strategy", values="test_f1")[strategies]
    fig, ax = plt.subplots(figsize=(7, 4.2)); piv.plot.bar(ax=ax, rot=0)
    ax.set_ylabel("Test F1 (churn class)"); ax.set_title("Effect of imbalance strategy on F1"); ax.set_ylim(0, 1.18); ax.legend(ncol=3, loc="upper center")
    fig.tight_layout(); fig.savefig(FIG_DIR / "11_imbalance_strategy_f1.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, m in zip(axes, models):
        cm = confusion_matrix(y_te, (probas[(m, "class_weight")] >= .5).astype(int))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Existing", "Attrited"]); ax.set_yticks([0, 1], ["Existing", "Attrited"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{m} (class-weighted)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "12_confusion_matrices.png", dpi=130); plt.close(fig)

    rf = fitted[("RandomForest", "class_weight")].named_steps["clf"]
    imp = pd.Series(rf.feature_importances_, index=X_tr.columns).sort_values()
    imp.sort_values(ascending=False).round(5).to_csv(TAB_DIR / "baseline_rf_feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(7, 8)); imp.tail(20).plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("Random Forest feature importance (top 20)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "13_rf_feature_importance.png", dpi=130); plt.close(fig)
    print(res[["model", "strategy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
