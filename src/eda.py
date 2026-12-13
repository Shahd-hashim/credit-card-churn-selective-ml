"""Exploratory Data Analysis: statistics, tests and figures.

Run:  python src/eda.py
Outputs: results/figures/*.png and results/tables/eda_*.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from config import *  # noqa: F401,F403
from preprocess import load_raw, clean

sns.set_theme(style="whitegrid", palette="Set2")
PAL = {0: "#4C9F70", 1: "#D1495B"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=130)
    plt.close(fig)


def main():
    raw = load_raw()
    df = clean(raw)
    num = [c for c in NUMERIC]

    # ---------- statistical analysis ----------
    desc = df[num].describe().T
    desc["skew"] = df[num].skew()
    desc["kurtosis"] = df[num].kurtosis()
    desc.round(3).to_csv(TAB_DIR / "eda_descriptive_statistics.csv")

    # numeric: Mann-Whitney U (churn vs. existing) + effect size (rank-biserial)
    rows = []
    for c in num:
        a, b = df.loc[df[TARGET_BIN] == 1, c], df.loc[df[TARGET_BIN] == 0, c]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rb = 1 - 2 * u / (len(a) * len(b))      # rank-biserial correlation
        rows.append(dict(feature=c, mean_churned=a.mean(), mean_existing=b.mean(),
                         median_churned=a.median(), median_existing=b.median(),
                         mannwhitney_p=p, rank_biserial=rb))
    num_tests = pd.DataFrame(rows).sort_values("rank_biserial", key=abs, ascending=False)
    num_tests.round(5).to_csv(TAB_DIR / "eda_numeric_vs_churn_tests.csv", index=False)

    # categorical: churn rate + chi-square + Cramer's V
    rows, rate_tables = [], {}
    for c in CATEGORICAL:
        ct = pd.crosstab(df[c], df[TARGET_BIN])
        chi2, p, _, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append(dict(feature=c, chi2=chi2, p_value=p, cramers_v=v))
        rate_tables[c] = (ct[1] / ct.sum(axis=1)).sort_values(ascending=False)
    pd.DataFrame(rows).sort_values("cramers_v", ascending=False).round(5).to_csv(
        TAB_DIR / "eda_categorical_vs_churn_tests.csv", index=False)
    pd.concat(rate_tables, names=["feature", "category"]).rename("churn_rate").round(4).to_csv(
        TAB_DIR / "eda_churn_rate_by_category.csv")

    # ---------- visualisations ----------
    # 1 target distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    vc = df[TARGET_BIN].map({0: "Existing", 1: "Attrited"}).value_counts()
    ax.bar(vc.index, vc.values, color=[PAL[0], PAL[1]])
    for i, v in enumerate(vc.values):
        ax.text(i, v + 80, f"{v}\n({v / len(df):.1%})", ha="center")
    ax.set_title("Target class distribution"); ax.set_ylabel("Customers"); ax.set_ylim(0, vc.max() * 1.18)
    save(fig, "01_target_distribution.png")

    # 2 histograms of numeric features
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    for ax, c in zip(axes.ravel(), num):
        sns.histplot(df[c], bins=30, kde=True, ax=ax, color="#4C72B0")
        ax.set_title(f"{c} (skew={df[c].skew():.2f})", fontsize=9); ax.set_xlabel("")
    for ax in axes.ravel()[len(num):]:
        ax.axis("off")
    save(fig, "02_numeric_histograms.png")

    # 3 boxplots for outliers
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    for ax, c in zip(axes.ravel(), num):
        sns.boxplot(x=df[c], ax=ax, color="#8DA0CB", fliersize=2)
        ax.set_title(c, fontsize=9); ax.set_xlabel("")
    for ax in axes.ravel()[len(num):]:
        ax.axis("off")
    save(fig, "03_numeric_boxplots_outliers.png")

    # 4 key numeric features by churn (violin)
    key = ["Total_Trans_Ct", "Total_Trans_Amt", "Total_Ct_Chng_Q4_Q1",
           "Total_Revolving_Bal", "Avg_Utilization_Ratio", "Months_Inactive_12_mon",
           "Contacts_Count_12_mon", "Total_Relationship_Count"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, c in zip(axes.ravel(), key):
        sns.boxplot(data=df, x=TARGET_BIN, y=c, hue=TARGET_BIN, palette=PAL, ax=ax, legend=False, fliersize=2)
        ax.set_xticks([0, 1], ["Existing", "Attrited"]); ax.set_xlabel(""); ax.set_title(c, fontsize=10)
    save(fig, "04_key_features_by_churn.png")

    # 5 churn rate by categorical
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, c in zip(axes, CATEGORICAL):
        r = rate_tables[c].sort_index()
        ax.bar(r.index.astype(str), r.values * 100, color="#D1495B")
        ax.axhline(df[TARGET_BIN].mean() * 100, ls="--", color="k", lw=1)
        ax.set_title(c, fontsize=10); ax.set_ylabel("Churn rate (%)")
        ax.tick_params(axis="x", rotation=40)
    save(fig, "05_churn_rate_by_category.png")

    # 6 correlation heatmap
    corr = df[num + [TARGET_BIN]].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                annot_kws={"size": 7}, cbar_kws={"shrink": .8})
    ax.set_title("Pearson correlation matrix (incl. Churn)")
    save(fig, "06_correlation_heatmap.png")

    # 7 correlation with churn
    cc = corr[TARGET_BIN].drop(TARGET_BIN).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(cc.index, cc.values, color=["#D1495B" if v > 0 else "#4C9F70" for v in cc.values])
    ax.set_title("Correlation of each numeric feature with Churn"); ax.set_xlabel("Pearson r")
    save(fig, "07_correlation_with_churn.png")

    # 8 scatter: transaction count vs amount
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.scatterplot(data=df.sample(3000, random_state=RANDOM_STATE), x="Total_Trans_Ct", y="Total_Trans_Amt",
                    hue=TARGET_BIN, palette=PAL, alpha=.55, s=18, ax=ax)
    ax.set_title("Transaction count vs. amount"); ax.legend(title="Churn (1=Attrited)")
    save(fig, "08_scatter_trans_ct_vs_amt.png")

    # 9 age distribution + credit limit by churn
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.kdeplot(data=df, x="Customer_Age", hue=TARGET_BIN, palette=PAL, fill=True, common_norm=False, ax=axes[0])
    sns.kdeplot(data=df, x="Credit_Limit", hue=TARGET_BIN, palette=PAL, fill=True, common_norm=False, ax=axes[1])
    axes[0].set_title("Age by churn"); axes[1].set_title("Credit limit by churn")
    save(fig, "09_age_creditlimit_by_churn.png")

    print("EDA complete: figures ->", FIG_DIR)
    print(num_tests[["feature", "mean_churned", "mean_existing", "mannwhitney_p", "rank_biserial"]].round(4).to_string(index=False))
    print(pd.read_csv(TAB_DIR / "eda_categorical_vs_churn_tests.csv").to_string(index=False))
    print(cc.round(3).to_string())


if __name__ == "__main__":
    main()
