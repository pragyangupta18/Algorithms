# title: Exploratory Data Analysis & Feature Engineering
# family: Preprocessing
# level: Beginner
# summary: Look at the data first: distributions, correlations, scaling, encoding and missing values.
# idea: EDA reveals skew, outliers and correlated features before modelling. Scaling (standard, min-max, robust) puts features on comparable ranges; log transforms tame skew; imputation fills gaps; one-hot encoding turns categories into numbers; feature selection keeps the informative ones.
# pros: Prevents garbage-in-garbage-out | Often gives bigger gains than a fancier model
# cons: Needs domain judgement | Leakage if you fit transforms on test data
# tags: EDA, scaling, imputation, feature selection, pandas
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer
from sklearn.feature_selection import mutual_info_regression

df = load_diabetes(as_frame=True).frame
rng = np.random.default_rng(0)
df["income"] = np.exp(rng.normal(10, 0.9, len(df)))  # heavily skewed feature
df.loc[rng.choice(len(df), 40, replace=False), "bmi"] = np.nan  # missing values
print(df[["age", "bmi", "income", "target"]].describe().round(2).to_string())
print("\nmissing per column:\n", df.isna().sum()[lambda s: s > 0].to_string())
df["bmi"] = df["bmi"].fillna(df["bmi"].median())
feat = df.drop(columns="target")
mi = pd.Series(
    mutual_info_regression(feat, df["target"], random_state=0), feat.columns
).sort_values()

fig, ax = plt.subplots(2, 3, figsize=(15, 7))
corr = df.corr()
im = ax[0, 0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax[0, 0].grid(False)
ax[0, 0].set(xticks=range(len(corr)), yticks=range(len(corr)), title="Correlation matrix")
ax[0, 0].set_xticklabels(corr.columns, rotation=90, fontsize=7)
ax[0, 0].set_yticklabels(corr.columns, fontsize=7)
ax[0, 1].hist(df["income"], 40, color="#ea4335")
ax[0, 1].set_title("Skewed feature: income")
ax[0, 2].hist(np.log(df["income"]), 40, color="#34a853")
ax[0, 2].set_title("After log transform")
for lab, sc in [
    ("Standard", StandardScaler()),
    ("MinMax", MinMaxScaler()),
    ("Robust", RobustScaler()),
    ("Yeo-Johnson", PowerTransformer()),
]:
    ax[1, 0].hist(sc.fit_transform(df[["income"]]), 40, alpha=0.5, label=lab)
ax[1, 0].legend(fontsize=8)
ax[1, 0].set_title("Scalers applied to income")
ax[1, 1].barh(mi.index, mi.values, color="#1a73e8")
ax[1, 1].set_title("Mutual information with target")
ax[1, 2].scatter(df["bmi"], df["target"], c=df["s5"], cmap="viridis", s=10)
ax[1, 2].set(title="bmi vs target (colour = s5)", xlabel="bmi")
plt.tight_layout()
plt.show()
