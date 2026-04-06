import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

import matplotlib
matplotlib.use('Agg')

pd.set_option('display.max_columns', None)
sns.set(style="whitegrid")

# Create output folder
output_dir = "eda_plots"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 1. LOAD DATA

df = pd.read_csv("product_recommendation_data.csv")

# Drop unwanted columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
print(f"Dataset loaded successfully. Shape: {df.shape}")

# 2. BASIC INFO

print("\nHEAD:\n", df.head())
print("\nINFO:\n")
print(df.info())
print("\nDESCRIBE:\n", df.describe())

# 3. MISSING VALUES ANALYSIS

print("\n[MISSING VALUES]")
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100

missing_df = pd.DataFrame({
    "Missing Count": missing,
    "Missing %": missing_percent
}).sort_values(by="Missing %", ascending=False)

print(missing_df)

plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.savefig(os.path.join(output_dir, "missing_heatmap.png"))
plt.close()

# 4. DUPLICATE CHECK

print("\n[DUPLICATES]")
print("Duplicate rows:", df.duplicated().sum())

# 5. FEATURE IDENTIFICATION

target = 'Probability_of_Recommendation'
exclude_from_plots = ['Product_ID', 'Similar_Product_List']
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in df.select_dtypes(exclude=np.number).columns if c not in exclude_from_plots]

# 6. UNIVARIATE ANALYSIS

print("\nGenerating Univariate plots...")

for col in num_cols:
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    sns.histplot(df[col], kde=True, color='royalblue')
    plt.title(f"Distribution of {col}")
    plt.subplot(1,2,2)
    sns.boxplot(x=df[col], color='lightgrey')
    plt.title(f"Boxplot of {col}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"dist_{col}.png"))
    plt.close()

for col in cat_cols:
    if df[col].nunique() > 30:
        continue

    plt.figure(figsize=(10,6))
    df[col].value_counts().plot(kind='bar', color='seagreen')
    plt.title(f"{col} Frequency")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"count_{col}.png"))
    plt.close()

# 7. TARGET VARIABLE ANALYSIS (ADDED)

print("\n[Target Analysis]")

plt.figure(figsize=(8,5))
sns.histplot(df[target], kde=True, color='purple')
plt.title("Target Distribution")
plt.savefig(os.path.join(output_dir, "target_distribution.png"))
plt.close()

print("Target Summary:\n", df[target].describe())

# 8. OUTLIER DETECTION (IQR METHOD)

print("\n[OUTLIERS - IQR METHOD]")

def outlier_count(col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return ((df[col] < lower) | (df[col] > upper)).sum()

for col in num_cols:
    print(f"{col}: {outlier_count(col)} outliers")

# 9. BIVARIATE ANALYSIS

print("\nGenerating Bivariate plots...")

for col in num_cols:
    if col != target:
        plt.figure(figsize=(8,6))
        sns.scatterplot(data=df, x=col, y=target, alpha=0.4)
        plt.title(f"{col} vs {target}")
        plt.savefig(os.path.join(output_dir, f"{col}_vs_target.png"))
        plt.close()

for col in cat_cols:
    if df[col].nunique() <= 20:
        plt.figure(figsize=(12,6))
        sns.boxplot(data=df, x=col, y=target)
        plt.title(f"{col} vs Target")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{col}_vs_target.png"))
        plt.close()


# 10. CORRELATION + FEATURE IMPORTANCE 

print("\n[CORRELATION ANALYSIS]")

corr = df[num_cols].corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0)
plt.title("Correlation Heatmap")
plt.savefig(os.path.join(output_dir, "correlation.png"))
plt.close()

print("\n[FEATURE IMPORTANCE W.R.T TARGET]")
print(corr[target].sort_values(ascending=False))

# 11. MULTIVARIATE ANALYSIS 

print("\nGenerating Pairplot...")

sample_df = df[num_cols].sample(min(300, len(df)))
sns.pairplot(sample_df)
plt.savefig(os.path.join(output_dir, "pairplot.png"))
plt.close()

# 12. SKEWNESS + NORMALITY TEST 

print("\n[SKEWNESS]")
skew_vals = df[num_cols].skew()
print(skew_vals)

print("\n[NORMALITY TEST - SHAPIRO]")
for col in num_cols:
    stat, p = stats.shapiro(df[col].dropna())
    print(f"{col}: p-value = {p}")

# 13. MULTICOLLINEARITY (VIF)

print("\n[VIF - MULTICOLLINEARITY]")

vif_data = df[num_cols].dropna()

vif_df = pd.DataFrame()
vif_df["Feature"] = vif_data.columns
vif_df["VIF"] = [variance_inflation_factor(vif_data.values, i) for i in range(len(vif_data.columns))]

print(vif_df.sort_values(by="VIF", ascending=False))