
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ── Setup ──────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("outputs", exist_ok=True)

print("=" * 55)
print("   Exploratory Data Analysis — Titanic Dataset")
print("=" * 55)

# ── 1. Load Data ───────────────────────────────────────────────────────────
# Load the Titanic dataset from local CSV
df = pd.read_csv("titanic.csv")
print(f"\n✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ── 2. Initial Inspection ──────────────────────────────────────────────────
print("\n── Shape & Columns ──")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("\nColumns:", list(df.columns))

print("\n── First 5 Rows ──")
print(df.head())

print("\n── Data Types ──")
print(df.dtypes)

# ── 3. Data Cleaning ───────────────────────────────────────────────────────
print("\n── Missing Values (Before Cleaning) ──")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
print(missing_df[missing_df["Missing Count"] > 0])

# Fill missing Age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin (too many missing values ~77%)
df.drop(columns=["Cabin"], inplace=True, errors="ignore")

# Remove duplicates
before = len(df)
df = df.drop_duplicates()
print(f"\n✅ Removed {before - len(df)} duplicate rows")

print("\n── Missing Values (After Cleaning) ──")
print(df.isnull().sum())

# ── 4. Feature Engineering ─────────────────────────────────────────────────
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
df["AgeGroup"] = pd.cut(df["Age"],
                         bins=[0, 12, 18, 35, 60, 100],
                         labels=["Child", "Teen", "Adult", "Middle-aged", "Senior"])
print("\n✅ New features created: FamilySize, IsAlone, AgeGroup")

# ── 5. Statistical Summary ─────────────────────────────────────────────────
print("\n── Statistical Summary (Numeric Columns) ──")
print(df.describe().round(2))

print("\n── Survival Rate ──")
print(f"Overall survival rate: {df['Survived'].mean() * 100:.1f}%")
print("\nSurvival by Gender:")
print(df.groupby("Sex")["Survived"].mean().mul(100).round(1).astype(str) + "%")
print("\nSurvival by Passenger Class:")
print(df.groupby("Pclass")["Survived"].mean().mul(100).round(1).astype(str) + "%")

# ── 6. Correlation Matrix ──────────────────────────────────────────────────
print("\n── Correlations with Survival ──")
numeric_cols = df.select_dtypes(include=np.number).columns
corr_matrix = df[numeric_cols].corr()
print(corr_matrix["Survived"].sort_values(ascending=False).round(3))

# ── 7. Visualizations ──────────────────────────────────────────────────────
print("\n── Generating Visualizations ──")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Titanic EDA — Aakash Singh", fontsize=16, fontweight="bold", y=1.01)

# 7.1 Survival Count
sns.countplot(ax=axes[0, 0], x="Survived", data=df, hue="Survived",
              palette={0: "#E74C3C", 1: "#2ECC71"}, legend=False)
axes[0, 0].set_title("Survival Count")
axes[0, 0].set_xticks([0, 1])
axes[0, 0].set_xticklabels(["Did Not Survive", "Survived"])
axes[0, 0].set_xlabel("")

# 7.2 Survival by Gender
sns.countplot(ax=axes[0, 1], x="Sex", hue="Survived", data=df, palette={0: "#E74C3C", 1: "#2ECC71"})
axes[0, 1].set_title("Survival by Gender")
axes[0, 1].legend(["Did Not Survive", "Survived"])

# 7.3 Age Distribution by Survival
sns.histplot(ax=axes[0, 2], data=df, x="Age", hue="Survived", bins=30,
             kde=True, palette={0: "#E74C3C", 1: "#2ECC71"})
axes[0, 2].set_title("Age Distribution by Survival")

# 7.4 Survival by Passenger Class
sns.countplot(ax=axes[1, 0], x="Pclass", hue="Survived", data=df,
              palette={0: "#E74C3C", 1: "#2ECC71"})
axes[1, 0].set_title("Survival by Passenger Class")
axes[1, 0].legend(["Did Not Survive", "Survived"])

# Fare Distribution (log scale)
sns.boxplot(ax=axes[1, 1], x="Pclass", y="Fare", data=df,
            hue="Pclass", palette="Blues", legend=False)
axes[1, 1].set_title("Fare by Passenger Class")
axes[1, 1].set_yscale("log")

# 7.6 Family Size vs Survival
sns.barplot(ax=axes[1, 2], x="FamilySize", y="Survived", data=df,
            hue="FamilySize", palette="viridis", legend=False)
axes[1, 2].set_title("Survival Rate by Family Size")
axes[1, 2].set_ylabel("Survival Rate")

plt.tight_layout()
plt.savefig("outputs/eda_plots.png", dpi=150, bbox_inches="tight")
print("✅ Saved: outputs/eda_plots.png")
plt.close()

# 7.7 Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, square=True, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap — Titanic Dataset", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150, bbox_inches="tight")
print("✅ Saved: outputs/correlation_heatmap.png")
plt.close()

# 7.8 Pair Plot
pair_cols = ["Age", "Fare", "FamilySize", "Survived"]
pair_data = df[pair_cols].copy()
pair_data["Survived"] = pair_data["Survived"].map({0: "Did Not Survive", 1: "Survived"})
pair_plot = sns.pairplot(pair_data, hue="Survived", palette=["#E74C3C", "#2ECC71"],
                          plot_kws={"alpha": 0.5}, diag_kind="kde")
pair_plot.fig.suptitle("Pair Plot — Key Features", y=1.02, fontsize=13, fontweight="bold")
pair_plot.savefig("outputs/pair_plot.png", dpi=120, bbox_inches="tight")
print("✅ Saved: outputs/pair_plot.png")
plt.close()

print("\n" + "=" * 55)
print("   ✅ Analysis Complete! Outputs saved in /outputs")
print("=" * 55)
