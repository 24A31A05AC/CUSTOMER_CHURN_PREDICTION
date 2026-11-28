"""
Customer Churn Prediction Using Classification Models
Step 3: Exploratory Data Analysis (EDA)

Dataset: IBM Telco Customer Churn (WA_Fn-UseC_-Telco-Customer-Churn.csv)
Libraries: pandas, matplotlib, seaborn

Every number printed by this script comes directly from the dataset.
All figures are saved into the folder "eda_figures".
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = "eda_figures"
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
COLORS = {"No": "#4C9BE8", "Yes": "#E8604C"}   # blue = stayed, red = churned
plt.rcParams["figure.dpi"] = 110


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {FIG_DIR}/{name}")


def churn_rate_by(col, data=None):
    """Return churn rate (%) and customer count for every value of a column."""
    data = df if data is None else data
    out = (data.groupby(col, observed=True)["Churn"]
           .agg(churn_rate=lambda s: (s == "Yes").mean() * 100,
                customers="count")
           .round(2))
    return out


# ======================================================================
# LOAD AND LIGHT CLEANING (same logic as Step 2, but keep text labels so
# that the graphs are easy to read)
# ======================================================================
df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df = df.drop(columns=["customerID"])

overall_rate = (df["Churn"] == "Yes").mean() * 100
print(f"Dataset: {df.shape[0]} customers, {df.shape[1]} columns")
print(f"Overall churn rate: {overall_rate:.2f}%\n")


# ======================================================================
# 1. CHURN vs NON-CHURN DISTRIBUTION
# ======================================================================
print("=" * 60)
print("1. CHURN DISTRIBUTION")
print("=" * 60)
counts = df["Churn"].value_counts()
print(counts.to_string())
print((df["Churn"].value_counts(normalize=True) * 100).round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.countplot(data=df, x="Churn", hue="Churn", palette=COLORS,
              order=["No", "Yes"], legend=False, ax=axes[0])
axes[0].set_title("Number of Customers: Stayed vs Churned")
axes[0].set_xlabel("Churn")
axes[0].set_ylabel("Customers")
for p in axes[0].patches:
    axes[0].annotate(f"{int(p.get_height()):,}",
                     (p.get_x() + p.get_width() / 2, p.get_height()),
                     ha="center", va="bottom", fontsize=11)

axes[1].pie(counts[["No", "Yes"]], labels=["Stayed (No)", "Churned (Yes)"],
            autopct="%1.1f%%", startangle=90,
            colors=[COLORS["No"], COLORS["Yes"]],
            wedgeprops={"edgecolor": "white"})
axes[1].set_title("Churn Share")
save(fig, "01_churn_distribution.png")


# ======================================================================
# 2. CHURN vs TENURE
# ======================================================================
print("\n" + "=" * 60)
print("2. CHURN vs TENURE (months with the company)")
print("=" * 60)
print(df.groupby("Churn")["tenure"].describe().round(2).to_string())

df["tenure_group"] = pd.cut(
    df["tenure"], bins=[-1, 12, 24, 48, 60, 72],
    labels=["0-12", "13-24", "25-48", "49-60", "61-72"])
tenure_tbl = churn_rate_by("tenure_group")
print("\nChurn rate by tenure group (months):")
print(tenure_tbl.to_string())

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
sns.histplot(data=df, x="tenure", hue="Churn", palette=COLORS, bins=36,
             multiple="layer", alpha=0.6, ax=axes[0])
axes[0].set_title("Tenure Distribution by Churn")
axes[0].set_xlabel("Tenure (months)")

sns.boxplot(data=df, x="Churn", y="tenure", hue="Churn", palette=COLORS,
            order=["No", "Yes"], legend=False, ax=axes[1])
axes[1].set_title("Tenure Spread by Churn")
axes[1].set_ylabel("Tenure (months)")

sns.barplot(x=tenure_tbl.index.astype(str), y=tenure_tbl["churn_rate"],
            color="#E8604C", ax=axes[2])
axes[2].axhline(overall_rate, color="black", ls="--", lw=1,
                label=f"Overall: {overall_rate:.1f}%")
axes[2].set_title("Churn Rate by Tenure Group")
axes[2].set_xlabel("Tenure group (months)")
axes[2].set_ylabel("Churn rate (%)")
axes[2].legend()
for i, v in enumerate(tenure_tbl["churn_rate"]):
    axes[2].text(i, v + 0.5, f"{v:.1f}%", ha="center")
save(fig, "02_churn_vs_tenure.png")


# ======================================================================
# 3. CHURN vs MONTHLY CHARGES
# ======================================================================
print("\n" + "=" * 60)
print("3. CHURN vs MONTHLY CHARGES")
print("=" * 60)
print(df.groupby("Churn")["MonthlyCharges"].describe().round(2).to_string())

df["charge_group"] = pd.cut(
    df["MonthlyCharges"], bins=[0, 30, 50, 70, 90, 120],
    labels=["<=30", "30-50", "50-70", "70-90", "90+"])
charge_tbl = churn_rate_by("charge_group")
print("\nChurn rate by monthly charge group:")
print(charge_tbl.to_string())

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", palette=COLORS,
            fill=True, common_norm=False, alpha=0.4, ax=axes[0])
axes[0].set_title("Monthly Charges Density by Churn")
axes[0].set_xlabel("Monthly charges")

sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn",
            palette=COLORS, order=["No", "Yes"], legend=False, ax=axes[1])
axes[1].set_title("Monthly Charges Spread by Churn")

sns.barplot(x=charge_tbl.index.astype(str), y=charge_tbl["churn_rate"],
            color="#E8604C", ax=axes[2])
axes[2].axhline(overall_rate, color="black", ls="--", lw=1,
                label=f"Overall: {overall_rate:.1f}%")
axes[2].set_title("Churn Rate by Monthly Charge Group")
axes[2].set_xlabel("Monthly charges group")
axes[2].set_ylabel("Churn rate (%)")
axes[2].legend()
for i, v in enumerate(charge_tbl["churn_rate"]):
    axes[2].text(i, v + 0.5, f"{v:.1f}%", ha="center")
save(fig, "03_churn_vs_monthly_charges.png")


# ======================================================================
# 4. CHURN vs CONTRACT TYPE
# ======================================================================
print("\n" + "=" * 60)
print("4. CHURN vs CONTRACT TYPE")
print("=" * 60)
contract_tbl = churn_rate_by("Contract")
print(contract_tbl.to_string())

order = ["Month-to-month", "One year", "Two year"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sns.countplot(data=df, x="Contract", hue="Churn", palette=COLORS,
              order=order, ax=axes[0])
axes[0].set_title("Customers by Contract Type and Churn")
axes[0].set_ylabel("Customers")

sns.barplot(x=contract_tbl.loc[order].index,
            y=contract_tbl.loc[order, "churn_rate"],
            color="#E8604C", ax=axes[1])
axes[1].axhline(overall_rate, color="black", ls="--", lw=1,
                label=f"Overall: {overall_rate:.1f}%")
axes[1].set_title("Churn Rate by Contract Type")
axes[1].set_ylabel("Churn rate (%)")
axes[1].legend()
for i, v in enumerate(contract_tbl.loc[order, "churn_rate"]):
    axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center")
save(fig, "04_churn_vs_contract.png")


# ======================================================================
# 5. CHURN vs PAYMENT METHOD
# ======================================================================
print("\n" + "=" * 60)
print("5. CHURN vs PAYMENT METHOD")
print("=" * 60)
pay_tbl = churn_rate_by("PaymentMethod").sort_values("churn_rate",
                                                     ascending=False)
print(pay_tbl.to_string())

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.countplot(data=df, y="PaymentMethod", hue="Churn", palette=COLORS,
              order=pay_tbl.index, ax=axes[0])
axes[0].set_title("Customers by Payment Method and Churn")
axes[0].set_xlabel("Customers")

sns.barplot(x=pay_tbl["churn_rate"], y=pay_tbl.index, color="#E8604C",
            ax=axes[1])
axes[1].axvline(overall_rate, color="black", ls="--", lw=1,
                label=f"Overall: {overall_rate:.1f}%")
axes[1].set_title("Churn Rate by Payment Method")
axes[1].set_xlabel("Churn rate (%)")
axes[1].set_ylabel("")
axes[1].legend()
for i, v in enumerate(pay_tbl["churn_rate"]):
    axes[1].text(v + 0.4, i, f"{v:.1f}%", va="center")
save(fig, "05_churn_vs_payment_method.png")


# ======================================================================
# 6. OTHER IMPORTANT FACTORS
# ======================================================================
print("\n" + "=" * 60)
print("6. OTHER FACTORS AFFECTING CHURN")
print("=" * 60)

other_cols = ["InternetService", "OnlineSecurity", "TechSupport",
              "OnlineBackup", "DeviceProtection", "StreamingTV",
              "StreamingMovies", "PaperlessBilling", "SeniorCitizen",
              "Partner", "Dependents", "PhoneService", "MultipleLines",
              "gender"]

for col in other_cols:
    print(f"\n{col}:")
    print(churn_rate_by(col).to_string())

# 6a. Churn rate for the main categorical features, in one grid
grid_cols = ["InternetService", "OnlineSecurity", "TechSupport",
             "PaperlessBilling", "SeniorCitizen", "Partner",
             "Dependents", "gender", "StreamingTV"]
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
for ax, col in zip(axes.ravel(), grid_cols):
    tbl = churn_rate_by(col)
    sns.barplot(x=tbl.index.astype(str), y=tbl["churn_rate"],
                color="#E8604C", ax=ax)
    ax.axhline(overall_rate, color="black", ls="--", lw=1)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.set_ylabel("Churn rate (%)")
    ax.tick_params(axis="x", labelsize=9)
    for i, v in enumerate(tbl["churn_rate"]):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
fig.suptitle(f"Churn Rate by Other Features (dashed line = overall "
             f"{overall_rate:.1f}%)", fontsize=14, y=1.01)
save(fig, "06a_churn_other_factors.png")

# 6b. Internet service x Contract (two factors together)
cross = (df.groupby(["InternetService", "Contract"])["Churn"]
         .apply(lambda s: (s == "Yes").mean() * 100)
         .unstack().round(2))
print("\nChurn rate (%) by InternetService x Contract:")
print(cross.to_string())

fig, ax = plt.subplots(figsize=(7.5, 4.5))
sns.heatmap(cross[order], annot=True, fmt=".1f", cmap="Reds",
            cbar_kws={"label": "Churn rate (%)"}, ax=ax)
ax.set_title("Churn Rate (%): Internet Service x Contract")
save(fig, "06b_internet_x_contract_heatmap.png")

# 6c. Number of add-on services vs churn
addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
df["num_addons"] = (df[addons] == "Yes").sum(axis=1)
# Only customers WITH internet can subscribe to add-ons. Customers without
# internet would wrongly sit in the "0 add-ons" group and hide the pattern.
addon_tbl = churn_rate_by("num_addons",
                          data=df[df["InternetService"] != "No"])
print("\nChurn rate by number of add-on services (of 6), "
      "internet customers only:")
print(addon_tbl.to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
sns.barplot(x=addon_tbl.index, y=addon_tbl["churn_rate"],
            color="#E8604C", ax=ax)
ax.axhline(overall_rate, color="black", ls="--", lw=1,
           label=f"Overall: {overall_rate:.1f}%")
ax.set_title("Churn Rate by Number of Add-on Services\n(internet customers only)")
ax.set_xlabel("Number of add-on services subscribed")
ax.set_ylabel("Churn rate (%)")
ax.legend()
for i, v in enumerate(addon_tbl["churn_rate"]):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center")
save(fig, "06c_churn_vs_num_addons.png")

# 6d. Tenure vs MonthlyCharges scatter
fig, ax = plt.subplots(figsize=(8.5, 5.5))
sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn",
                palette=COLORS, alpha=0.45, s=18, ax=ax)
ax.set_title("Tenure vs Monthly Charges")
ax.set_xlabel("Tenure (months)")
save(fig, "06d_tenure_vs_monthly_scatter.png")


# ======================================================================
# 7. CORRELATION HEATMAP (all features, numeric form)
# ======================================================================
print("\n" + "=" * 60)
print("7. CORRELATION WITH CHURN")
print("=" * 60)

corr_df = df.drop(columns=["tenure_group", "charge_group", "num_addons"]).copy()
corr_df["Churn"] = corr_df["Churn"].map({"Yes": 1, "No": 0})
for c in corr_df.columns:
    if c == "gender":
        corr_df[c] = corr_df[c].map({"Male": 1, "Female": 0})
    elif corr_df[c].dtype == "object" or str(corr_df[c].dtype) == "str":
        vals = corr_df[c].unique()
        if set(vals) <= {"Yes", "No", "No phone service",
                         "No internet service"}:
            corr_df[c] = (corr_df[c] == "Yes").astype(int)
corr_df = pd.get_dummies(corr_df, columns=["InternetService", "Contract",
                                           "PaymentMethod"], dtype=int)

churn_corr = corr_df.corr()["Churn"].drop("Churn").sort_values()
print(churn_corr.round(3).to_string())

fig, ax = plt.subplots(figsize=(8, 9))
colors = ["#E8604C" if v > 0 else "#4C9BE8" for v in churn_corr]
ax.barh(churn_corr.index, churn_corr.values, color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_title("Correlation of Each Feature with Churn\n"
             "(red = more churn, blue = less churn)")
ax.set_xlabel("Correlation with Churn")
save(fig, "07a_correlation_with_churn.png")

fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(corr_df.corr(), cmap="coolwarm", center=0, annot=False,
            linewidths=0.3, ax=ax)
ax.set_title("Correlation Heatmap of All Features")
save(fig, "07b_correlation_heatmap.png")

# Correlation among the three numeric columns (checks multicollinearity)
print("\nCorrelation among numeric columns:")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].corr().round(3)
      .to_string())

print("\nEDA complete. All figures are in the folder:", FIG_DIR)
