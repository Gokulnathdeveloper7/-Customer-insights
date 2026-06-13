"""
Customer Insights Analysis
==========================
Data Cleaning → EDA → Visualization
Dataset: superstore_data.csv (2240 customers, 22 features)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH = "superstore_data.csv"   # change if needed
OUTPUT_DIR = "."                     # where to save PNGs

PALETTE   = "Set2"
BG_COLOR  = "#F8F9FA"
ACCENT    = "#2C7BB6"
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.facecolor": BG_COLOR, "axes.facecolor": BG_COLOR})


# ═══════════════════════════════════════════
# 1. LOAD
# ═══════════════════════════════════════════
print("=" * 60)
print("CUSTOMER INSIGHTS ANALYSIS")
print("=" * 60)

df_raw = pd.read_csv(DATA_PATH)
print(f"\n[LOAD] Raw shape: {df_raw.shape}")
print(f"       Columns  : {df_raw.columns.tolist()}")


# ═══════════════════════════════════════════
# 2. DATA CLEANING
# ═══════════════════════════════════════════
print("\n── DATA CLEANING ──────────────────────────────────")

df = df_raw.copy()

# 2a. Rename for readability
df.rename(columns={"Dt_Customer": "Enroll_Date"}, inplace=True)

# 2b. Parse dates
df["Enroll_Date"] = pd.to_datetime(df["Enroll_Date"], dayfirst=True, errors="coerce")

# 2c. Derive Age (dataset collected ~2014; anchor to 2014)
REFERENCE_YEAR = 2014
df["Age"] = REFERENCE_YEAR - df["Year_Birth"]

# 2d. Remove impossible ages (< 18 or > 100)
outlier_age_mask = (df["Age"] < 18) | (df["Age"] > 100)
print(f"  Outlier ages removed : {outlier_age_mask.sum()}")
df = df[~outlier_age_mask].copy()

# 2e. Fill missing Income with median (only 24 nulls)
income_nulls = df["Income"].isnull().sum()
df["Income"].fillna(df["Income"].median(), inplace=True)
print(f"  Income nulls imputed : {income_nulls}")

# 2f. Remove extreme Income outliers (> 99th percentile)
income_cap = df["Income"].quantile(0.99)
income_outliers = (df["Income"] > income_cap).sum()
df = df[df["Income"] <= income_cap].copy()
print(f"  Income outliers (>99p) removed : {income_outliers}")

# 2g. Simplify Marital_Status
df["Marital_Status"] = df["Marital_Status"].replace({
    "Together" : "Partnered",
    "Married"  : "Partnered",
    "Divorced" : "Single",
    "Widow"    : "Single",
    "Alone"    : "Single",
    "YOLO"     : "Single",
    "Absurd"   : "Single",
})

# 2h. Simplify Education
df["Education"] = df["Education"].replace({
    "2n Cycle" : "Postgraduate",
    "Master"   : "Postgraduate",
    "PhD"      : "Postgraduate",
    "Graduation": "Graduate",
    "Basic"    : "Undergraduate",
})

# 2i. Derive: Total Spend, Total Children, Customer Tenure (days)
spend_cols = ["MntWines", "MntFruits", "MntMeatProducts",
              "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
purchase_cols = ["NumDealsPurchases", "NumWebPurchases",
                 "NumCatalogPurchases", "NumStorePurchases"]

df["TotalSpend"]    = df[spend_cols].sum(axis=1)
df["TotalChildren"] = df["Kidhome"] + df["Teenhome"]
df["TotalPurchases"]= df[purchase_cols].sum(axis=1)

ref_date = pd.Timestamp(f"{REFERENCE_YEAR}-12-31")
df["Tenure_Days"] = (ref_date - df["Enroll_Date"]).dt.days

# 2j. Segment by spend
df["SpendSegment"] = pd.qcut(df["TotalSpend"], q=3,
                              labels=["Low Spender", "Mid Spender", "High Spender"])

print(f"\n  Clean shape: {df.shape}")
print("\n  Marital_Status distribution:\n", df["Marital_Status"].value_counts().to_string())
print("\n  Education distribution:\n", df["Education"].value_counts().to_string())


# ═══════════════════════════════════════════
# 3. EDA — SUMMARY STATS
# ═══════════════════════════════════════════
print("\n── EDA: KEY STATISTICS ────────────────────────────")
key_cols = ["Age", "Income", "TotalSpend", "TotalPurchases",
            "Recency", "NumWebVisitsMonth", "Tenure_Days"]
print(df[key_cols].describe().round(2).to_string())


# ═══════════════════════════════════════════
# 4. VISUALIZATIONS
# ═══════════════════════════════════════════

# ─────────────────────────────────────────
# FIG 1 — Demographic Overview (2×2)
# ─────────────────────────────────────────
fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
fig1.suptitle("Customer Demographics Overview", fontsize=16, fontweight="bold", y=1.01)

# Age distribution
ax = axes[0, 0]
ax.hist(df["Age"], bins=30, color=ACCENT, edgecolor="white", linewidth=0.5)
ax.axvline(df["Age"].median(), color="tomato", linestyle="--", label=f'Median: {df["Age"].median():.0f}')
ax.set_title("Age Distribution"); ax.set_xlabel("Age"); ax.legend()

# Income distribution
ax = axes[0, 1]
ax.hist(df["Income"], bins=30, color="#5AB4AC", edgecolor="white", linewidth=0.5)
ax.axvline(df["Income"].median(), color="tomato", linestyle="--",
           label=f'Median: ₹{df["Income"].median():,.0f}')
ax.set_title("Income Distribution"); ax.set_xlabel("Annual Income"); ax.legend()

# Education breakdown
ax = axes[1, 0]
edu_counts = df["Education"].value_counts()
bars = ax.bar(edu_counts.index, edu_counts.values,
              color=sns.color_palette(PALETTE, len(edu_counts)), edgecolor="white")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)
ax.set_title("Education Level"); ax.set_ylabel("Count")

# Marital Status
ax = axes[1, 1]
ms_counts = df["Marital_Status"].value_counts()
ax.pie(ms_counts.values, labels=ms_counts.index, autopct="%1.1f%%",
       colors=sns.color_palette(PALETTE, len(ms_counts)), startangle=140,
       wedgeprops={"edgecolor": "white", "linewidth": 1.5})
ax.set_title("Marital Status")

plt.tight_layout()
fig1.savefig(f"{OUTPUT_DIR}/fig1_demographics.png", dpi=150, bbox_inches="tight")
print("\n  Saved: fig1_demographics.png")
plt.close(fig1)


# ─────────────────────────────────────────
# FIG 2 — Spending Patterns
# ─────────────────────────────────────────
fig2, axes = plt.subplots(1, 3, figsize=(16, 5))
fig2.suptitle("Customer Spending Patterns", fontsize=16, fontweight="bold")

# Category spend bar
category_means = df[spend_cols].mean().sort_values(ascending=False)
labels = [c.replace("Mnt", "").replace("Products", "").replace("Prods", "") for c in category_means.index]
bars = axes[0].bar(labels, category_means.values,
                   color=sns.color_palette("Blues_d", len(labels)), edgecolor="white")
for bar in bars:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"${bar.get_height():.0f}", ha="center", va="bottom", fontsize=8)
axes[0].set_title("Avg Spend by Category")
axes[0].set_ylabel("Mean Spend ($)")
axes[0].tick_params(axis="x", rotation=30)

# Total Spend distribution
axes[1].hist(df["TotalSpend"], bins=40, color="#E08214", edgecolor="white", linewidth=0.5)
axes[1].axvline(df["TotalSpend"].median(), color="navy", linestyle="--",
                label=f'Median: ${df["TotalSpend"].median():.0f}')
axes[1].set_title("Total Spend Distribution")
axes[1].set_xlabel("Total Spend ($)")
axes[1].legend()

# Spend by Segment
seg_data = [df[df["SpendSegment"] == s]["TotalSpend"].values
            for s in ["Low Spender", "Mid Spender", "High Spender"]]
bp = axes[2].boxplot(seg_data, patch_artist=True, notch=False,
                     labels=["Low", "Mid", "High"],
                     boxprops=dict(facecolor="#AED6F1"),
                     medianprops=dict(color="tomato", linewidth=2))
axes[2].set_title("Spend Distribution by Segment")
axes[2].set_ylabel("Total Spend ($)")

plt.tight_layout()
fig2.savefig(f"{OUTPUT_DIR}/fig2_spending.png", dpi=150, bbox_inches="tight")
print("  Saved: fig2_spending.png")
plt.close(fig2)


# ─────────────────────────────────────────
# FIG 3 — Purchase Channels & Behaviour
# ─────────────────────────────────────────
fig3, axes = plt.subplots(1, 3, figsize=(16, 5))
fig3.suptitle("Purchase Channels & Customer Behaviour", fontsize=16, fontweight="bold")

# Channel comparison
channel_means = df[purchase_cols].mean()
ch_labels = ["Deals", "Web", "Catalog", "Store"]
colors = sns.color_palette("Set1", len(ch_labels))
bars = axes[0].bar(ch_labels, channel_means.values, color=colors, edgecolor="white")
for bar in bars:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)
axes[0].set_title("Avg Purchases by Channel")
axes[0].set_ylabel("Mean Purchases")

# Web visits vs Total Spend (scatter)
axes[1].scatter(df["NumWebVisitsMonth"], df["TotalSpend"],
                alpha=0.3, c=ACCENT, s=20, edgecolors="none")
m, b = np.polyfit(df["NumWebVisitsMonth"], df["TotalSpend"], 1)
x_line = np.linspace(df["NumWebVisitsMonth"].min(), df["NumWebVisitsMonth"].max(), 100)
axes[1].plot(x_line, m * x_line + b, color="tomato", linewidth=1.5, label="Trend")
axes[1].set_title("Web Visits vs Total Spend")
axes[1].set_xlabel("Monthly Web Visits")
axes[1].set_ylabel("Total Spend ($)")
axes[1].legend()

# Recency distribution
axes[2].hist(df["Recency"], bins=30, color="#76B7B2", edgecolor="white", linewidth=0.5)
axes[2].axvline(df["Recency"].mean(), color="tomato", linestyle="--",
                label=f'Mean: {df["Recency"].mean():.0f} days')
axes[2].set_title("Customer Recency Distribution")
axes[2].set_xlabel("Days Since Last Purchase")
axes[2].legend()

plt.tight_layout()
fig3.savefig(f"{OUTPUT_DIR}/fig3_channels.png", dpi=150, bbox_inches="tight")
print("  Saved: fig3_channels.png")
plt.close(fig3)


# ─────────────────────────────────────────
# FIG 4 — Income & Spend Segmentation
# ─────────────────────────────────────────
fig4, axes = plt.subplots(1, 3, figsize=(16, 5))
fig4.suptitle("Income, Spend & Segment Analysis", fontsize=16, fontweight="bold")

# Income vs Total Spend coloured by Education
edu_palette = {"Graduate": "#E41A1C", "Postgraduate": "#377EB8", "Undergraduate": "#4DAF4A"}
for edu, grp in df.groupby("Education"):
    axes[0].scatter(grp["Income"], grp["TotalSpend"],
                    label=edu, alpha=0.4, s=20,
                    color=edu_palette.get(edu, "grey"))
axes[0].set_title("Income vs Spend (by Education)")
axes[0].set_xlabel("Income ($)")
axes[0].set_ylabel("Total Spend ($)")
axes[0].legend(fontsize=8)

# Avg spend per segment + education grouped bar
seg_edu = df.groupby(["SpendSegment", "Education"])["TotalSpend"].mean().unstack()
seg_edu.plot(kind="bar", ax=axes[1], colormap="Set2", edgecolor="white")
axes[1].set_title("Avg Spend: Segment × Education")
axes[1].set_ylabel("Mean Total Spend ($)")
axes[1].tick_params(axis="x", rotation=25)
axes[1].legend(fontsize=8)

# Children vs Spend
df["ChildGroup"] = df["TotalChildren"].map({0: "No children",
                                             1: "1 child",
                                             2: "2 children"}).fillna("3+ children")
child_spend = df.groupby("ChildGroup")["TotalSpend"].mean().sort_values(ascending=False)
axes[2].bar(child_spend.index, child_spend.values,
            color=sns.color_palette("Oranges_d", len(child_spend)), edgecolor="white")
for i, v in enumerate(child_spend.values):
    axes[2].text(i, v + 5, f"${v:.0f}", ha="center", va="bottom", fontsize=9)
axes[2].set_title("Avg Spend by Children at Home")
axes[2].set_ylabel("Mean Total Spend ($)")
axes[2].tick_params(axis="x", rotation=15)

plt.tight_layout()
fig4.savefig(f"{OUTPUT_DIR}/fig4_segmentation.png", dpi=150, bbox_inches="tight")
print("  Saved: fig4_segmentation.png")
plt.close(fig4)


# ─────────────────────────────────────────
# FIG 5 — Correlation Heatmap
# ─────────────────────────────────────────
numeric_cols = ["Age", "Income", "TotalSpend", "TotalPurchases",
                "Recency", "TotalChildren", "NumWebVisitsMonth",
                "Tenure_Days", "NumDealsPurchases", "Response"] + spend_cols
corr_matrix = df[numeric_cols].corr()

fig5, ax = plt.subplots(figsize=(14, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax, annot_kws={"size": 7})
ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold", pad=12)
plt.tight_layout()
fig5.savefig(f"{OUTPUT_DIR}/fig5_correlation.png", dpi=150, bbox_inches="tight")
print("  Saved: fig5_correlation.png")
plt.close(fig5)


# ─────────────────────────────────────────
# FIG 6 — Campaign Response Analysis
# ─────────────────────────────────────────
fig6, axes = plt.subplots(1, 3, figsize=(16, 5))
fig6.suptitle("Campaign Response Analysis", fontsize=16, fontweight="bold")

# Response rate by Education
resp_edu = df.groupby("Education")["Response"].mean().mul(100).sort_values(ascending=False)
colors = sns.color_palette("Set3", len(resp_edu))
bars = axes[0].bar(resp_edu.index, resp_edu.values, color=colors, edgecolor="white")
for bar in bars:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
axes[0].set_title("Response Rate by Education")
axes[0].set_ylabel("Response Rate (%)")

# Response rate by Marital Status
resp_ms = df.groupby("Marital_Status")["Response"].mean().mul(100).sort_values(ascending=False)
bars = axes[1].bar(resp_ms.index, resp_ms.values,
                   color=sns.color_palette("Pastel1", len(resp_ms)), edgecolor="white")
for bar in bars:
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
axes[1].set_title("Response Rate by Marital Status")
axes[1].set_ylabel("Response Rate (%)")

# Income distribution: Responders vs Non-Responders
for resp, label, color in [(1, "Responded", "#E41A1C"), (0, "Did Not Respond", "#377EB8")]:
    subset = df[df["Response"] == resp]["Income"]
    axes[2].hist(subset, bins=30, alpha=0.5, label=label, color=color, edgecolor="none")
axes[2].set_title("Income: Responders vs Non-Responders")
axes[2].set_xlabel("Income ($)")
axes[2].legend()

plt.tight_layout()
fig6.savefig(f"{OUTPUT_DIR}/fig6_campaign_response.png", dpi=150, bbox_inches="tight")
print("  Saved: fig6_campaign_response.png")
plt.close(fig6)


# ─────────────────────────────────────────
# FIG 7 — Customer Tenure & Recency
# ─────────────────────────────────────────
fig7, axes = plt.subplots(1, 2, figsize=(13, 5))
fig7.suptitle("Tenure & Recency Insights", fontsize=16, fontweight="bold")

# Tenure vs Total Spend scatter
axes[0].scatter(df["Tenure_Days"], df["TotalSpend"],
                alpha=0.25, c="#9B59B6", s=18, edgecolors="none")
m, b = np.polyfit(df["Tenure_Days"].dropna(), df.loc[df["Tenure_Days"].notna(), "TotalSpend"], 1)
x_r = np.linspace(df["Tenure_Days"].min(), df["Tenure_Days"].max(), 100)
axes[0].plot(x_r, m * x_r + b, color="darkorange", linewidth=1.5, label="Trend")
axes[0].set_title("Tenure vs Total Spend")
axes[0].set_xlabel("Tenure (Days)")
axes[0].set_ylabel("Total Spend ($)")
axes[0].legend()

# Recency bins vs Avg spend
df["RecencyBin"] = pd.cut(df["Recency"], bins=[0, 30, 60, 90, 120],
                           labels=["0–30", "31–60", "61–90", "91–120"])
rec_spend = df.groupby("RecencyBin")["TotalSpend"].mean()
bars = axes[1].bar(rec_spend.index.astype(str), rec_spend.values,
                   color=sns.color_palette("Blues", len(rec_spend)), edgecolor="white")
for bar in bars:
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                 f"${bar.get_height():.0f}", ha="center", va="bottom", fontsize=9)
axes[1].set_title("Avg Spend by Recency Window")
axes[1].set_xlabel("Days Since Last Purchase")
axes[1].set_ylabel("Mean Total Spend ($)")

plt.tight_layout()
fig7.savefig(f"{OUTPUT_DIR}/fig7_tenure_recency.png", dpi=150, bbox_inches="tight")
print("  Saved: fig7_tenure_recency.png")
plt.close(fig7)


# ═══════════════════════════════════════════
# 5. FINAL SUMMARY
# ═══════════════════════════════════════════
print("\n" + "=" * 60)
print("ANALYSIS SUMMARY")
print("=" * 60)
print(f"  Total customers analysed : {len(df):,}")
print(f"  Avg customer age         : {df['Age'].mean():.1f} years")
print(f"  Median annual income     : ${df['Income'].median():,.0f}")
print(f"  Avg total spend          : ${df['TotalSpend'].mean():,.0f}")
print(f"  Top spend category       : {spend_cols[df[spend_cols].mean().argmax()].replace('Mnt','')}")
print(f"  Most used channel        : {purchase_cols[df[purchase_cols].mean().argmax()].replace('Num','').replace('Purchases','')}")
print(f"  Campaign response rate   : {df['Response'].mean()*100:.1f}%")
print(f"  Customers with children  : {(df['TotalChildren']>0).mean()*100:.1f}%")
print("\n  Figures exported: fig1–fig7")
print("=" * 60)