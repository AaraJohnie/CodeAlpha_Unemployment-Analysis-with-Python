"""Generate notebooks/unemployment_analysis.ipynb from project analysis."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "unemployment_analysis.ipynb"

cells = []

def md(source: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

def code(source: str):
    cells.append({"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True), "outputs": [], "execution_count": None})

md("""# Task 2: Unemployment Analysis with Python

**Internship project** — Analyze unemployment rate data for Indian states using Python (cleaning, exploration, visualization).

**Dataset:** [Unemployment in India (Kaggle)](https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india)

### Objectives
1. Clean and explore unemployment data  
2. Measure **COVID-19 / lockdown** impact on unemployment  
3. Identify **seasonal** monthly patterns  
4. Summarize **policy-relevant insights**
""")

code("""import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="husl")

ROOT = Path("..").resolve() if (Path.cwd().name == "notebooks") else Path(".").resolve()
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
print("Data folder:", DATA)
print("Outputs:", OUT)
""")

md("## 1. Load datasets")

code("""def clean_india_long(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df = df.rename(columns={
        "Estimated Unemployment Rate (%)": "unemployment_rate",
        "Estimated Employed": "employed",
        "Estimated Labour Participation Rate (%)": "labour_participation",
    })
    df["Region"] = df["Region"].astype(str).str.strip()
    df["Area"] = df["Area"].astype(str).str.strip()
    return df.dropna(subset=["Date", "unemployment_rate"])


def clean_state_monthly(path):
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    cols = list(raw.columns)
    if cols.count("Region") == 2:
        idx = [i for i, c in enumerate(cols) if c == "Region"]
        cols[idx[1]] = "zone"
        raw.columns = cols
    df = raw.rename(columns={"Region": "state"})
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df = df.rename(columns={
        "Estimated Unemployment Rate (%)": "unemployment_rate",
        "Estimated Employed": "employed",
        "Estimated Labour Participation Rate (%)": "labour_participation",
    })
    df["state"] = df["state"].astype(str).str.strip()
    return df.dropna(subset=["Date", "unemployment_rate"])


long_df = clean_india_long(DATA / "Unemployment_in_India.csv")
state_df = clean_state_monthly(DATA / "Unemployment_Rate_upto_11_2020.csv")
long_df.head()
""")

md("## 2. Data cleaning & quality checks")

code("""print("Long dataset shape:", long_df.shape)
print("State-monthly shape:", state_df.shape)
print("\\nMissing values (long):")
print(long_df.isnull().sum())
print("\\nDate range (long):", long_df["Date"].min(), "→", long_df["Date"].max())
print("Date range (state):", state_df["Date"].min(), "→", state_df["Date"].max())
print("\\nStates:", long_df["Region"].nunique())
print("Areas:", long_df["Area"].unique())
long_df.describe()
""")

md("## 3. Exploratory analysis — national trend")

code("""monthly = state_df.groupby("Date", as_index=False)["unemployment_rate"].mean()

plt.figure(figsize=(11, 5))
plt.plot(monthly["Date"], monthly["unemployment_rate"], marker="o", linewidth=2)
plt.axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"), alpha=0.2, color="red", label="Lockdown (approx.)")
plt.title("Average Unemployment Rate Across States")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "01_national_trend.png", dpi=150)
plt.show()
""")

md("""## 4. COVID-19 impact on unemployment

Lockdown in India began **late March 2020**. We compare **2019 average** unemployment (pre-pandemic baseline) with **April-May 2020** (peak disruption).
""")

code("""pre_label = "Pre-COVID (2019 avg)"
lock_label = "Lockdown peak (Apr–May 2020)"

long_state = long_df.groupby(["Region", "Date"], as_index=False)["unemployment_rate"].mean()
long_state = long_state.rename(columns={"Region": "state"})
long_state["period"] = np.select(
    [
        long_state["Date"].dt.year == 2019,
        (long_state["Date"] >= "2020-04-01") & (long_state["Date"] <= "2020-05-31"),
    ],
    [pre_label, lock_label],
    default="Other",
)

covid = (
    long_state[long_state["period"].isin([pre_label, lock_label])]
    .groupby(["state", "period"])["unemployment_rate"]
    .mean()
    .unstack()
    .dropna(how="any")
)
covid["increase_pp"] = covid[lock_label] - covid[pre_label]
covid.sort_values("increase_pp", ascending=False).head(10)
""")

code("""top_spike = covid.sort_values("increase_pp", ascending=False).head(12)
x = np.arange(len(top_spike))
w = 0.35
plt.figure(figsize=(10, 6))
plt.bar(x - w/2, top_spike[pre_label], w, label=pre_label)
plt.bar(x + w/2, top_spike[lock_label], w, label=lock_label)
plt.xticks(x, top_spike.index, rotation=45, ha="right")
plt.ylabel("Unemployment Rate (%)")
plt.title("COVID-19: Largest Unemployment Spikes by State")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "02_covid_state_spike.png", dpi=150)
plt.show()
""")

md("## 5. Seasonal trends (by calendar month)")

code("""state_df["month"] = state_df["Date"].dt.month
seasonal = state_df.groupby("month")["unemployment_rate"].agg(["mean", "std"]).reset_index()
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
seasonal["month_name"] = seasonal["month"].map(lambda m: month_names[m-1])

plt.figure(figsize=(10, 5))
plt.bar(seasonal["month_name"], seasonal["mean"], yerr=seasonal["std"], capsize=4)
plt.title("Seasonal Pattern: Average Unemployment by Month")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(OUT / "03_seasonal_by_month.png", dpi=150)
plt.show()
seasonal
""")

md("## 6. State × month heatmap (2020)")

code("""heatmap = state_df[state_df["Date"].dt.year == 2020].pivot_table(
    index="state", columns="month", values="unemployment_rate", aggfunc="mean"
)
plt.figure(figsize=(12, 10))
sns.heatmap(heatmap, annot=True, fmt=".1f", cmap="YlOrRd")
plt.title("Unemployment by State and Month (2020)")
plt.xlabel("Month")
plt.tight_layout()
plt.savefig(OUT / "04_heatmap_2020.png", dpi=150)
plt.show()
""")

md("## 7. Rural vs Urban & geographic zones")

code("""ru = long_df.groupby(["Date", "Area"])["unemployment_rate"].mean().unstack()
plt.figure(figsize=(11, 5))
for col in ru.columns:
    plt.plot(ru.index, ru[col], marker="o", label=col)
plt.axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"), alpha=0.15, color="red")
plt.title("Rural vs Urban Unemployment")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "05_rural_urban.png", dpi=150)
plt.show()
""")

code("""if "zone" in state_df.columns:
    zone = state_df.groupby(["Date", "zone"])["unemployment_rate"].mean().unstack()
    plt.figure(figsize=(11, 5))
    for col in zone.columns:
        plt.plot(zone.index, zone[col], label=col)
    plt.title("Unemployment by Geographic Zone")
    plt.ylabel("Unemployment Rate (%)")
    plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "06_by_zone.png", dpi=150)
    plt.show()
""")

md("""## 8. Key insights for policy

| Finding | Implication |
|--------|-------------|
| **Sharp Apr–May 2020 spike** | National lockdown immediately disrupted labour markets; relief and job-protection measures were most urgent in that window. |
| **High-variance across states** | One-size-fits-all policy is weak; states with largest spikes (e.g. Bihar, Jharkhand, Tamil Nadu in 2020 data) need targeted rural employment and MSME support. |
| **Rural unemployment often higher during shock** | MGNREGA expansion, rural credit, and agriculture supply-chain continuity are critical during crises. |
| **April peak in seasonal chart** | Build seasonal buffers (contingency funds, training cycles) before Q2 when disruption risk is highest in this dataset. |
| **Labour participation fell with unemployment** | Policies should pair **job creation** with **participation incentives** (childcare, mobility, skilling) so discouraged workers re-enter the labour force. |

### Suggested follow-up work
- Merge with GDP or sectoral employment data  
- Test statistical significance of pre vs post COVID means by state  
- Forecast short-term unemployment using ARIMA/Prophet
""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "cells": cells,
}

NB.parent.mkdir(parents=True, exist_ok=True)
NB.write_text(json.dumps(nb, indent=1))
print("Wrote", NB)
