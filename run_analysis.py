"""
Unemployment in India — analysis script (same logic as the Jupyter notebook).
Run: python analysis/run_analysis.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams["figure.figsize"] = (10, 5)


def clean_india_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df = df.rename(
        columns={
            "Estimated Unemployment Rate (%)": "unemployment_rate",
            "Estimated Employed": "employed",
            "Estimated Labour Participation Rate (%)": "labour_participation",
        }
    )
    df["Region"] = df["Region"].astype(str).str.strip()
    df["Area"] = df["Area"].astype(str).str.strip()
    return df.dropna(subset=["Date", "unemployment_rate"])


def clean_state_monthly(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    # Duplicate 'Region': state name vs geographic zone
    cols = list(raw.columns)
    if cols.count("Region") == 2:
        idx = [i for i, c in enumerate(cols) if c == "Region"]
        cols[idx[1]] = "zone"
        raw.columns = cols
    df = raw.rename(columns={"Region": "state"})
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df = df.rename(
        columns={
            "Estimated Unemployment Rate (%)": "unemployment_rate",
            "Estimated Employed": "employed",
            "Estimated Labour Participation Rate (%)": "labour_participation",
        }
    )
    df["state"] = df["state"].astype(str).str.strip()
    return df.dropna(subset=["Date", "unemployment_rate"])


def main():
    long_df = clean_india_long(DATA / "Unemployment_in_India.csv")
    state_df = clean_state_monthly(DATA / "Unemployment_Rate_upto_11_2020.csv")

    # --- National trend (state-level file) ---
    monthly = state_df.groupby("Date", as_index=False)["unemployment_rate"].mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(monthly["Date"], monthly["unemployment_rate"], marker="o", linewidth=2)
    ax.axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"), alpha=0.2, color="red", label="Lockdown period (approx.)")
    ax.set_title("Average Unemployment Rate Across States (India)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_national_trend.png", dpi=150)
    plt.close()

    # --- COVID impact: 2019 baseline vs Apr–May 2020 lockdown (long dataset has 2019) ---
    long_state = long_df.groupby(["Region", "Date"], as_index=False)["unemployment_rate"].mean()
    long_state = long_state.rename(columns={"Region": "state"})
    pre_label = "Pre-COVID (2019 avg)"
    lock_label = "Lockdown peak (Apr–May 2020)"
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
    )
    covid = covid.dropna(how="any")
    covid["increase_pp"] = covid[lock_label] - covid[pre_label]
    top_spike = covid.sort_values("increase_pp", ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(top_spike))
    w = 0.35
    ax.bar(x - w / 2, top_spike[pre_label], w, label=pre_label)
    ax.bar(x + w / 2, top_spike[lock_label], w, label=lock_label)
    ax.set_xticks(x)
    ax.set_xticklabels(top_spike.index, rotation=45, ha="right")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.set_title("COVID-19 Lockdown: Largest Unemployment Spikes by State")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "02_covid_state_spike.png", dpi=150)
    plt.close()

    # --- Seasonal (month-of-year) ---
    state_df["month"] = state_df["Date"].dt.month
    seasonal = state_df.groupby("month")["unemployment_rate"].agg(["mean", "std"]).reset_index()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    seasonal["month_name"] = seasonal["month"].map(lambda m: month_names[m - 1])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(seasonal["month_name"], seasonal["mean"], yerr=seasonal["std"], capsize=4, color="steelblue")
    ax.set_title("Seasonal Pattern: Average Unemployment by Calendar Month")
    ax.set_ylabel("Unemployment Rate (%)")
    fig.tight_layout()
    fig.savefig(OUT / "03_seasonal_by_month.png", dpi=150)
    plt.close()

    # --- Heatmap state × month (2020) ---
    h = state_df[state_df["Date"].dt.year == 2020].pivot_table(
        index="state", columns="month", values="unemployment_rate", aggfunc="mean"
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(h, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
    ax.set_title("Unemployment Heatmap by State and Month (2020)")
    ax.set_xlabel("Month")
    fig.tight_layout()
    fig.savefig(OUT / "04_heatmap_2020.png", dpi=150)
    plt.close()

    # --- Rural vs Urban (long dataset) ---
    if "Area" in long_df.columns:
        ru = long_df.groupby(["Date", "Area"])["unemployment_rate"].mean().unstack()
        fig, ax = plt.subplots(figsize=(11, 5))
        for col in ru.columns:
            ax.plot(ru.index, ru[col], marker="o", label=col)
        ax.axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"), alpha=0.15, color="red")
        ax.set_title("Rural vs Urban Unemployment (India)")
        ax.set_ylabel("Unemployment Rate (%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "05_rural_urban.png", dpi=150)
        plt.close()

    # --- Zone comparison ---
    if "zone" in state_df.columns:
        zone = state_df.groupby(["Date", "zone"])["unemployment_rate"].mean().unstack()
        fig, ax = plt.subplots(figsize=(11, 5))
        for col in zone.columns:
            ax.plot(zone.index, zone[col], label=col)
        ax.set_title("Unemployment by Geographic Zone")
        ax.set_ylabel("Unemployment Rate (%)")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "06_by_zone.png", dpi=150)
        plt.close()

    print("Analysis complete. Figures saved to:", OUT)
    print("\nKey COVID spikes (percentage-point increase, top 5):")
    print(covid.sort_values("increase_pp", ascending=False).head()[["increase_pp"]])


if __name__ == "__main__":
    main()
