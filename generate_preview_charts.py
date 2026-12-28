"""Generate static portfolio preview charts and KPI summary for FinDash README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import get_asset_columns, load_default_eu_indices
from src.metrics import (
    compute_daily_returns,
    compute_drawdown_series,
    compute_return_correlation,
    compute_risk_return_summary,
    compute_rolling_mean,
    flag_volatility_anomalies,
    normalize_indices,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)

    df = load_default_eu_indices()
    indices = get_asset_columns(df)

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"

    # 1. DAX Price + 20D Rolling Mean + High Volatility Alerts + Underwater Drawdown
    idx = "DAX"
    prices = df[idx]
    ret = compute_daily_returns(prices)
    ma20 = compute_rolling_mean(prices, window=20)
    dd = compute_drawdown_series(prices)
    flags = flag_volatility_anomalies(ret, threshold=0.02)
    kpi = compute_risk_return_summary(prices, vol_threshold=0.02, var_confidence=0.95)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(df["Date"], prices, color="#0F172A", lw=1.2, label="DAX Close")
    ax1.plot(df["Date"], ma20, color="#2563EB", lw=1.8, label="20-Day Moving Average")
    hi_mask = flags == "High Volatility"
    ax1.scatter(
        df.loc[hi_mask, "Date"],
        prices.loc[hi_mask],
        color="#DC2626",
        s=18,
        zorder=4,
        label=f"|Daily Return| >= 2.0% ({int(hi_mask.sum())} days)",
    )
    ax1.set_title(
        f"FinDash — {idx} Trend, Volatility Alerts & Drawdown "
        f"(Ann. Return {kpi['annualized_return']*100:.1f}%, Sharpe {kpi['sharpe_ratio']:.2f})"
    )
    ax1.set_ylabel("Index Level")
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    ax2.fill_between(df["Date"], dd * 100, 0, color="#DC2626", alpha=0.22)
    ax2.plot(df["Date"], dd * 100, color="#DC2626", lw=1.1)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title(f"Underwater Drawdown (Max Drawdown: {kpi['max_drawdown']*100:.2f}%)", fontsize=10.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "findash_price_drawdown.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Daily Return Distribution + Historical 95% VaR & CVaR
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    clean_ret = ret.dropna() * 100
    sns.histplot(clean_ret, bins=55, kde=True, color="#2563EB", edgecolor="white", ax=ax)
    ax.axvline(kpi["hist_var"] * 100, color="#D97706", linestyle="--", lw=2.0, label=f"95% Historical VaR: {kpi['hist_var']*100:.2f}%")
    ax.axvline(kpi["hist_cvar"] * 100, color="#DC2626", linestyle=":", lw=2.2, label=f"95% CVaR (Expected Shortfall): {kpi['hist_cvar']*100:.2f}%")
    ax.set_title("DAX Daily Return Distribution & Tail Risk (VaR / CVaR)")
    ax.set_xlabel("Daily Return (%)")
    ax.set_ylabel("Trading Days")
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "findash_return_var.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Multi-Index Normalized Comparison + Correlation Heatmap
    norm_df = normalize_indices(df, indices, base=100.0)
    corr_mat = compute_return_correlation(df, indices)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    colors = {"DAX": "#1D4ED8", "SMI": "#059669", "CAC": "#D97706", "FTSE": "#7C3AED"}
    for col in indices:
        ax1.plot(norm_df["Date"], norm_df[col], lw=1.8, label=col, color=colors.get(col))
    ax1.set_title("European Equity Indices — Normalized Performance (Base = 100)")
    ax1.set_ylabel("Normalized Index Level")
    ax1.legend(loc="upper left", frameon=True)

    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax2,
    )
    ax2.set_title("Daily-Return Correlation Matrix")
    plt.tight_layout()
    fig.savefig(fig_dir / "findash_comparison_corr.png", bbox_inches="tight")
    plt.close(fig)

    # Print cross-market summary table
    rows = []
    for col in indices:
        s = compute_risk_return_summary(df[col], vol_threshold=0.02, var_confidence=0.95)
        rows.append(
            {
                "index": col,
                "observations": s["observations"],
                "cum_return_pct": round(s["cumulative_return"] * 100, 2),
                "ann_return_pct": round(s["annualized_return"] * 100, 2),
                "ann_vol_pct": round(s["annualized_volatility"] * 100, 2),
                "sharpe": round(s["sharpe_ratio"], 2),
                "max_dd_pct": round(s["max_drawdown"] * 100, 2),
                "var95_pct": round(s["hist_var"] * 100, 2),
                "cvar95_pct": round(s["hist_cvar"] * 100, 2),
                "volatile_days": s["volatile_days"],
            }
        )
    summary_df = pd.DataFrame(rows)
    print("\n================ FINDASH RISK-RETURN SUMMARY ================")
    print(summary_df.to_string(index=False))
    (root / "figures" / "summary_metrics.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
