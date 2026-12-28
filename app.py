"""FinDash — Interactive European Equity Index & Market Risk Analytics Dashboard (Streamlit)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import (
    audit_data_quality,
    get_asset_columns,
    load_default_eu_indices,
    load_uploaded_csv,
)
from src.metrics import (
    compute_daily_returns,
    compute_drawdown_series,
    compute_return_correlation,
    compute_risk_return_summary,
    compute_rolling_mean,
    compute_rolling_volatility,
    flag_volatility_anomalies,
    normalize_indices,
)

st.set_page_config(
    page_title="FinDash — Market & Risk Analytics",
    page_icon="📈",
    layout="wide",
)

st.title("FinDash — Interactive Equity Index & Risk Analytics")
st.caption(
    "Python / Streamlit upgrade of UQ BSAN3210 FinDash — featuring rolling trends, "
    "volatility anomaly flagging, drawdown tracking, Historical VaR/CVaR, and multi-index correlation."
)

# ---------- Sidebar: Data Source & Controls ----------
with st.sidebar:
    st.header("Data & Parameters")
    uploaded = st.file_uploader("Upload Custom CSV (optional)", type=["csv"])
    st.caption("Expected schema: `Date` + one or more numeric index/price columns.")

    if uploaded is not None:
        try:
            base_df = load_uploaded_csv(uploaded.getvalue(), filename=uploaded.name)
            st.success(f"Loaded custom file: {uploaded.name} ({len(base_df):,} rows)")
        except ValueError as err:
            st.error(str(err))
            base_df = load_default_eu_indices()
    else:
        base_df = load_default_eu_indices()

    asset_cols = get_asset_columns(base_df)
    selected_idx = st.selectbox("Primary Index", options=asset_cols, index=0)

    min_d = base_df["Date"].min().date()
    max_d = base_df["Date"].max().date()
    date_range = st.date_input(
        "Date Range",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
    )

    st.divider()
    rolling_win = st.slider("Rolling Window (trading days)", min_value=5, max_value=90, value=20, step=1)
    vol_thr = st.number_input(
        "Volatility Alert Threshold (|daily return|)",
        min_value=0.005,
        max_value=0.20,
        value=0.02,
        step=0.005,
        format="%.3f",
    )
    var_conf = st.select_slider("Historical VaR / CVaR Confidence", options=[0.90, 0.95, 0.99], value=0.95)
    show_vol_pts = st.checkbox("Highlight High-Volatility Days", value=True)

# Filter date window safely
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_dt, end_dt = pd.Timestamp(min_d), pd.Timestamp(max_d)

filt_df = base_df[(base_df["Date"] >= start_dt) & (base_df["Date"] <= end_dt)].reset_index(drop=True)
if len(filt_df) < 3:
    st.warning("Please select a date range containing at least 3 trading days.")
    st.stop()

# Core series for selected index
prices = filt_df[selected_idx]
returns = compute_daily_returns(prices, method="simple")
rolling_ma = compute_rolling_mean(prices, window=rolling_win)
rolling_vol = compute_rolling_volatility(returns, window=rolling_win, annualize=True)
drawdown = compute_drawdown_series(prices)
vol_flag = flag_volatility_anomalies(returns, threshold=vol_thr)
kpis = compute_risk_return_summary(prices, vol_threshold=vol_thr, var_confidence=var_conf)

anal_df = pd.DataFrame(
    {
        "Date": filt_df["Date"],
        "Price": prices,
        "RollingMean": rolling_ma,
        "DailyReturn": returns,
        "RollingAnnVol": rolling_vol,
        "Drawdown": drawdown,
        "VolatilityFlag": vol_flag,
    }
)

tab_overview, tab_risk, tab_compare, tab_export = st.tabs(
    ["Overview & Data Audit", "Trend, Volatility & Risk", "Multi-Index Comparison", "Export"]
)

# ---------- Tab 1: Overview ----------
with tab_overview:
    audit_tbl, meta = audit_data_quality(filt_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trading Days", f"{meta['rows']:,}")
    c2.metric("Indices Tracked", f"{meta['num_indices']}")
    c3.metric("Window Start", meta["start_date"])
    c4.metric("Window End", meta["end_date"])

    st.subheader("Data Quality & Summary Audit")
    st.dataframe(audit_tbl, use_container_width=True, hide_index=True)

    st.subheader("Dataset Preview (First 15 Rows)")
    st.dataframe(filt_df.head(15), use_container_width=True, hide_index=True)

# ---------- Tab 2: Trend, Volatility & Risk ----------
with tab_risk:
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Cumulative Return", f"{kpis['cumulative_return']*100:.1f}%")
    m2.metric("Annualized Return", f"{kpis['annualized_return']*100:.2f}%")
    m3.metric("Annualized Vol", f"{kpis['annualized_volatility']*100:.2f}%")
    m4.metric("Sharpe (rf=0%)", f"{kpis['sharpe_ratio']:.2f}")
    m5.metric("Max Drawdown", f"{kpis['max_drawdown']*100:.2f}%")
    m6.metric(f"Daily VaR ({int(var_conf*100)}%)", f"{kpis['hist_var']*100:.2f}%")

    # Price + Rolling MA + High Volatility markers
    fig_price = go.Figure()
    fig_price.add_trace(
        go.Scatter(
            x=anal_df["Date"],
            y=anal_df["Price"],
            mode="lines",
            name="Close Price",
            line=dict(color="#0F172A", width=1.4),
        )
    )
    fig_price.add_trace(
        go.Scatter(
            x=anal_df["Date"],
            y=anal_df["RollingMean"],
            mode="lines",
            name=f"{rolling_win}D Moving Average",
            line=dict(color="#2563EB", width=2.0),
        )
    )
    if show_vol_pts:
        hi = anal_df[anal_df["VolatilityFlag"] == "High Volatility"]
        fig_price.add_trace(
            go.Scatter(
                x=hi["Date"],
                y=hi["Price"],
                mode="markers",
                name=f"|Return| >= {vol_thr*100:.1f}% ({len(hi)} days)",
                marker=dict(color="#DC2626", size=6, opacity=0.85),
            )
        )
    fig_price.update_layout(
        title=f"{selected_idx} — Price, {rolling_win}-Day Rolling Mean & Volatility Alerts",
        xaxis_title=None,
        yaxis_title="Index Level",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig_price, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_hist = px.histogram(
            anal_df.dropna(subset=["DailyReturn"]),
            x="DailyReturn",
            nbins=50,
            title=f"{selected_idx} — Daily Return Distribution with VaR / CVaR",
            color_discrete_sequence=["#2563EB"],
        )
        fig_hist.add_vline(
            x=kpis["hist_var"],
            line_dash="dash",
            line_color="#D97706",
            annotation_text=f"VaR {int(var_conf*100)}%: {kpis['hist_var']*100:.2f}%",
        )
        fig_hist.add_vline(
            x=kpis["hist_cvar"],
            line_dash="dot",
            line_color="#DC2626",
            annotation_text=f"CVaR: {kpis['hist_cvar']*100:.2f}%",
            annotation_position="top left",
        )
        fig_hist.update_layout(height=360, xaxis_tickformat=".1%")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        fig_dd = go.Figure()
        fig_dd.add_trace(
            go.Scatter(
                x=anal_df["Date"],
                y=anal_df["Drawdown"],
                fill="tozeroy",
                mode="lines",
                line=dict(color="#DC2626", width=1.4),
                fillcolor="rgba(220, 38, 38, 0.18)",
                name="Drawdown",
            )
        )
        fig_dd.update_layout(
            title=f"{selected_idx} — Underwater Drawdown (Max: {kpis['max_drawdown']*100:.2f}%)",
            yaxis_title="Drawdown",
            yaxis_tickformat=".0%",
            height=360,
        )
        st.plotly_chart(fig_dd, use_container_width=True)

# ---------- Tab 3: Multi-Index Comparison ----------
with tab_compare:
    picks = st.multiselect(
        "Select Indices to Compare",
        options=asset_cols,
        default=asset_cols,
    )
    if len(picks) < 2:
        st.info("Select at least two indices to display normalized performance and correlation.")
    else:
        norm_df = normalize_indices(filt_df, picks, base=100.0)
        long_df = norm_df.melt(id_vars="Date", var_name="Index", value_name="NormalizedPrice")
        fig_multi = px.line(
            long_df,
            x="Date",
            y="NormalizedPrice",
            color="Index",
            title="Multi-Index Performance Comparison (Rebased to 100)",
        )
        fig_multi.update_layout(height=400, hovermode="x unified", yaxis_title="Index (Start = 100)")
        st.plotly_chart(fig_multi, use_container_width=True)

        corr_mat = compute_return_correlation(filt_df, picks)
        c_left, c_right = st.columns([1.15, 1.0])
        with c_left:
            fig_corr = px.imshow(
                corr_mat,
                text_auto=".2f",
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                title="Pairwise Daily-Return Correlation Heatmap",
            )
            fig_corr.update_layout(height=380)
            st.plotly_chart(fig_corr, use_container_width=True)

        with c_right:
            comp_rows = []
            for idx in picks:
                s_kpi = compute_risk_return_summary(filt_df[idx], vol_threshold=vol_thr, var_confidence=var_conf)
                comp_rows.append(
                    {
                        "Index": idx,
                        "Ann. Return (%)": round(s_kpi["annualized_return"] * 100, 2),
                        "Ann. Vol (%)": round(s_kpi["annualized_volatility"] * 100, 2),
                        "Sharpe": round(s_kpi["sharpe_ratio"], 2),
                        "Max DD (%)": round(s_kpi["max_drawdown"] * 100, 2),
                        f"VaR {int(var_conf*100)}% (%)": round(s_kpi["hist_var"] * 100, 2),
                    }
                )
            st.subheader("Cross-Market Risk-Return Summary")
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

# ---------- Tab 4: Export ----------
with tab_export:
    st.subheader("Download Analytics Outputs")
    kpi_df = pd.DataFrame([{"Index": selected_idx, **kpis}])
    st.download_button(
        label="Download Risk-Return Summary (CSV)",
        data=kpi_df.to_csv(index=False).encode("utf-8"),
        file_name=f"FinDash_Summary_{selected_idx}.csv",
        mime="text/csv",
    )
    st.download_button(
        label="Download Enriched Time-Series Table (CSV)",
        data=anal_df.to_csv(index=False).encode("utf-8"),
        file_name=f"FinDash_TimeSeries_{selected_idx}.csv",
        mime="text/csv",
    )
    st.download_button(
        label="Download Interactive Price Chart (HTML)",
        data=fig_price.to_html(include_plotlyjs="cdn").encode("utf-8"),
        file_name=f"FinDash_PriceChart_{selected_idx}.html",
        mime="text/html",
    )
