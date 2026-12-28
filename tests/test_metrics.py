"""Automated 12-case unit & validation test suite for FinDash Market Analytics."""

from io import StringIO

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_default_eu_indices, load_uploaded_csv
from src.metrics import (
    compute_daily_returns,
    compute_drawdown_series,
    compute_return_correlation,
    compute_risk_return_summary,
    compute_rolling_mean,
    compute_var_cvar,
    flag_volatility_anomalies,
    normalize_indices,
)


def test_01_load_default_dataset():
    df = load_default_eu_indices()
    assert len(df) == 1860
    assert list(df.columns) == ["Date", "DAX", "SMI", "CAC", "FTSE"]


def test_02_reject_non_csv_upload():
    with pytest.raises(ValueError, match="only .csv files"):
        load_uploaded_csv(b"dummy", filename="malicious.xlsx")


def test_03_reject_missing_date_column():
    csv_buf = StringIO("DAX,SMI\n100,200\n101,202\n")
    with pytest.raises(ValueError, match="Date"):
        load_uploaded_csv(csv_buf, filename="bad.csv")


def test_04_accept_valid_custom_csv_and_sort_dates():
    csv_buf = StringIO("date,DAX,FTSE\n2025-01-03,110,210\n2025-01-02,100,200\n2025-01-04,105,205\n")
    df = load_uploaded_csv(csv_buf, filename="custom.csv")
    assert list(df["Date"].dt.strftime("%Y-%m-%d")) == ["2025-01-02", "2025-01-03", "2025-01-04"]
    assert list(df["DAX"]) == [100.0, 110.0, 105.0]


def test_05_daily_returns_length_alignment():
    prices = pd.Series([100.0, 105.0, 102.9, 108.0])
    ret = compute_daily_returns(prices)
    assert len(ret) == len(prices)
    assert np.isnan(ret.iloc[0])
    assert ret.iloc[1] == pytest.approx(0.05)


def test_06_daily_returns_constant_vector():
    prices = pd.Series([500.0, 500.0, 500.0, 500.0])
    ret = compute_daily_returns(prices)
    assert np.isnan(ret.iloc[0])
    assert np.allclose(ret.iloc[1:], 0.0)


def test_07_rolling_mean_short_vector_edge_case():
    prices = pd.Series([10.0, 20.0, 30.0])
    rm = compute_rolling_mean(prices, window=10)
    assert len(rm) == 3
    assert rm.isna().all()


def test_08_volatility_anomaly_flagging():
    ret = pd.Series([np.nan, 0.005, -0.025, 0.031, -0.01])
    flags = flag_volatility_anomalies(ret, threshold=0.02)
    assert pd.isna(flags.iloc[0])
    assert list(flags.iloc[1:]) == ["Normal", "High Volatility", "High Volatility", "Normal"]


def test_09_drawdown_bounds_and_exact_peak_to_trough():
    prices = pd.Series([100.0, 120.0, 90.0, 110.0])
    dd = compute_drawdown_series(prices)
    assert (dd <= 0.0 + 1e-12).all()
    assert (dd >= -1.0 - 1e-12).all()
    assert dd.min() == pytest.approx(-0.25)


def test_10_var_cvar_monotonicity():
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.0005, 0.015, size=1000))
    stats = compute_var_cvar(returns, confidence=0.95)
    assert stats["cvar"] <= stats["var"] < 0


def test_11_normalized_indices_start_at_100():
    df = load_default_eu_indices().head(20)
    norm = normalize_indices(df, ["DAX", "SMI", "CAC", "FTSE"], base=100.0)
    for col in ["DAX", "SMI", "CAC", "FTSE"]:
        assert norm[col].iloc[0] == pytest.approx(100.0)


def test_12_correlation_matrix_symmetry_and_kpi_summary():
    df = load_default_eu_indices().head(250)
    corr = compute_return_correlation(df, ["DAX", "SMI", "CAC", "FTSE"])
    assert corr.shape == (4, 4)
    assert np.allclose(np.diag(corr.values), 1.0)
    assert np.allclose(corr.values, corr.values.T)

    kpi = compute_risk_return_summary(df["DAX"])
    assert kpi["observations"] == 250
    assert kpi["max_drawdown"] <= 0.0
