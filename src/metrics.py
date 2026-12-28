"""Core financial time-series, volatility, drawdown, VaR/CVaR, and correlation analytics."""

from __future__ import annotations

from typing import Dict, List, Literal

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def compute_daily_returns(
    prices: pd.Series | np.ndarray,
    method: Literal["simple", "log"] = "simple",
) -> pd.Series:
    """Compute length-aligned daily returns (leading NaN) safely across edge cases."""
    s = pd.Series(prices, dtype="float64").reset_index(drop=True)
    if len(s) <= 1:
        return pd.Series([np.nan] * len(s), dtype="float64")

    if method == "simple":
        ret = s.pct_change()
    elif method == "log":
        ratio = s / s.shift(1)
        ret = np.log(ratio.where(ratio > 0))
    else:
        raise ValueError(f"Unsupported return method: {method}")

    return ret.replace([np.inf, -np.inf], np.nan)


def compute_rolling_mean(
    prices: pd.Series | np.ndarray,
    window: int = 14,
) -> pd.Series:
    """Compute rolling moving average safely when n < window or window <= 1."""
    s = pd.Series(prices, dtype="float64").reset_index(drop=True)
    if window <= 1:
        return s.copy()
    return s.rolling(window=int(window), min_periods=int(window)).mean()


def compute_rolling_volatility(
    returns: pd.Series | np.ndarray,
    window: int = 20,
    annualize: bool = True,
) -> pd.Series:
    """Compute rolling standard deviation of daily returns (optionally annualized)."""
    r = pd.Series(returns, dtype="float64").reset_index(drop=True)
    vol = r.rolling(window=int(window), min_periods=int(window)).std(ddof=1)
    if annualize:
        vol = vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    return vol


def flag_volatility_anomalies(
    returns: pd.Series | np.ndarray,
    threshold: float = 0.02,
) -> pd.Series:
    """Flag days where |daily return| >= threshold while preserving NaN entries."""
    r = pd.Series(returns, dtype="float64").reset_index(drop=True)
    labels = pd.Series(index=r.index, dtype="object")
    valid = r.notna()
    labels.loc[valid] = np.where(
        r.loc[valid].abs() >= threshold,
        "High Volatility",
        "Normal",
    )
    return labels


def compute_drawdown_series(prices: pd.Series | np.ndarray) -> pd.Series:
    """Compute underwater drawdown series in [-1, 0] relative to running peak."""
    s = pd.Series(prices, dtype="float64").reset_index(drop=True)
    running_max = s.cummax()
    dd = (s - running_max) / running_max.replace(0, np.nan)
    return dd


def compute_var_cvar(
    returns: pd.Series | np.ndarray,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """Compute historical daily Value-at-Risk (VaR) and Expected Shortfall (CVaR)."""
    if not (0.50 < confidence < 1.0):
        raise ValueError("Confidence level must lie strictly between 0.50 and 1.0.")

    clean = pd.Series(returns, dtype="float64").dropna()
    if clean.empty:
        return {"var": np.nan, "cvar": np.nan}

    alpha = 1.0 - confidence
    var_val = float(np.quantile(clean, alpha))
    tail = clean[clean <= var_val]
    cvar_val = float(tail.mean()) if not tail.empty else var_val
    return {"var": var_val, "cvar": cvar_val}


def compute_risk_return_summary(
    prices: pd.Series | np.ndarray,
    vol_threshold: float = 0.02,
    var_confidence: float = 0.95,
    risk_free_rate: float = 0.0,
) -> Dict[str, float | int]:
    """Compute key institutional risk-return KPIs for a single price series."""
    s = pd.Series(prices, dtype="float64").dropna().reset_index(drop=True)
    ret = compute_daily_returns(s, method="simple").dropna()
    dd = compute_drawdown_series(s)
    var_stats = compute_var_cvar(ret, confidence=var_confidence)

    if len(ret) == 0:
        return {
            "observations": len(s),
            "cumulative_return": np.nan,
            "annualized_return": np.nan,
            "annualized_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "max_drawdown": np.nan,
            "hist_var": np.nan,
            "hist_cvar": np.nan,
            "best_day": np.nan,
            "worst_day": np.nan,
            "volatile_days": 0,
        }

    cum_ret = float(s.iloc[-1] / s.iloc[0] - 1.0) if s.iloc[0] > 0 else np.nan
    n_days = len(ret)
    ann_ret = float((1.0 + cum_ret) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0) if pd.notna(cum_ret) and (1.0 + cum_ret) > 0 else np.nan
    daily_std = float(ret.std(ddof=1)) if n_days > 1 else 0.0
    ann_vol = float(daily_std * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = float((ann_ret - risk_free_rate) / ann_vol) if ann_vol > 0 and pd.notna(ann_ret) else np.nan

    return {
        "observations": int(len(s)),
        "cumulative_return": cum_ret,
        "annualized_return": ann_ret,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(dd.min()),
        "hist_var": var_stats["var"],
        "hist_cvar": var_stats["cvar"],
        "best_day": float(ret.max()),
        "worst_day": float(ret.min()),
        "volatile_days": int((ret.abs() >= vol_threshold).sum()),
    }


def normalize_indices(
    df: pd.DataFrame,
    columns: List[str],
    base: float = 100.0,
) -> pd.DataFrame:
    """Rebase selected price series to `base` (default 100) at the first valid observation."""
    out = pd.DataFrame({"Date": df["Date"].values})
    for col in columns:
        series = df[col].astype(float)
        first_valid = series.dropna()
        if first_valid.empty or first_valid.iloc[0] == 0:
            out[col] = np.nan
        else:
            out[col] = base * series / first_valid.iloc[0]
    return out


def compute_return_correlation(
    df: pd.DataFrame,
    columns: List[str],
) -> pd.DataFrame:
    """Compute pairwise Pearson correlation matrix on daily simple returns."""
    if len(columns) < 2:
        raise ValueError("At least two indices are required for correlation analysis.")
    ret_df = pd.DataFrame({col: compute_daily_returns(df[col]) for col in columns})
    return ret_df.corr()
