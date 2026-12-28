# FinDash — Interactive Equity Index & Market Risk Analytics Dashboard

An interactive **Python / Streamlit + Plotly** financial analytics application for monitoring European equity indices (**DAX, SMI, CAC, FTSE**) or custom uploaded price series.

> **Project Evolution:** Upgraded from an academic **R Shiny** coursework prototype (UQ `BSAN3210`) into a modular, unit-tested Python analytics application featuring institutional risk metrics (**Drawdown**, **Historical VaR & CVaR / Expected Shortfall**, **Annualized Volatility**, **Sharpe Ratio**), defensive CSV schema validation, and an automated 12-case `pytest` suite.

---

## Key Features & Engineering Highlights

- **Modular Analytics Engine (`src/metrics.py`):** Decoupled pure vectorized Pandas/NumPy functions from UI state so all risk-return calculations are reusable and unit-tested.
- **Defensive Edge-Case Handling:**
  - Strict length-aligned daily returns (leading `NaN`) preventing vector-length mismatches in reactive plots.
  - Safe rolling window handling when `n < window` or `window <= 1`.
  - Strict `.csv` file-type & schema validation (`Date` + numeric price columns) with chronological sorting and duplicate-date deduplication.
- **Upgraded Market Risk Analytics:**
  - Configurable moving average and `|daily return| >= threshold` volatility anomaly flagging.
  - Underwater **Maximum Drawdown** tracking and **Historical 90% / 95% / 99% VaR & CVaR (Expected Shortfall)**.
  - Base-100 multi-index normalized performance comparison and daily-return correlation heatmap.
  - One-click export for summary risk tables (CSV), enriched time series (CSV), and interactive Plotly charts (HTML).

---

## Verified Cross-Market Risk-Return Summary (`EuStockMarkets`, n = 1,860 trading days)

| Index | Cumulative Return | Ann. Return | Ann. Volatility | Sharpe (rf = 0%) | Max Drawdown | 95% Daily VaR | 95% Daily CVaR | High-Vol Days (\|r\| ≥ 2%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DAX** | +236.07% | 17.86% | 16.32% | 1.09 | -22.62% | -1.57% | -2.33% | 101 |
| **SMI** | +357.44% | 22.89% | 14.66% | 1.56 | -22.91% | -1.39% | -2.12% | 80 |
| **CAC** | +125.35% | 11.64% | 17.50% | 0.67 | -26.95% | -1.72% | -2.42% | 133 |
| **FTSE** | +123.24% | 11.50% | 12.64% | 0.91 | -18.29% | -1.25% | -1.68% | 39 |

---

## Visual Previews

### 1. Trend, Volatility Alerts & Underwater Drawdown (DAX)
![FinDash Price and Drawdown](figures/findash_price_drawdown.png)

### 2. Daily Return Distribution & Tail Risk (95% VaR / CVaR)
![FinDash Return Distribution and VaR](figures/findash_return_var.png)

### 3. Multi-Index Normalized Comparison & Return Correlation Matrix
![FinDash Multi-Index Comparison and Correlation](figures/findash_comparison_corr.png)

---

## Project Structure

```text
findash-market-analytics/
├── app.py                        # Streamlit interactive 4-tab dashboard
├── generate_preview_charts.py    # Static chart & KPI generator for reporting
├── data/
│   └── eu_stock_markets.csv      # Daily closing prices (DAX, SMI, CAC, FTSE; 1,860 rows)
├── src/
│   ├── data_loader.py            # CSV schema validation, standardization & data quality audit
│   └── metrics.py                # Returns, rolling stats, drawdown, VaR/CVaR, Sharpe, correlation
├── tests/
│   └── test_metrics.py           # 12 automated pytest unit & validation tests
├── figures/                      # Generated portfolio visualizations
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the 12-case automated test suite
pytest -v

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```

### Custom CSV Upload Format
Upload any `.csv` file containing a `Date` column and one or more numeric asset/index columns:
```csv
Date,DAX,SMI,CAC,FTSE
2025-01-02,19909.14,11600.90,7393.76,8260.09
2025-01-03,19906.08,11642.10,7282.22,8223.98
```
