Equity Return Prediction Using Machine Learning
Overview
This project studies whether machine learning can predict monthly stock excess returns and generate profitable long–short portfolios. It is inspired by Empirical Asset Pricing via Machine Learning (Gu, Kelly & Xiu, 2020).
Data
- Historical S&P 500 constituents, 2005–2025.
- 651 stocks with available price data; approximately 2.98 million daily observations.
- 200 eligible stocks selected each month by average daily dollar volume.
- 47,800 stock-month observations, including one missing target.

Methodology
1. Collect and validate historical market data.
2. Construct 10 features covering returns, momentum, volatility, beta, liquidity and the 52-week high.
3. Normalize features using monthly cross-sectional ranks.
4. Train models using an expanding window and chronological splits (training: 2006–2015, validation: 2016–2019, testing: 2020–2025).
5. Construct monthly equal-weight long–short portfolios (top 20 and bottom 20 stocks), including 10 bps trading costs and 1% annual short borrowing costs.
6. Evaluate forecasting accuracy, portfolio returns, factor exposures, statistical significance and transaction cost sensitivity.

Models and Results (2020–2025)
- Linear Regression
  - OOS R²: -0.0956%
  - Net cumulative return: -45.96%
  - Sharpe ratio: -0.363

- Ridge
  - OOS R²: -0.0152%
  - Net cumulative return: -35.48%
  - Sharpe ratio: -0.121

- Lasso
  - OOS R²: -0.0159%
  - Net cumulative return: +1.81%
  - Sharpe ratio: 0.172

- Random Forest
  - OOS R²: +0.0325%
  - Net cumulative return: -50.34%
  - Sharpe ratio: -0.641

Key Findings
- Random Forest achieved the lowest prediction error, but the worst portfolio performance.
- Lasso performed best economically, but its positive net return was not statistically significant.
- No model demonstrated statistically significant superior predictive accuracy or positive factor-adjusted alpha.
- Performance was sensitive to transaction costs and market conditions.

Project Structure
ML_Equity_Return_Prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01 Data Collection
│   ├── 02 Feature Engineering
│   ├── 03 Data Preparation
│   ├── 04 Dataset Construction and Modeling
│   ├── 05 Portfolio Backtesting
│   └── 06 Robustness Analysis
├── results/
└── README.md