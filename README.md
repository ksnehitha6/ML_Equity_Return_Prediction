# Empirical Asset Pricing via Machine Learning

**An out-of-sample study of monthly excess returns for historical S&P 500 constituents, 2005–2025.**

This project investigates whether machine learning models can improve equity return forecasts relative to simple benchmarks and whether those forecasts translate into economically meaningful long–short portfolio performance after execution costs.

The study is inspired by [Gu, Kelly and Xiu (2020), *Empirical Asset Pricing via Machine Learning*](https://doi.org/10.1093/rfs/hhaa009). It is an independent, simplified empirical study using freely accessible data, not a full replication of the paper's universe, characteristics, sample or model suite.

**Main finding:** None of the five predictive models delivers statistically significant superior out-of-sample forecast accuracy relative to an expanding historical-mean benchmark or statistically significant positive net portfolio returns. Lasso produces a modest positive cumulative return at the assumed base-case costs, but does not exhibit statistically significant positive factor-adjusted alpha.

## 1. Research questions

- Can price-, volume- and risk-based stock characteristics predict next-month excess returns?
- Do regularized linear or nonlinear models outperform simple historical-mean forecasts?
- Does improved forecast accuracy translate into profitable long–short portfolios?
- How sensitive are the results to transaction costs, market conditions and factor exposures?

## 2. Data and universe construction

| Source | Purpose |
|---|---|
| [Yahoo Finance](https://finance.yahoo.com/) via `yfinance` | Daily OHLCV and adjusted closing prices for equities and SPY |
| [Historical S&P 500 membership](https://github.com/fja05680/sp500) | Reconstruct the candidate stock universe using historical membership |
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Monthly risk-free rates and Fama–French three-factor returns |

The analysis uses daily price history from January 2005 through December 2025. At each monthly signal date, eligible historical index members with complete, valid features are ranked by trailing average daily dollar volume (ADV). The 200 most liquid **available** eligible stocks are selected, without using future return availability to make the selection.

| Dataset statistic | Value |
|---|---:|
| Historical candidate tickers (2005–2025) | 1,011 |
| Successful price downloads | 651 |
| Unavailable tickers | 360 |
| Daily price observations downloaded | 2,979,887 |
| Monthly feature rows before eligibility filtering | 142,061 |
| Complete feature rows | 133,060 |
| Eligible stock-month observations | 88,775 |
| Monthly signal dates | 239 |
| Stocks selected per month | 200 |
| Selected stock-month observations | 47,800 |
| Available next-month targets | 47,799 |

The eligible universe ranges from 254 to 487 stocks per signal month. All signal months have at least 200 eligible stocks. Selection uses historical membership rather than today's S&P 500 constituents; however, the incomplete historical price coverage and unresolved ticker-identity issues mean that **the dataset is not survivorship-bias-free**.

Data quality checks include duplicate dates, chronological ordering, OHLC consistency, zero-volume observations and extreme daily returns. The audit identified two OHLC flags, 11,313 zero-volume observations and 265 daily price moves exceeding 50% in absolute value. Zero-volume prices are not accepted as valid monthly target endpoints. One selected target is unavailable (CCI, July 2020); it is not replaced or imputed.

## 3. Feature engineering

Features are constructed using information available at the signal month-end.

| ID | Characteristic | Construction |
|---|---|---|
| F01 | One-month return | Monthly adjusted-price return |
| F02 | Three-month momentum | Trailing three-month compounded return |
| F03 | Six-month momentum | Trailing six-month compounded return |
| F04 | 12–1 month momentum | Longer-horizon momentum excluding the most recent month |
| F05 | Short-term volatility | Annualized standard deviation of trailing 20 daily returns |
| F06 | Medium-term volatility | Annualized standard deviation of trailing 60 daily returns |
| F07 | Market beta | Trailing 252-session beta relative to SPY |
| F08 | Liquidity | Trailing 20-session average of closing price × volume |
| F09 | Volume change | Relative change in average volume over consecutive 20-session windows |
| F10 | Distance from 52-week high | 1 − current adjusted price / trailing 252-session maximum adjusted price |

Monthly cross-sectional ranks are mapped to the interval [−1, 1], with average ranks for ties. This places the characteristics on a comparable scale without fitting a normalization transformation on future months.

The supervised learning target is the next calendar month's excess return:

**Target = (next month-end adjusted price / signal month-end adjusted price − 1) − next month's risk-free return.**

Prediction targets use month-end adjusted prices; the portfolio backtest uses separate execution prices to avoid treating the signal-period close as an executable price after it has become known.

## 4. Experimental design

The sample is split chronologically by **target month**, not randomly.

| Split | Target period | Rows | Valid targets |
|---|---|---:|---:|
| Training | Feb 2006 – Dec 2015 | 23,800 | 23,800 |
| Validation | Jan 2016 – Dec 2019 | 9,600 | 9,600 |
| Test | Jan 2020 – Dec 2025 | 14,400 | 14,399 |

Models and benchmarks are evaluated with an expanding training window. Each monthly refit uses only previously realized targets. Hyperparameters are selected on the validation period and then held fixed during testing.

| Model | Locked configuration |
|---|---|
| Zero forecast | Predict 0 excess return |
| Historical mean | Expanding pooled mean of realized excess returns |
| Linear regression | Ordinary least squares |
| Ridge | Regularization λ = 1; scikit-learn penalty scaled by training sample size |
| Lasso | Alpha = 0.0005 |
| Random forest | 100 trees, depth 3, minimum leaf size 100, 7 candidate features per split |
| Gradient boosting | 100 trees, depth 1, learning rate 0.03, minimum leaf size 100 |

Tree models use a fixed random seed (42). The test run produces 100,800 forecasts across seven models and benchmarks.

### Forecast metrics

- Mean absolute error (MAE) and root mean squared error (RMSE).
- Out-of-sample R² relative to both zero and the expanding historical mean.
- Monthly cross-sectional Pearson information coefficient (IC) and Spearman rank IC.
- Paired squared-error comparisons against the historical-mean benchmark, aggregated by month, using heteroskedasticity- and autocorrelation-consistent (HAC) inference with three lags and Holm multiple-testing correction.

## 5. Out-of-sample forecast results (2020–2025)

| Model | RMSE | OOS R² vs zero | OOS R² vs historical mean | Mean rank IC |
|---|---:|---:|---:|---:|
| Zero | 9.7523% | 0.0000% | −0.6832% | — |
| Historical mean | 9.7191% | 0.6785% | 0.0000% | — |
| Linear regression | 9.7238% | 0.5836% | −0.0956% | −0.0214 |
| Ridge | 9.7199% | 0.6634% | −0.0152% | −0.0153 |
| Lasso | 9.7199% | 0.6627% | −0.0159% | −0.0018 |
| Random forest | **9.7175%** | **0.7108%** | **0.0325%** | −0.0093 |
| Gradient boosting | 9.7210% | 0.6390% | −0.0398% | −0.0171 |

Random forest has the lowest test RMSE, but its improvement over the historical mean is marginal. No predictive model significantly outperforms the historical mean in the paired forecast-loss tests, and all five mean test rank ICs are negative. Model rankings are reported descriptively, not used to choose or retune a strategy on the test period.

## 6. Long–short portfolio backtest

At each monthly rebalance, the 20 highest-ranked stocks receive equal long weights of +5%, and the 20 lowest-ranked stocks receive equal short weights of −5%. Ties are resolved deterministically by ticker. The construction targets zero net dollar exposure and 200% gross exposure on unit starting equity; it does not enforce market-beta neutrality.

- Signals use preceding month-end information.
- Entry occurs at the first trading session's open of the target month; rebalancing occurs at the following month's first open. The final period is liquidated at the last available December 2025 close.
- Adjusted execution opens are approximated using the daily adjusted-close/close ratio.
- Trading costs are 10 basis points per dollar traded in the base case, accounting for weight drift and final liquidation.
- Short borrowing is charged at an illustrative 1% annual rate using starting short notional and calendar-day accrual.
- Collateral interest, margin financing, market impact beyond the assumed cost rate and stock-specific borrow constraints are not modelled.

The five predictive models generate 14,400 portfolio holding records and 360 monthly portfolio return records, with 72 evaluation months per model.

### Net portfolio performance

| Model | Cumulative return | CAGR | Annualized volatility | Sharpe ratio | Maximum drawdown |
|---|---:|---:|---:|---:|---:|
| Linear regression | −45.96% | −9.75% | 21.85% | −0.363 | −54.13% |
| Ridge | −35.48% | −7.04% | 27.77% | −0.121 | −55.52% |
| Lasso | **+1.81%** | **+0.30%** | 33.03% | **0.172** | −43.37% |
| Random forest | −50.34% | −11.01% | 16.09% | −0.641 | −51.51% |
| Gradient boosting | −32.19% | −6.27% | 22.47% | −0.175 | −43.26% |

![Cumulative net long–short portfolio returns, 2020–2025](results/cumulative_portfolio_returns.png)

Returns are compounded into an illustrative equity curve. The annualized Sharpe ratio uses net long–short spread returns with a zero reference return, rather than subtracting the risk-free rate a second time. No model generates statistically significant positive mean net returns using HAC inference with Holm correction.

## 7. Robustness and interpretation

### Transaction cost sensitivity

Six-year cumulative portfolio returns under alternative trading cost assumptions. Short borrowing remains 1% annually in every scenario, including 0 bps.

| Model | 0 bps | 5 bps | 10 bps | 25 bps | 50 bps |
|---|---:|---:|---:|---:|---:|
| Linear regression | −34.84% | −40.66% | −45.96% | −59.22% | −74.56% |
| Ridge | −24.18% | −30.05% | −35.48% | −49.38% | −66.28% |
| Lasso | 16.53% | 8.92% | 1.81% | −16.90% | −40.83% |
| Random forest | −39.77% | −45.31% | −50.34% | −62.87% | −77.19% |
| Gradient boosting | −19.50% | −26.11% | −32.19% | −47.62% | −66.01% |

Four models lose money even at zero assumed trading costs. Lasso's positive compounded return disappears between the tested 10 and 25 bps scenarios.

### Market regimes and factor attribution

All five strategies have positive average monthly returns in the 46 rising-market months and negative averages in the 26 falling-market months, using the realized broad-market return to classify regimes. This is an ex-post diagnostic, not an implementable timing rule.

A three-factor regression estimates alpha and exposure to market excess return, SMB and HML:

**Net long–short return = α + β₁(Mkt−RF) + β₂(SMB) + β₃(HML) + ε.**

| Model | Annualized alpha | Market beta | Alpha p-value (unadjusted) | R² |
|---|---:|---:|---:|---:|
| Linear regression | −11.45% | 0.388 | 0.1464 | 23.94% |
| Ridge | −11.17% | 0.751 | 0.1678 | 44.08% |
| Lasso | −4.11% | 0.960 | 0.5996 | 49.16% |
| Random forest | −13.86% | 0.333 | 0.0134 | 19.95% |
| Gradient boosting | −11.68% | 0.715 | 0.0901 | 45.92% |

Annualized alpha is 12 times the monthly intercept (arithmetic, not CAGR). Factor attribution is approximate because calendar-month factors are not perfectly aligned with the execution periods. The results indicate that dollar neutrality does not imply market neutrality. No positive factor-adjusted alpha is established.

### Feature importance

A pre-test model snapshot is fitted using the combined 33,400 training and validation observations and the locked hyperparameters. Absolute linear coefficients and tree impurity-based importances are normalized within each model.

- Distance from the 52-week high (F10) is the most important feature in all three linear models. Lasso retains only F10 in this snapshot, with a positive coefficient.
- 60-day volatility (F06) dominates the two tree-based models.
- Importance is model-specific and may be affected by correlated features; it is not evidence of causality or genuine out-of-sample predictability.

![Relative model feature importance](results/feature_importance.png)

## 8. Repository structure

```text
ML_Equity_Return_Prediction/
├── README.md
├── data/
│   ├── raw/
│   │   ├── prices/
│   │   ├── download_log.csv
│   │   ├── F-F_Research_Data_Factors.csv
│   │   ├── S&P 500 Historical Components.csv
│   │   └── SPY.csv
│   └── processed/
│       ├── risk_free.csv
│       ├── monthly_universe.csv
│       ├── stock_month_features.csv
│       ├── selected_stock_month_features.csv
│       ├── stock_month_targets.csv
│       ├── normalized_stock_month_targets.csv
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       ├── test_predictions.csv
│       ├── test_portfolio_holdings.csv
│       ├── portfolio_execution_returns.csv
│       ├── gross_portfolio_returns.csv
│       ├── portfolio_turnover.csv
│       └── net_portfolio_returns.csv
├── notebooks/
│   ├── 01_Data_Collection.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Data_Preparation.ipynb
│   ├── 04_dataset_construction_and_modeling.ipynb
│   ├── 05_Portfolio_Backtesting.ipynb
│   └── 06_robustness_analysis.ipynb
└── results/
    ├── test_model_metrics.csv
    ├── portfolio_performance.csv
    ├── cumulative_portfolio_returns.png
    ├── factor_alpha.csv
    ├── transaction_cost_sensitivity.csv
    ├── market_regime_analysis.csv
    ├── portfolio_significance.csv
    ├── forecast_significance.csv
    ├── feature_importance.csv
    └── feature_importance.png
```

## 9. Reproducing the study

The analysis is implemented in Python using Jupyter notebooks, CSV-based intermediate datasets, NumPy, SciPy, scikit-learn, statsmodels, Matplotlib and yfinance.

From the project root, install the dependencies in a virtual environment as appropriate for your system:

```bash
python -m pip install jupyter numpy scipy pandas scikit-learn statsmodels matplotlib yfinance
```

Launch Jupyter from the notebooks directory so the relative `../data/` and `../results/` paths resolve correctly:

```bash
cd notebooks
jupyter notebook
```

Run notebooks 01 through 06 in numerical order. Notebook 01 requires internet access for market-data downloads; the historical membership CSV and monthly factor data should be placed in `data/raw/` using the names shown above. Subsequent notebooks use saved intermediate CSV files. If a kernel is restarted, rerun its initialization and data-loading cells.

For an exact replication, preserve the original source-file snapshots, download log and actual dependency versions. Data sources can revise their historical records and ticker mappings, so a fresh download is not guaranteed to reproduce the reported counts or returns. The installation command describes the dependencies, not a pinned environment.

Before publishing the repository, verify applicable third-party data terms and avoid committing raw price histories or other restricted datasets unless redistribution is permitted. The notebooks, data-acquisition instructions, aggregated results and plots can document the workflow without requiring redistribution of the entire raw dataset.

## 10. Limitations and conclusion

- **Coverage and security identity:** 360 historical candidate tickers could not be downloaded; delisting returns, ticker changes and ticker reuse are not comprehensively resolved. A survivorship-bias-free or fully point-in-time database is not claimed.
- **Restricted predictors and universe:** Ten market-derived predictors and a liquidity-screened historical large-cap universe are narrower than the original paper. Fundamental and macroeconomic characteristics are not included.
- **Execution assumptions:** Estimated adjusted opens, simplified cost and borrowing models, weight drift calculations without full cost feedback, deterministic tie-breaking and no capacity or market-impact model limit real-world interpretation.
- **Factor timing:** Calendar-month factor returns are only approximately aligned with the open-to-open execution returns.
- **Inference:** The test period contains 72 months. HAC and multiple-testing corrections address some inferential issues, but statistical power is limited, and the expanding-window forecast comparison is approximate.
- **Reproducibility:** Yahoo Finance and the historical membership and factor sources may revise past records. Without pinned input snapshots and package versions, exact numerical reproduction is not assured.

The evidence does not establish a reliable predictive or economic edge in the tested design. Nonlinear models do not consistently dominate linear models; the best forecast RMSE does not translate into the best portfolio performance; and transaction costs and systematic factor exposures materially affect the investment interpretation. The negative and inconclusive results are reported rather than optimized away.

The project is intended as a reproducible quantitative research exercise, not a deployable trading system or an investment recommendation.

## Reference

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *The Review of Financial Studies*, 33(5), 2223–2273. [https://doi.org/10.1093/rfs/hhaa009](https://doi.org/10.1093/rfs/hhaa009).
