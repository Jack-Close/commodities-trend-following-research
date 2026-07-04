# Commodities Trend-Following Research

A systematic trading strategy research project built on 36 years (1990–2026) of daily
returns for 23 commodity futures across Metals, Energy, and Agriculture & Livestock.
The project moves from exploratory data analysis through a rules-based trend-following
strategy, economically-motivated enhancements, and a machine-learning overlay — each
stage evaluated on an out-of-sample test period the design choices never see.

## Approach

**Train / test split:** all design decisions (parameters, thresholds, model selection)
are made using data up to 31 Dec 2019 only. 1 Jan 2020 onward is held out as a genuine
out-of-sample test period and never touched during development.

1. **[Exploratory data analysis](01_exploratory_data_analysis.ipynb)** — data cleaning,
   per-asset and sector summary statistics, correlation structure, and construction of
   an equally-weighted commodity market factor used as the benchmark throughout.
2. **[Momentum strategy](02_momentum_strategy.ipynb)** — an ensemble time-series
   trend-following strategy combining an EWMA crossover (3/6-month) with a 20-day
   Donchian channel breakout, volatility-scaled to a common risk target and rebalanced
   monthly. Evaluated against the market factor via regression, drawdown, and sector
   attribution.
3. **[Strategy enhancements](03_strategy_enhancements.ipynb)** — three sequential,
   economically-motivated improvements: a continuous trend-strength signal in place of
   the binary crossover, an S&P 500 realised-volatility regime filter (Moreira & Muir,
   2017) that de-risks during equity market stress, and a transaction-cost analysis
   under proportional trading costs.
4. **[ML metamodel](04_ml_metamodel.ipynb)** — a walk-forward logistic regression
   overlay that scales portfolio exposure using macro and strategy-state features
   (yield curve slope, equity momentum, FX volatility, signal strength, recent strategy
   returns), trained expanding-window with no look-ahead.

Supporting robustness check: [`rebalancing_sensitivity_analysis.py`](rebalancing_sensitivity_analysis.py)
stress-tests the baseline strategy's rebalancing frequency and turnover-buffer threshold.

## Results

![Cumulative performance](reports/cumulative_performance.png)
![Drawdown](reports/drawdown.png)

## Repository layout

```
01_exploratory_data_analysis.ipynb   Data cleaning, stats, market factor construction
02_momentum_strategy.ipynb           Core EWMA + Donchian trend-following strategy
03_strategy_enhancements.ipynb       Trend strength, vol regime filter, transaction costs
04_ml_metamodel.ipynb                Walk-forward logistic regression exposure overlay
rebalancing_sensitivity_analysis.py  Rebalancing frequency / threshold robustness check
returns_clean.csv                    Cleaned daily log returns (output of notebook 01)
market_factor.csv                    Equally-weighted commodity market factor
sector_map.csv                       Commodity → sector lookup
reports/                             Exported charts and a one-page code summary
```

Raw source data (Bloomberg-sourced commodity and macro spreadsheets) is not included in
this repository due to data licensing, but the cleaned, derived CSVs above are sufficient
to run notebooks 02–04 directly.

## Setup

```
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order (01 → 04); each exports the data the next one needs.

## Key design principles

- **No look-ahead bias**: every signal, feature, and threshold uses only information
  available at the time of the decision it informs.
- **Train-only design**: parameter choices and model selection are validated on the
  training period; the test period is used exclusively for reporting.
- **Interpretability first**: the ML overlay uses a small, interpretable feature set
  and a simple linear model rather than a black-box approach.
