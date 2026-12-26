# Module: Portfolio Construction

## 🎯 Purpose
Introduce foundational and advanced models for building and analyzing multi-asset portfolios — from classical theory to robust, real-world implementations.

## 👥 Audience
Aspiring quants, finance students, and advanced retail investors seeking a principled, transparent approach to portfolio optimization.

## 📚 Contents

### 🟢 Core

- [What happens between two rebalancing dates?](../../docs/rolling_backtesting.md) — follow the holdings from one trade to the next in the [rolling backtest](../../notebooks/portfolio/Rolling_Backtester.ipynb).

- [📘 Classical Mean-Variance Optimization](./mean_var_core.md)  
  The foundational Markowitz framework, including assumptions, math, and implementation for strategic asset allocation.

- [From estimated returns to realised wealth](../../docs/mean_variance.md) — compare the two engines and follow the [nine-ETF walkthrough](../../notebooks/portfolio/MVO_walkthrough.ipynb).

### 🧠 Advanced Framework
- [🧠 Enhanced Mean-Variance Framework](./mean_var_advanced.md)  
  Overview of robust portfolio construction using better inputs, priors, and economic structure.
- [Realised covariance and matrix rank](../../docs/covariance_estimation.md)
  Compare the SP100 matrix experiment with the rolling XLK portfolios.
- [⚖️ Agnostic Priors for Expected Returns](./agnostic_priors.md)  
  Compare the three priors with equal risk and equal capital allocations in the [worked S&P 100 example](../../docs/agnostic_portfolios.md).
- [📊 Factor-Based Return Models](./factor_models.md)  
  Introduction to return forecasting using macro, fundamental, and style factors.
- [🧬 Fama-French Models for Equities](./fama_french_models.md)  
  Detailed construction, intuition, and limitations of Fama-French 3/5/6 factor models.
- [Factor alignment and out-of-sample explanation](../../docs/factor_return_estimation.md)
  Follow one stock across the calibration date and compare the XLE and XLK results.

## 📈 Diagnostics & Implementation
- Portfolio statistics and decomposition (coming soon)
- Shrinkage diagnostics and random matrix theory (coming soon)
- Factor-based performance attribution (planned)

## 🔜 Upcoming
- Black-Litterman model integration
- Dynamic covariance models (e.g., GARCH, DCC)
- Rolling backtests and rebalancing simulations
- Stationarity and regime shift testing
