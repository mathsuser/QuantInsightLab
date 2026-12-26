# If I target an 8% return, what do I earn?

*AI-generated guide to the original [mean-variance study](../modules/portfolio/mean_var_core.md) and [ETF walkthrough](../notebooks/portfolio/MVO_walkthrough.ipynb).*

Suppose I have $100 to invest at the end of December 2020. I would like to earn 8% a year. Which assets should I buy? Once I have bought them, how do I find out what I actually earned?

## 1. What information do I have when I choose the weights?

The [November 2025 snapshot](../data/mvo_data/index_etfs_monthly_20251108/metadata.json) contains 224 monthly observations, from January 2007 to August 2025. The [returns](../data/mvo_data/index_etfs_monthly_20251108/returns.csv) and the RF column of the [factor table](../data/mvo_data/index_etfs_monthly_20251108/factors.csv) are in decimals. I check for activity during the first twelve months. All nine ETFs remain in the study.

| Question | Monthly returns used | Observations |
|---|---|---:|
| Which weights would I choose? | December 2007 through December 2020 | 157 |
| How would those holdings perform? | January 2021 through August 2025 | 56 |

The earlier experiment estimated weights through December 2022. That included 24 months of the investment period. Moving the estimation cutoff back to December 2020 keeps the investment dates unchanged and removes that overlap.

I multiply the sample arithmetic mean and sample covariance matrix of monthly returns by 12. Annual volatility is the square root of annual variance. For optimisation I multiply the average monthly RF by 12. For realised performance I use the RF observation corresponding to each month.

## 2. Why do I have two optimisation engines?

The [original functions](../src/portfolio/mean_var_utils.py) follow the steps in the notebook. The [generalised engine](../src/portfolio/MVO.py) separates each objective from the constraints and solver. Both use SLSQP. Here I invest the entire amount, without short selling. I keep the asset order identical in the return vector and on both axes of the covariance matrix.

| Calculation | Original functions | Generalised engine |
|---|---|---|
| Minimum risk for a given expected return | Minimise volatility | Minimise variance |
| Global minimum variance (GMV) | Maximise inverse volatility | Minimise variance directly |
| Maximum Sharpe ratio (MSR) | Maximise excess return per unit of volatility | Same objective through the dispatcher |
| Equal risk contribution (ERC) | Outside this engine | Minimise the dispersion of asset contributions to variance |

For positive volatility, the portfolio with the lowest volatility also has the lowest variance and the highest inverse volatility. Why check both? The solver works with numerical changes in the objective. Squaring a small number changes the scale of those changes. The routines use tighter stopping tolerances and rescale selected objectives by constants. They check solver success, full investment, bounds and any required return before accepting the weights.

For example, with the November 2014 to December 2024 sample, both engines give **4.6658%** annual GMV volatility. With the December 2007 to December 2020 sample, both give **3.6262%**.

For MSR, use `msr` with expected asset returns, their covariance and a constant risk-free rate. With `msr_timevarying_rf`, first subtract each month's RF from that month's asset returns and estimate the mean and covariance of the resulting excess returns. Do not subtract RF a second time.

For ERC, divide each asset's contribution to variance by total portfolio variance. With nine assets, the target is 1/9, about 11.11% of risk per asset. Equal weights give each asset 11.11% of capital. These are different questions. The walkthrough uses equal weights as its benchmark. ERC is checked separately.

## 3. Which part of the curve is efficient?

For each target, `optimal_weights` finds the least volatile portfolio that achieves it. The grid covers the full minimum-variance boundary. Below the GMV expected return, I could choose GMV and obtain a higher expected return with no more risk. The efficient branch therefore starts at GMV and extends towards higher returns. The plot distinguishes the lower branch and draws the capital market line segment from the risk-free rate to the maximum Sharpe portfolio.

In the December 2020 calibration, the 8% target gives approximately **$55.51 in SPY and $44.49 in IEF** for every $100. Estimated annual volatility is 8.35%. These amounts are rounded for illustration. The backtest uses the full weights.

## 4. If I buy once, what happens to my weights?

Suppose I split $100 equally between A and B. In the first month A doubles and B stays flat. I now have $100 in A and $50 in B. In the second month B doubles and A stays flat.

- If I leave the holdings alone, I finish with $100 in each asset, or **$200**.
- If I reset the weights to 50% each after month one, I start month two with $75 in each asset and finish with **$225**.

Applying the initial weights to each month's returns would silently implement the second strategy. For buy-and-hold, I compound each asset separately and add the amounts. Each final weight is the asset's final value divided by total wealth.

The walkthrough uses the [Q03 static backtester](../src/strategy/buy_and_hold/static_buy_and_hold.py). It includes an opening wealth observation. The Q06 helper starts with the first month-end value. Compare the 56 common month ends and use 56 monthly returns when annualising.

| Initial allocation | Estimated annual return | Final value of $100 |
|---|---:|---:|
| Minimum volatility at the 8% target | 8.00% | $141.98 |
| Maximum Sharpe | 5.69% | $110.41 |
| Global minimum variance | 3.84% | $99.39 |
| Equal weight | 4.88% | $129.31 |

For the first portfolio, the realised compound annual growth rate is approximately (141.98 / 100)^(12/56) − 1 = **7.80%**. The 8% figure was a constraint on the estimated arithmetic mean. It did not guarantee a compound return.

## 5. How sensitive are the results?

Change the estimation period to November 2014 through December 2024. Then remove GSG while holding those dates fixed. Each scenario recomputes its own weights, expected returns, volatility and Sharpe ratios. Removing GSG changes the equal-weight expected annual return from 4.92% to 5.52% and GMV volatility from 4.67% to 4.90%.

The first comparison changes both the length and the dates of the sample. The second isolates the change in the universe for that sample. Neither scenario supplies weights for the January 2021 investment.

The fixed universe, recorded zero-filling for new listings and historical estimates limit what can be inferred. The exercise assumes no transaction costs, taxes or liquidity constraints. A single investment period cannot establish that one allocation rule will consistently outperform another.

## Repeating the study

From the repository root with the locked dependencies cached, run

```bash
uv sync --locked --offline --python 3.13
uv run --locked --offline pytest -q tests/test_q06_portfolio.py
```

Open the walkthrough with the project's Python kernel and run all cells in order. The [AI-generated tests](../tests/test_q06_portfolio.py) include analytical portfolios, infeasible targets, both engines' 100-point grids, risk contributions, scenario statistics and the Q03 wealth comparison. The original data files remain unchanged.
