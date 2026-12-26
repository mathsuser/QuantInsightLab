# If I split my money equally, do I split the risk equally?

*AI-generated worked guide to the original [agnostic priors](../modules/portfolio/agnostic_priors.md) and [historical study](../notebooks/portfolio/MVO_Robust_Part_1.ipynb).*

Suppose I invest $50 in stock A and $50 in stock B. Their annual volatilities are 10% and 20%. For simplicity, suppose their returns are uncorrelated.

- A contributes (0.5 × 0.10)² = 0.0025 to portfolio variance.
- B contributes (0.5 × 0.20)² = 0.0100.
- Total variance is 0.0125. A accounts for **20% of the risk** and B for **80%**.

What if I want each stock to account for half the risk? With zero correlation I can equate the two weighted volatilities. Investing two thirds in A and one third in B gives 0.0667 on each side. I have invested twice as much in A to obtain equal risk contributions.

## 1. What am I assuming about returns?

In [classical mean-variance optimisation](mean_variance.md), I estimated the expected return of each asset. Here I ask how much of that information I need to choose the weights. Start with the portfolio Sharpe ratio. Its numerator is the weighted average expected excess return. Its denominator is portfolio volatility.

Assume the weights sum to one and the common return or ratio in each case is positive. A common positive multiplier does not change the portfolio that maximises the ratio.

| What do I assume? | What happens to the numerator? | What do I optimise? |
|---|---|---|
| Equal expected returns | The expected excess return is constant across fully invested portfolios. | Minimise portfolio variance (GMV). |
| Equal Sharpe ratios | Expected excess returns are proportional to individual volatilities. | Maximise weighted average volatility divided by portfolio volatility (diversification ratio). |
| Equal Treynor ratios | Expected excess returns are proportional to market betas. | Maximise portfolio beta divided by portfolio volatility (beta-to-risk ratio). |

The last rule still needs a market proxy. The equal Treynor ratio is the assumption that leads to this objective. The portfolio's own Treynor ratio would have beta in the denominator.

The [AgnosticOptimizer class](../src/estimators/AgnosticOptimizer.py) also implements equal risk contribution (ERC). This is a separate risk-budgeting objective. With correlated assets, I multiply each weight by the covariance of that stock with the portfolio and divide by portfolio variance. The resulting shares sum to one. ERC minimises the sum of squared deviations from 1/N. The fifth allocation, equal weight, simply invests 1/N of the capital in each stock.

## 2. How do I obtain the inputs?

I start with the [November 2025 snapshot](../data/mvo_data/SP100_monthly_20251106/metadata.json). I set OEF aside and retain the stocks with at least one nonzero monthly return in the first twelve months. This leaves 81 stocks. Equal weight is the comparison portfolio.

| Monthly observations | Dates | Use |
|---|---|---|
| 284 | January 2000 through August 2023 | Estimate risk and select the initial weights |
| 24 | September 2023 through August 2025 | Hold the investments and measure performance |

Subtract the monthly RF series in the [factor table](../data/mvo_data/SP100_monthly_20251106/factors.csv) from each stock's [return](../data/mvo_data/SP100_monthly_20251106/returns.csv). I use the sample covariance of these excess returns, dividing by 283. The matrix has rank 81. Individual volatilities are the square roots of its diagonal entries.

For each stock, divide the sample covariance of its excess returns with Mkt-RF by the sample variance of Mkt-RF. This is the slope of a regression with an intercept. Match the observations by date before calculating it. Labelled beta and volatility series follow asset names. For arrays, keep the same asset order throughout.

## 3. What should I check before investing?

The four optimisations use SLSQP with long-only, fully invested weights. Keep full precision for the calculations and round only the displayed results. Check the solver status, bounds and budget. For example, with three stocks capped at 30% each, I can invest at most 90%. The optimiser rejects this allocation problem.

Even feasible bounds can prevent exact risk parity. With three uncorrelated stocks of volatility 10%, 20% and 30%, equal risk gives weights 6/11, 3/11 and 2/11. A 40% cap rules out the first weight. The optimiser retains the bounds and warns when the resulting risk shares miss the equal-share target by more than 0.01 percentage points.

In the historical example, both Q06 engines and Q07 give **10.1395% estimated annual GMV volatility**. Multiplying the monthly covariance by 12 changes the volatility units and leaves the weights effectively unchanged. The diversification ratio is 2.386766. The beta-to-risk ratio is 21.254920 using monthly volatility. For ERC the target is 100/81 = 1.234568% of risk per stock. The observed initial shares range from 1.234549% to 1.234583%.

## 4. What happened to $100?

Estimate risk from excess returns, then compound each initial holding using the stock's actual monthly return. Add the holdings to obtain total wealth. The [static backtester](../src/strategy/buy_and_hold/static_buy_and_hold.py) lets the weights drift. There is no monthly rebalancing. RF is used for performance comparisons.

| Initial allocation | Final value | Realised CAGR | Realised annual volatility |
|---|---:|---:|---:|
| GMV | $141.12 | 18.79% | 10.43% |
| Maximum beta-to-risk | $142.63 | 19.43% | 14.19% |
| Maximum diversification | $143.50 | 19.79% | 10.78% |
| ERC | $137.34 | 17.19% | 11.83% |
| Equal weight | $143.46 | 19.77% | 13.31% |

August 31, 2023 is the opening balance. There are 25 wealth observations and **24 returns**. For GMV, (141.12 / 100)^(12/24) − 1 gives approximately 18.79% a year. Annualised volatility is the sample standard deviation of the 24 monthly portfolio returns multiplied by the square root of 12.

Why did the risk contributions change? At the end of August 2025 I use the final weights and move the 284-month covariance window forward to January 2002 through August 2025. Both the holdings and the estimated covariances have changed. To isolate weight drift alone, I would have to hold the covariance matrix fixed. The final window plays no part in the initial investment decision.

## 5. What can I conclude?

Maximum diversification and equal weight finished four cents apart per $100, with different realised volatilities. One two-year period cannot establish a lasting advantage. The fixed universe does not reconstruct historical index membership. The snapshot includes zero-filled observations for newer listings and an all-zero first month. Subtracting RF gives the same −0.41% excess return for every selected stock in that month. I retained those observations to reproduce the exercise.

The comparison excludes trading costs and taxes. It uses sample covariance throughout. Alternative covariance estimators and rolling allocations are separate studies.

## Repeating the calculations

With the locked packages cached, run from the repository root

```bash
uv sync --locked --offline --python 3.13
uv run --locked --offline pytest -q tests/estimators/test_agnostic_optimizer.py tests/estimators/test_q07_regressions.py
```

Run [Part 1](../notebooks/portfolio/MVO_Robust_Part_1.ipynb) in order with the project kernel. The [original tests](../tests/estimators/test_agnostic_optimizer.py) use four synthetic assets. The [AI-generated regression cases](../tests/estimators/test_q07_regressions.py) add independent optimisation, beta, wealth and risk-share checks.
