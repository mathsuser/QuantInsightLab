# What happens between two rebalancing dates?

*AI-generated worked guide based on the author's rolling backtester and portfolio research.*

If I invest equally in two stocks today and do nothing for the next two months, will I still have an equally weighted portfolio?

## From weights to wealth

Suppose I invest $100. Stock A earns 20% in each month and stock B earns nothing.

| Holding | Initially | End of month 1 | End of month 2 |
|---|---:|---:|---:|
| A | $50 | $60 | $72 |
| B | $50 | $50 | $50 |
| Portfolio | $100 | $110 | $122 |

In the second month I earn $12 on $110, or 10.91%. If I apply the original weights to both monthly returns, I obtain 10% twice and end up with $121. Where did the dollar go? To keep the weights equal I would have had to sell $5 of A after the first month. I would then have earned 20% on $55 instead of $60.

For an initial weight $w_i$, let $G_i=\prod_{t=1}^h(1+r_{it})$ be the growth of one dollar in stock $i$ over the holding period. The portfolio return and the weights immediately before the next trade are

$$
R_p=\sum_i w_i G_i-1,\qquad
w_i^-=\frac{w_iG_i}{1+R_p}.
$$

## How much did I trade?

I now have 59.02% in A and 40.98% in B. To restore equal weights, I need $61 in each stock. I sell $11 of A and invest the same $11 in B. Counting both legs would count the same capital twice. For a fully invested portfolio, one-way turnover is

$$
T=\frac12\sum_i |w_i^{\text{target}}-w_i^-|
=\frac{11}{122}=9.02\%.
$$

The two target allocations are identical, yet turnover is positive. Include all names held before or after the trade, assigning zero to absent positions. Moving entirely from A to B gives 100%. The first allocation has no prior portfolio to compare with, so its turnover is missing and excluded from the average.

## When do I estimate and when do I invest?

In the [worked notebook](../notebooks/portfolio/Rolling_Backtester.ipynb), the first estimate uses July 2009 through June 2017. July 2017 is the first month earning a return. With quarterly rebalancing I hold through September and estimate again for October. The July decision cannot use July returns.

Each trade advances by one full holding period (`step_size`). For six months earning 10% a month, two successive quarters turn $100 into $177.16. Compounding four overlapping three-month windows would give $313.84 by counting some months repeatedly. An incomplete final period is left out and recorded in `result.meta["excluded_dates"]`.

The [backtester](../src/portfolio/RollingBacktester.py) can estimate risk from excess returns (`MVO_er`). I pass total returns separately as `investment_returns` to calculate wealth and drift. If omitted, the estimation series also funds the portfolio. With the same sample minimum-variance weights, compounding excess returns gives $304.09 against $365.76 using total returns over the 97 months through July 2025.

An external covariance matrix is keyed by the first holding month. Its optional `as_of` date must be no later than the last training observation. I still have to check the information available when an undated matrix was constructed. Missing entries require explicit permission to fall back to estimation.

## Which rule determines the weights?

The [weighting schemes](../src/portfolio/weights_schemes.py) include equal weights, inverse volatility, inverse variance and beta parity. Beta parity uses positive betas. The [agnostic approach](agnostic_portfolios.md) also allows me to change the risk objective while keeping the investment dates fixed.

I retained capitalisation weighting from an earlier certificate exercise. I use the latest available capitalisations through the training cutoff. For constrained equal weighting, after screening out microcaps, suppose the remaining capitalisation weights are 10% and 90% and I allow twice each weight. The first stock can receive at most 20%. Scaling 20% and 50% back to 100% would give the first stock 28.57%, breaking the limit. Redistributing the balance to the unconstrained stock gives 20% and 80%. These checks use synthetic data. The XLK example supplies no historical capitalisation series.

## What am I comparing?

I wanted long histories for as many constituents as possible and a common set of stocks across experiments. Starting with the 68 columns in the saved XLK sample, I retain the 44 with at least one nonzero return in January–December 2000. I keep the original padding and hold this universe fixed.

This choice introduces **survivorship bias**. Stocks that subsequently disappeared may be missing from the source list. Screening that list using early data cannot recover them. Even if every rebalance uses only prior observations, the universe itself reflects retrospective selection. The results describe this group of stocks. They cannot tell me what an investor following historical XLK membership would have earned.

The [data split](../scripts/MVO/data_split.py) sets aside the first 72 months. The remaining history starts in January 2006. For a fair comparison of frequencies I stop in June 2025, after 96 investment months common to all four schedules.

| Sample minimum-variance portfolio | Final value of $100 |
|---|---:|
| Monthly | $366.21 |
| Quarterly | $361.94 |
| Semiannual | $360.15 |
| Annual | $384.64 |

Only the monthly schedule completes another holding period in July 2025. Including it gives 96 turnover observations averaging 6.60% and annualised volatility of 18.28%. The ranking describes one historical path before costs, taxes and slippage.

## Reading the output

- `returns` gives each completed holding period's return. `monthly_returns` follows the drifting holdings within it. `wealth` starts from one unit of capital.
- `ex_ante_vol` is monthly forecast risk, $\sqrt{w^\top\Sigma w}$. `vol` measures sample dispersion within a holding period and is undefined for one month. `realised_vol` uses the monthly path and annualises by $\sqrt{12}$.
- The effective number of constituents is $1/\sum_i w_i^2$. Replacing weights with relative variance contributions gives the effective number of bets. With zero portfolio variance the contributions are undefined. Negative contributions complicate the interpretation as a count.
