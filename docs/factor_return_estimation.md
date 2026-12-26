# Q09 · How much of a stock’s return can I explain?

*AI-generated worked guide based on the author's [factor model notes](../modules/portfolio/factor_models.md), [Fama–French study](../modules/portfolio/fama_french_models.md) and two original notebooks.*

Suppose I have estimated the factor loadings of an energy stock using observations up to the end of April. I leave the coefficients unchanged. At the end of May I have one additional observation. How much of the May return can I explain using the sensitivities I estimated in April?

This is the question I investigate out of sample. To construct a portfolio at the **beginning** of May, I would have to answer a second question. What returns do I expect the factors to earn in May? That part of the original MVO project remains open.

## 1. Which observations belong together?

I use monthly simple returns and estimate

$$
R_{i,t}-R_{f,t}=\alpha_i+\beta_i^\top F_t+\varepsilon_{i,t}.
$$

The three factors are the market excess return, size (SMB) and value (HML). The five-factor specification adds profitability (RMW) and investment (CMA). I subtract the risk-free rate from the stock return once. The market column, `Mkt-RF`, is already in excess of the risk-free rate.

Take a simple example. Let the market loading be 1.2, the intercept zero and the contributions of the remaining factors zero.

| Month | Stock return | Risk-free rate | Market excess return | Stock excess return | Fitted excess return |
|---|---:|---:|---:|---:|---:|
| April | 3.2% | 0.2% | 2% | 3% | 2.4% |
| May | 7.3% | 0.3% | 5% | 7% | 6% |

For May, the fitted excess return is $1.2\times5\%=6\%$. The residual is $7\%-6\%=1\%$. Adding back the risk-free rate gives a fitted total return of 6.3%.

### Where can information from May enter my April regression?

Suppose I move the next stock return up one row before splitting the data. My April observation now reads $7.3\%-0.2\%=7.1\%$ instead of 3%. I have paired May's stock return with April's risk-free rate and factors. More importantly, **May has entered the calibration sample**.

A timestamp and a holding period are two different things. If a file labels the January return 1 January and another labels January's factors 31 January, I can give both rows the same month-end label once I establish that they describe the same month. Moving the values up a row changes the observation itself.

The [monthly alignment helper](../src/estimators/returns_estimators/returns_helpers.py) sorts by economic month and checks for duplicate, missing, unmatched or non-finite observations. Both stored studies use the return ending in the factor month. The earlier energy files are unavailable, so I cannot establish whether their original dating convention required a shift.

## 2. Which stocks could I have selected at the time?

| Study | Calibration | Holdout | Stocks |
|---|---|---|---:|
| [Energy · XLE](../notebooks/equities/fama_french_energy_stocks.ipynb) | January 2005 – April 2024 | May – December 2024 | 16 |
| [Technology · XLK](../notebooks/portfolio/returns_factor_estimator.ipynb) | January 2000 – July 2024 | August 2024 – July 2025 | 44 |

Some histories start with a string of zeros. For these snapshots I use the first nonzero return as a proxy for the start of activity and retain subsequent zeros. A genuine zero return at the beginning could be lost. This convention cannot identify every missing observation.

- **XLE.** I require at least 180 months from first activity through April 2024. A stock with 179 months cannot qualify by adding May. I fit on common active dates. The original saved study used 17 stocks and ended in November. The current study uses the available replacement snapshot.
- **XLK.** I require activity during the first twelve months and fit each stock from its own first active month. The full calibration window contains 295 observations.

These screens use calibration data alone. Both lists of constituents are fixed. I have no reconstruction of which securities belonged to each sector at each historical date, so survivorship bias remains possible.

## 3. What changes when I penalise the coefficients?

For XLE I estimate an intercept by ordinary least squares (OLS). In XLK I impose zero alpha for all four methods. Imposing this restriction cannot tell me whether an unrestricted alpha would have been statistically significant.

Ridge shrinks the loadings towards zero. LASSO can set some of them exactly to zero. Elastic Net combines the two penalties. In the [regression engine](../src/estimators/returns_estimators/Regression_models.py) I keep the same intercept convention during tuning and fitting. Otherwise a comparison with OLS would change two things at once.

I tune on expanding chronological training folds, then refit the selected specification on the calibration sample. I keep its parameters fixed throughout the holdout. The individual HPQ illustration and the bulk study use different penalty grids. Compare results from the same grid.

For the ordinary centred $R^2$ I compare squared residuals with squared deviations from the sample mean. For OLS through the origin, the adjusted statistic uses the uncentred comparison with zero. The classical OLS variance estimate divides the sum of squared residuals by the number of observations less the rank of the design matrix. I leave adjusted $R^2$ and the classical unbiased variance estimate undefined for penalised fits.

## 4. How do I read the holdout results?

Let $y_t$ denote the observed excess return. The fitted value uses the **realised** factors for month $t$ and the coefficients estimated before the holdout.

$$
R^2_{\mathrm{holdout}}=1-
\frac{\sum_t(y_t-\hat y_t)^2}{\sum_t(y_t-\bar y_{\mathrm{holdout}})^2}.
$$

Suppose two observed excess returns are 1% and 3% and both fitted values are 0%. In percentage points the squared errors sum to 10. The holdout mean is 2%, giving a sum of squared deviations of 2. Hence $R^2=1-10/2=-4$. A negative value is possible. The average did better in hindsight. I did not know that average at the beginning of the period. With constant observed returns the denominator is zero and the score is undefined.

I also compare mean absolute error, root mean squared error, directional agreement and bias. The XLK tables use fitted minus actual for bias, the opposite sign to a regression residual. In the May example the bias contribution is −1 percentage point.

### Does adding two factors help the energy stocks?

| Median stock-level R² | Calibration | Eight-month holdout |
|---|---:|---:|
| FF3 | 0.3646 | 0.1478 |
| FF5 | 0.3739 | 0.0877 |

The extra factors improve the median calibration fit. The order reverses over the eight later months. That is a short period from which to draw a general conclusion.

### Does regularisation help every technology stock?

| Twelve-month holdout R² | OLS | Ridge | LASSO | Elastic Net |
|---|---:|---:|---:|---:|
| HPQ | −1.7528 | −1.4111 | −0.8310 | −0.8314 |
| NVDA | 0.2750 | 0.2492 | 0.3190 | 0.3186 |
| Median across 44 stocks | 0.1926 | 0.2105 | 0.2252 | 0.2282 |

For HPQ, LASSO has the highest score and still falls short of the holdout mean. For NVDA, Ridge scores below OLS. The median alone would hide both observations.

Once I use these twelve months to choose a champion for each stock, I have used them for selection. I would need a further untouched period to assess that choice independently (Q10). Using May's realised factors to set weights at the beginning of May would introduce look-ahead bias. Neither notebook trades on these fitted values. Portfolio backtesting belongs to Q11.
