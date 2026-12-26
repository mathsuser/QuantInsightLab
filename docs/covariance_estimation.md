# Q08 · How do I compare two covariance estimates?

*AI-generated guide to the author's [covariance notes](../modules/portfolio/covariance_estimator.md), [validation proposal](../modules/quant_tools/covariance_estimation_validation.md) and two notebook experiments.*

Suppose I estimate a covariance matrix today and use it to construct a minimum variance portfolio. A month later, I can calculate the return of my portfolio. Can I also observe the covariance matrix I was trying to estimate?

I can observe the daily returns. From these I can construct a **proxy** for the covariance over the month. This lets me ask two separate questions.

1. How close was my estimate to the realised matrix?
2. How volatile was the portfolio I constructed with that estimate?

The first question lets me study the estimator without choosing a portfolio. The second depends on the investment constraints and the weights as well.

## From daily returns to one month

Let $R_m$ contain $n$ daily observations for $N$ stocks. Each row is a return vector $r_t^T$. I subtract each stock's average daily return for that month, calculate the sample covariance and multiply by the number of observations.

$$
Q_m = n S_{daily,m}
= \frac{n}{n-1}\sum_{t=1}^{n}(r_t-\bar r_m)(r_t-\bar r_m)^T.
$$

For 21 observations, I multiply by 21. This puts the estimate on a monthly scale. It assumes daily covariances add over time and ignores serial dependence. The calculation requires at least two observations and finite inputs. It cannot tell me whether a trading day was omitted from the file.

The standalone **MVO_Covariance_Estimation** project uses the uncentred sum of outer products. Expanding the product gives

$$
R_m^T R_m = \frac{n-1}{n}Q_m + n\bar r_m\bar r_m^T.
$$

Even if the mean is zero, the sample denominator matters. Relative to the standalone average in Frobenius norm, the two average proxies differed by 2.32% for SP100 and 4.69% for XLK. I keep the original centred convention here.

## How can 50 singular matrices have a full-rank average?

Take two stocks and only two trading days per month. In January, A earns 1% and then −1%, while B stays flat. In February, the stocks exchange roles. January's sample variance for A is $0.01^2+(-0.01)^2=0.0002$. Multiplying by two gives 0.0004.

| Matrix | Variance A | Variance B | Covariance | Rank |
|---|---:|---:|---:|---:|
| January | 0.0004 | 0 | 0 | 1 |
| February | 0 | 0.0004 | 0 | 1 |
| Equal-weight average | 0.0002 | 0.0002 | 0 | 2 |

Each month has a direction with zero variation. The direction changes. The average of positive semidefinite matrices will be singular only if a nonzero direction has zero variation in **every** month.

Centring makes the rows sum to zero. Hence $\mathrm{rank}(Q_m)\leq\min(N,n-1)$. Omitting centring raises the bound to $\min(N,n)$. Neither convention gives 81 independent directions from 21 days.

| Validation sample | Trading days per month | Monthly ranks | Rank of average | Condition number of average |
|---|---:|---:|---:|---:|
| SP100 | 19–23 | 18–22 | 81/81 | 697.14 |
| XLK | 19–23 | 18–22 | 44/44 | 127.76 |

No diagonal adjustment was needed to obtain these average ranks. Averaging changes the question. An estimate can be close to the average and far from each individual month.

## Which loss can I calculate?

For an estimate $A$ and reference $Q$ in the same stock order, I use the absolute Frobenius distance $\sqrt{\sum_{ij}(A_{ij}-Q_{ij})^2}$. It works for a singular reference. In the example, forecasting the average every month gives zero distance to the average, yet the distance to each month is $0.0002\sqrt{2}$. The standalone study also normalises its distance by the reference norm.

Classical Stein's loss $\mathrm{tr}(Q^{-1}A)-\log\det(Q^{-1}A)-N$ requires both matrices to be positive definite. Every monthly reference here fails that requirement. The averages permit this comparison with a positive definite estimate, but Q08 does not score estimators with Stein's loss. Replacing the inverse with a pseudo-inverse would still leave the log determinant problem.

The [diagnostics](../src/estimators/CovarianceEstimator.py) also help explain a distance.

- Diagonal mean squared error isolates variance errors. The volatility ratio $\sqrt{A_{ii}/Q_{ii}}$ is one for a correct volatility forecast. Its cross-sectional mean and dispersion summarise bias and variation. A zero reference variance leaves the ratio undefined.
- Spearman correlation asks whether I put stocks in the same order by volatility. Equal forecasts from a scaled identity give no ordering and an undefined correlation. This use of rank is different from matrix rank.
- The spectral condition number divides the largest eigenvalue by the smallest for a positive definite matrix. A numerically singular positive semidefinite matrix gives infinity. An indefinite matrix is rejected.

## What did I estimate?

The sample estimator uses $T-1$ for $T$ monthly observations. Constant correlation retains each variance and uses the average pairwise correlation. Scaled identity assigns the average variance to every stock and zero covariance to every pair. Shrinkage combines the sample matrix $S$ and a target $F$ as $(1-\lambda)S+\lambda F$. At $\lambda=1$ I use only the target.

The factor models combine common factor risk with diagonal residual variances. Regressions use aligned dates, no intercept and unrounded coefficients. Residual sample variances use $T-1$. The five-component PCA illustration uses sample component variances and floors residual variances at $10^{-8}$. This floor belongs to the estimator, not the realised matrix.

### 1. [SP100 · Hold the estimate fixed](../notebooks/portfolio/MVO_Robust_Part_2.ipynb)

After removing OEF and applying the first-year activity screen, I retain 81 stocks. I fit on 198 monthly excess returns from January 2000 through June 2016. I use 1,049 daily observations from July 2016 through August 2020 to construct 50 matrices and give each month equal weight. A constant daily risk-free rate within a month cancels on centring the raw returns. The last 60 months remain reserved.

| Estimate | Distance to the average |
|---|---:|
| Sample | 0.181149 |
| OLS | 0.174125 |
| PCA | 0.183832 |
| Scaled identity | 0.306020 |
| Constant correlation | 0.187319 |
| 20% towards scaled identity | 0.191022 |

The OLS illustration includes Mkt-RF, SMB, HML, RMW, CMA, RF and Momentum. I try four targets and eleven intensities from zero to one in steps of 0.1. The minimum occurs at 100% OLS. I used the same validation period to select it, so this is a tuning result.

### 2. [XLK · Update the estimate each month](../notebooks/portfolio/covariance_estimator.ipynb)

For 44 stocks I keep the penalties calibrated over January 2000 to December 2004. Each month in 2005 I use the preceding 60 monthly excess returns and compare the estimate with that month's realised matrix. The 12 references use 252 daily observations. Their average above illustrates rank only. The separate 120-month factor example is illustrative. Here the regressions use the five factors excluding RF and Momentum.

For the portfolio question I use a separate 96-month trailing window after skipping the first 72 months of history. I match factors by date. From July 2017 through July 2025 inclusive, I form 97 long-only global minimum variance portfolios per strategy. The [original proposal](../modules/quant_tools/covariance_estimation_validation.md) explores unconstrained weights and annual holding periods. This experiment rebalances monthly.

I compound wealth using the month's starting weights and **raw** stock returns. One-way turnover is half the sum of absolute weight changes from the previous portfolio after market movements. Annualised volatility is the sample standard deviation of monthly portfolio returns times $\sqrt{12}$.

| Estimate | Annualised volatility |
|---|---:|
| Sample | 18.28% |
| OLS | 18.73% |
| Ridge | 18.47% |
| Lasso | 18.58% |
| Elastic Net | 18.25% |
| PCA | 18.27% |
| Scaled identity | 21.70% |
| Constant correlation | 18.89% |
| Shrinkage towards constant correlation | 18.42% |

These figures depend on the fixed universes, historical zero filling and the absence of transaction costs. Survivorship can affect the comparison. A small volatility difference in one period cannot establish general superiority.

## What would I investigate next?

How much of the loss comes from noise in the reference itself? I would first study this under normal returns and Wishart sampling, then compare alternative loss functions, shrinkage intensities and time-varying estimates such as RiskMetrics EWMA and GARCH.
