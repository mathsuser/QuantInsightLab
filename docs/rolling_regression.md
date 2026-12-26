# Q10 · How long should I keep a factor loading?

*AI-generated worked guide based on the author’s [regression notes](../modules/quant_tools/model_validation.md), [S&P 100 notebook](../notebooks/portfolio/SP100_Regression.ipynb) and XLK calibration scripts.*

Suppose I have estimated the market beta of Apple at the end of August 2024. In September I have one more observation. Should I keep my original estimate or drop an old observation and estimate the regression again?

I investigate this question with the S&P 100 stocks. A separate experiment with XLK asks how to choose one regularisation penalty for a group of stocks. The two studies both use **60 months**, but for different purposes.

## 1. S&P 100 · Which month does a beta belong to?

I regress the monthly excess return of each stock on the five Fama–French factors and Momentum. The market factor is already an excess return. I estimate an intercept.

$$
r_{i,t}=R_{i,t}-R_{f,t}=\alpha_i+\beta_i^\top F_t+\varepsilon_{i,t}.
$$

For each point on the [rolling regression](../src/estimators/returns_estimators/rolling_regression.py) graph, I take the last 60 consecutive monthly observations, fit OLS and label the result with the final month included. The dispersion reported alongside the loadings is the sample standard deviation of the residuals.

I set OEF aside as the benchmark and keep the 81 stocks with activity in the first year. January 2000 contains a zero return for every selected stock. I start each calibration at the first nonzero stock return and retain subsequent zeros. This is a proxy for the beginning of the available history. It can discard a genuine initial zero and cannot reconstruct historical index membership.

For AAPL the first usable observation is February 2000. Through August 2024 I have 295 observations, giving $295-60+1=236$ complete windows. The first ends in January 2005 with a market loading of 1.5056. The last ends in August 2024 with a loading of 1.2177.

### How do I use the August estimate?

Suppose September’s market excess return is 2%. The contribution of the market factor alone would be $1.2177\times2\%=2.4354\%$. I still have to add the intercept and the contributions of the other five factors. I can make this calculation once September’s factors are available.

| Month I want to explain | Frozen calibration for AAPL | Rolling calibration |
|---|---|---|
| September 2024 | Feb 2000 – Aug 2024 | Sep 2019 – Aug 2024 |
| October 2024 | Feb 2000 – Aug 2024 | Oct 2019 – Sep 2024 |
| August 2025 | Feb 2000 – Aug 2024 | Aug 2020 – Jul 2025 |

Both estimates for September exclude the September stock return. The rolling estimate for October can use it. Fitting through September and then counting September as an unseen observation would overstate what I had tested. Using the realised September factors to set weights at the beginning of September would also introduce look-ahead bias.

### Did the shorter history help?

The twelve months from September 2024 through August 2025 were set aside from the initial calibration. I compare the two fitted excess returns using the [Q09 explanatory metrics](factor_return_estimation.md). The centred R² benchmark is each stock’s average excess return over those same twelve months, known in hindsight.

| Sample | Estimate | R² | Monthly MAE | Monthly RMSE |
|---|---|---:|---:|---:|
| AAPL | Frozen | −1.2155 | 7.26% | 8.27% |
| AAPL | Rolling | −0.7229 | 5.56% | 7.29% |
| Median of 81 stocks | Frozen | 0.1269 | 4.99% | 6.01% |
| Median of 81 stocks | Rolling | 0.1096 | 4.76% | 5.89% |

For Apple, the rolling fit reduces the error, yet both R² values are negative. Across the universe, the median RMSE declines slightly. How many stocks actually benefit? Comparing the two errors stock by stock gives **40 out of 81**. Comparing two medians and counting individual improvements answer different questions.

## 2. XLK · What does a split of 60, 12 and 235 mean?

In the [partitioning script](../scripts/MVO/data_split.py) I first divide the monthly history. I then take every daily observation belonging to each group of months, keeping the same 44 stocks in the same order.

| Purpose | Monthly dates | Monthly rows | Daily rows |
|---|---|---:|---:|
| Choose penalties | Jan 2000 – Dec 2004 | 60 | 1,256 |
| Separate validation | Jan – Dec 2005 | 12 | 252 |
| Subsequent portfolio research | Jan 2006 – Jul 2025 | 235 | 4,925 |

The first 60 daily observations end on 28 March 2000. The first 60 monthly observations end on 31 December 2004. Reusing monthly row numbers on daily data would put 14 April 2000 in the subsequent research sample while the monthly calibration was still in progress. The corrected daily sample starts on 3 January 2006.

These are the stored observations. Matching months and factor dates does not independently establish that every exchange trading day is present.

## 3. What makes the penalty global?

I still estimate separate loadings for each stock. What I share across stocks is the choice of penalty within each regression method.

For each candidate I fit on an expanding history and calculate the mean squared error for each stock on the next block of months. I average across eligible stocks within the fold, then give each fold the same weight.

$$
L(\theta)=\frac{1}{K}\sum_{k=1}^K
\frac{1}{N_k}\sum_{i=1}^{N_k}\mathrm{MSE}_{i,k}(\theta).
$$

For example, suppose that the two stock errors in a fold are 0.0004 and 0.0016. The fold contributes 0.0010. If the second fold contributes 0.0006, the two-fold score is 0.0008. I repeat this calculation for each candidate and retain the smallest score.

All these folds are **inside January 2000 to December 2004**. The 2005 validation year and the later investment sample play no part in selecting the penalties.

| Method | Expanding folds | First training block | Months per validation block | Candidates | Selected parameters |
|---|---:|---:|---:|---:|---|
| Ridge | 5 | 10 months | 10 | 50 | α = 0.02442053 |
| LASSO | 5 | 10 months | 10 | 50 | α = 0.00010000 |
| Elastic Net | 15 | 15 months | 3 | 500 | α = 0.00115140, L1 ratio = 0.19888889 |

Here α denotes the penalty parameter in scikit-learn. The regression intercept is estimated separately. LASSO selected the largest candidate tried. A larger search interval might give another result. Since the validation blocks differ, the minimum scores alone cannot rank the three methods fairly.

### Which history did I use?

The [tuning script](../scripts/MVO/hyperparameter_tuning_regression.py) supports two readings of the same experiment.

- **Historical** reproduces the original first-year screen and leading zeros. The first five-fold training block has only ten months, so a twelve-month eligibility screen can use information beyond that block.
- **Active** checks activity within each training fold and starts each stock at its first nonzero return. For example, ON starts in June 2000. In the January–October training block it contributes five months. Short histories can require additional solver iterations.

Both runs selected the archived parameters. In the historical replay, 77 of the 500 Elastic Net scores differed by more than $10^{-10}$, with a maximum absolute difference of $7.16\times10^{-6}$. Tightening the solver tolerance reduced the largest discrepancy in a separate check. The exact historical cause remains uncertain.

### Can I transfer the parameters directly to Q08?

The historical XLK fit includes an intercept and uses the five Fama–French factors **plus RF** to explain excess returns. The S&P 100 notebook adds Momentum instead. The [Q08 covariance study](covariance_estimation.md) uses the five factors with zero intercept for its XLK application. Reproducing the original selection establishes where the stored penalties came from. Their optimality under the Q08 specification remains an open question.

## 4. Repeating the studies offline

Run the S&P 100 notebook in order with the project kernel. It uses the monthly and daily SP100 snapshots dated 20251106. For XLK the paired snapshots dated 20251029 are already available. From the repository root, after the [project setup](../README.md#running-the-examples), run the following commands in a shell.

```bash
out=$(mktemp -d)
uv run --locked --offline python scripts/MVO/data_split.py --universe XLK --snapshot 20251029 --output-dir "$out/splits"
uv run --locked --offline python scripts/MVO/hyperparameter_tuning_regression.py --mode historical --output-dir "$out/historical"
uv run --locked --offline python scripts/MVO/hyperparameter_tuning_regression.py --mode active --output-dir "$out/active"
```

Each command requires a fresh output directory. The tuning runs construct their own partitions in memory from the saved snapshots. The [freezer](../scripts/MVO/data_freezer.py) is a separate step for preparing new snapshots from available local inputs. It is unnecessary for replaying the stored XLK study.
