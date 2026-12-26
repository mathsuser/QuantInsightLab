# QuantInsightLab research map


The same investment can be studied from different angles. We can start with an amount invested and follow its evolution through time. We can also start with several assets and ask how much to allocate to each one. In the second case, we have to decide how to estimate the inputs before interpreting the allocation.

## Current verification

All eleven studies reached technical closure within their individual scopes. The numbers identify questions. For example, I needed Q04 to calculate the returns I used in Q01. The order in which I verified the studies followed those dependencies.

| Study | What did I check? | Where does the conclusion stop? |
|---|---|---|
| Q01 · Historical wealth | Initial wealth, distributions, drawdown and purchasing power | Opening CPI and income coverage affect the first period. |
| Q02 · Wealth attribution | Two decompositions reconcile with ending wealth | Inflation changes the unit of account. Dividend forecasts remain open. |
| Q03 · Buy-and-hold | Both engines agree on common controlled examples | Check metadata for risk-free and inflation fallbacks. Full historical replay remains open. |
| Q04 · Data and returns | Trading dates, cache alignment, missing observations and return conventions | Provider adjustments can differ. A missing payment record cannot establish zero income. |
| Q05 · Fixed income | Bond prices, duration and convexity under the stated conventions | The rate simulation uses illustrative parameters. |
| Q06 · Mean-variance | Two optimisation engines and the ETF backtest | A target return is an input. Solver convergence depends on the problem. |
| Q07 · Agnostic portfolios | Allocation rules, constraints and realised risk contributions | Binding bounds can prevent exact risk parity. |
| Q08 · Covariance | Estimators, rolling windows and losses | A realised matrix is a proxy. A singular reference precludes the standard Stein loss. |
| Q09 · Factor returns | Monthly alignment and explanatory holdout | Realised factors become known after the month. Selecting a model on the holdout uses that evidence. |
| Q10 · Rolling regression | Training boundaries, global tuning and reproduction of saved choices | A globally chosen penalty cannot be treated as a fresh choice at each earlier date. |
| Q11 · Rolling portfolios | Trading dates, weight drift, turnover and wealth | I chose a fixed universe for long histories and accepted survivorship bias. Capitalisation tests use synthetic inputs. |

On 2026-12-26 the [offline selection](#offline-test-selection) ran in a fresh locked uv environment from `c82d107` with Python 3.13.16. All 97 installed packages were compatible. **464 tests passed, zero failed, 16 were deselected and 271 warnings were reported.** The exclusions cover five live-data cases and eleven stored-pickle cases. All 261 code cells in 13 notebooks compiled after IPython transformation. Execution evidence comes from the individual studies below. The final run checked syntax only for notebooks.

I kept the historical datasets for the original exercises. Their provenance and redistribution rights need separate review before publication. The code licence alone cannot establish permission to redistribute third-party data.

## Questions I would revisit

- **Risk estimation.** What can I learn about an estimator if my reference matrix is itself estimated? I would start with normal samples and the Wishart distribution, compare losses and shrinkage rules, then study RiskMetrics EWMA and GARCH.
- **Portfolio construction.** How much of a change in risk contributions comes from the covariance matrix and how much from binding constraints? I would compare robust allocations and constrained risk budgets.
- **Factor models.** Can the factors help me before the month begins? I would separate estimation, model selection and an untouched forecast period, and estimate factor premia using information available at each date.
- **Trading.** How much return remains after turnover costs? I would first keep the universe fixed, then measure separately the effect of historical constituents, delistings, liquidity and execution.
- **Fixed income.** If two bonds have the same duration, will they respond equally to a change in the slope of the curve? I would compare key-rate exposures, immunisation and calibrated rate models.

These are directions for further study. The original roadmap records the ideas I had when I started.

## From prices to wealth

**Q04 · How do we obtain comparable series of returns?** Start with the [acquisition and caching conventions](../universal_fetcher_guide.md) and [worked return example](../compute_returns_universal_guide.md). Read the [fetcher walkthrough](../universal_fetcher_walkthrough.md), then follow [acquisition](../../scripts/fetch_returns.py), [standardization](../../src/shared/standardize_data.py) and [return calculation](../../src/performance/compute_returns_universal.py). Check dates, missing prices and dividend treatment before combining series. The [Colab experiment](../../tools/ticker_extraction_colab/colab_universal_fetcher_test.ipynb) installs packages, downloads data and can delete a cache.

**Q01 · What would an initial investment be worth?** In the [technical example](../../notebooks/performance/WealthJourney_2025_technical.ipynb), follow the [asset returns](../../src/performance/returns.py) through the [backtest](../../src/performance/backtest.py) and [performance measures](../../src/performance/statistics.py). Change the starting date or holding period in the [interactive example](../../notebooks/performance/Wealth_Journey_2025_Interactive.ipynb). These examples also have their own [historical data preparation](../../scripts/prepare_core_assets.py).

**Q02 · Where did the increase in wealth come from?** Start with the [worked attribution examples](../wealth_attribution_and_return_decomposition.md). Revisit the Q01 examples alongside [return decomposition](../../src/performance/decompose_returns.py) and [dividend metrics](../../src/performance/dividend_metrics.py). Separate the price change, income and the effect of reinvesting that income. Then ask how inflation changes the interpretation of the final amount.

**Q03 · What happens if we buy several assets and hold them?** Compare the [multi-asset example](../../notebooks/performance/Wealth_Journey_2025_multi_interactive.ipynb) with the [frequency-flexible engine](../../src/strategy/buy_and_hold/static_buy_and_hold.py) and the [monthly engine](../../src/strategy/buy_and_hold/buy_and_hold.py). Q01 and Q03 share return and performance conventions. Look at how the portfolio weights evolve as asset values change.

## Fixed income

**Q05 · How do cash flows and yields determine the value of a bond?** Read the [fixed-income notes](../../modules/fixed_income/README.md), [bond inputs](../../src/fixed_income/structs.py) and [calculations](../../src/fixed_income/math.py) alongside the [worked examples](../../notebooks/fixed_income/bond_math_tester.ipynb). Pricing and interest rate sensitivity can be studied independently of the portfolio workflows. See the [pricing conventions and sensitivity examples](../fixed_income.md). All 23 code cells ran offline and the saved text outputs matched. All 31 [Q05 tests](../../tests/test_q05_fixed_income.py) passed.

## From inputs to portfolio weights

**Q06 · What trade-off between expected return and risk is available?** Follow the [mean-variance notes](../../modules/portfolio/mean_var_core.md), [walkthrough](../../notebooks/portfolio/MVO_walkthrough.ipynb) and [optimization routines](../../src/portfolio/mean_var_utils.py). Compare the [two engines and the investment results](../mean_variance.md) using the same expected returns and covariance matrix.

**Q07 · How can we allocate without specifying expected returns?** Compare the objectives in [Robust MVO, Part 1](../../notebooks/portfolio/MVO_Robust_Part_1.ipynb) with the [optimizer](../../src/estimators/AgnosticOptimizer.py). The [worked comparison](../agnostic_portfolios.md) explains which rules need market betas and how risk contributions change after purchase.

**Q08 · How sensitive are the results to the covariance estimator?** Continue with [Part 2](../../notebooks/portfolio/MVO_Robust_Part_2.ipynb), the [covariance experiment](../../notebooks/portfolio/covariance_estimator.ipynb) and [estimators](../../src/estimators/CovarianceEstimator.py). Distinguish comparing matrices from comparing the Q06 or Q07 portfolios built with them. The [worked guide](../covariance_estimation.md) explains the rank limitation. Acquisition, recalibration and directory cleanup examples are preserved as non-executing Markdown.

**Q09 · How much of an asset’s return can factors explain?** Compare the [energy stocks example](../../notebooks/equities/fama_french_energy_stocks.ipynb) and [factor return example](../../notebooks/portfolio/returns_factor_estimator.ipynb) with the [regression models](../../src/estimators/returns_estimators/Regression_models.py). The [worked guide](../factor_return_estimation.md) follows the monthly alignment of returns and factors from Q04 and explains what information is available during calibration and evaluation.

**Q10 · Does a fitted model hold up on later observations?** Read the [S&P 100 example](../../notebooks/portfolio/SP100_Regression.ipynb) with the [data split](../../scripts/MVO/data_split.py) and [parameter selection](../../scripts/MVO/hyperparameter_tuning_regression.py). The [worked guide](../rolling_regression.md) separates the S&P 100 explanatory holdout from the XLK penalty search and traces the timing of each observation.

**Q11 · How would a portfolio have evolved if the weights were recalculated over time?** Trace a rebalance through the [rolling backtester](../../src/portfolio/RollingBacktester.py), [weighting schemes](../../src/portfolio/weights_schemes.py) and [tests](../../tests/portfolio/test_rolling_backtester.py). Depending on the scheme, this brings together returns from Q04, allocation rules from Q06–Q07 and estimates from Q08–Q10. Read the [worked guide](../rolling_backtesting.md) and run the [rolling notebook](../../notebooks/portfolio/Rolling_Backtester.ipynb).

## Related projects

Three studies were developed further as standalone projects. WealthPathAnalyzer grew out of Q01–Q03, FinDataPipeline out of Q04 and MVO_Covariance_Estimation out of Q08. Their implementations have since diverged. In particular, compare the periods used to construct the reference covariance before comparing loss figures. Q05 also shares calculations with BondPricer. The direction of that relationship has not been established.

## Verification history

Each entry records the results available at that phase. Earlier failures were addressed in subsequent studies. The [current verification](#current-verification) gives the final totals. Q05 results appear in the [fixed-income entry](#fixed-income).

## Q11 offline verification

Run the [offline selection](#offline-test-selection) and execute the rolling notebook in order using the project kernel. It reads returns.pkl and fama_french_factors.pkl from the [saved XLK sample](../../data/mvo_data/XLK_monthly_20251029/). All 47 portfolio checks and all nine code cells passed. The full offline selection passed 464 tests with 16 deselected. The monthly sample minimum-variance result agrees with [Q08](../covariance_estimation.md) at $365.76 per $100 through July 2025. Compare frequencies through June 2025 to keep the same end date.

## Q10 offline verification

All [32 Q10 cases](../../tests/estimators/test_q10_validation.py) and all 50 Q08 and Q09 cases passed in a clean Python 3.13.16 environment. The [repository-wide run](#offline-test-selection) recorded 418 passes, 16 exclusions and three known Q11 failures. All 16 S&P 100 code cells reproduced the saved numerical results.

The XLK split kept the same 44 assets across frequencies. Historical and activity-screened calibration selected the archived penalties. Small differences remain in the historical Elastic Net error grid. See the [offline instructions and numerical comparison](../rolling_regression.md) before repeating the experiments.

## Q09 offline verification

The [original LASSO case](../../tests/estimators/test_regressionmodel_lasso.py) with revised statistical assertions and [29 additional cases](../../tests/estimators/test_q09_factors.py) passed in a clean Python 3.13.16 environment. All 20 Q08 cases also passed. The [repository-wide run](#offline-test-selection) recorded 386 passes, 16 exclusions and three known Q11 failures.

Run each notebook in order with the project kernel. XLE uses the monthly total returns in `data/processed/returns/us_equities/XLE/20250923/` and `data/raw/fama_french_5f_monthly.pkl`. XLK uses `returns.pkl` and `fama_french_factors.pkl` in `data/mvo_data/XLK_monthly_20251029/`. The 20 XLE and 34 XLK code cells reproduced the numerical study results offline. The XLE snapshot differs from the one used for the original 17-stock illustration.

## Q08 offline verification

All [20 Q08 tests](../../tests/estimators/test_q08_covariance.py) passed in a clean Python 3.13.16 environment. The [repository-wide run](#offline-test-selection) recorded 357 passes, 16 exclusions and three known Q11 failures. Both notebooks reproduced their saved numerical results offline.

Run each notebook in order with the project kernel and the stored files under `data/mvo_data/`. Part 2 uses the SP100 monthly and daily snapshots dated 20251106 (16 code cells). The XLK experiment uses the monthly and daily snapshots dated 20251029 and `XLK_hyperparams_2000-01-31_2004-12-31.json` (45 code cells).

## Q07 offline verification

The [four original cases](../../tests/estimators/test_agnostic_optimizer.py) and [33 additional cases](../../tests/estimators/test_q07_regressions.py) passed on Python 3.13.16. All 13 code cells in [Part 1](../../notebooks/portfolio/MVO_Robust_Part_1.ipynb) ran offline and reproduced the saved numerical results. The [repository-wide run](#offline-test-selection) recorded 337 passes including Q07, 16 exclusions and three remaining failures in Q11.

## Q06 offline verification

All 34 [Q06 tests](../../tests/test_q06_portfolio.py) passed with Python 3.13.16. The 22 code cells in the [walkthrough](../../notebooks/portfolio/MVO_walkthrough.ipynb) ran offline and reproduced the saved numerical results. The [repository-wide run](#offline-test-selection) recorded 300 passes, including those 34, with 16 exclusions and the same seven failures in Q07 and Q11.

## Q02 offline verification

*Phase 3 · AI-assisted verification record*

The [attribution tests](../../tests/test_q02_attribution.py) and [dividend tests](../../tests/test_q02_dividend_metrics.py) use synthetic inputs. To repeat the targeted checks in an isolated copy with networking disabled and dependencies cached, run the following from the repository root.

```bash
uv sync --locked --offline --python 3.13
uv pip check --offline
uv run --locked --offline pytest -q tests/test_q02_attribution.py tests/test_q02_dividend_metrics.py
```

**39 Q02 cases passed** on Python 3.13.16. The two interfaces agreed in 18 comparisons across equity, cash and Treasury examples, two starting dates and three valuation settings. Hand calculations separately checked amounts and signs. Seven of the 39 cases cover rounding around zero and the preservation of small signed gains.

The earlier Q01, Q03 and Q04 suites recorded 192 passes and six exclusions. The [repository-wide offline run](#offline-test-selection) recorded 235 passes, 16 exclusions and the same seven failures in Q07 and Q11. The counts overlap.

Selected cells in the [technical](../../notebooks/performance/WealthJourney_2025_technical.ipynb) and [interactive](../../notebooks/performance/Wealth_Journey_2025_Interactive.ipynb) notebooks ran with synthetic inputs. These checks do not validate historical datasets or saved results. A separate inflation contribution remains deferred.

## Q01 and Q03 offline verification

*Phase 2 · AI-assisted documentation*

The [worked examples and engine conventions](../bhn_backtest/wealth_and_buy_and_hold.md) cover historical wealth and buy-and-hold portfolios. The three Q01 failures recorded in Phase 0 were resolved. The original tests now check the summary fields and units used by the engines. The [AI-generated regression suite](../../tests/strategy/buy_and_hold/test_phase2_regressions.py) also checks the financial calculations independently.

From a clean copy with networking disabled and the locked dependencies cached, run the following commands.

```bash
uv sync --locked --offline --python 3.13
uv pip check --offline
uv run --locked --offline pytest -q tests/test_statistics.py tests/test_returns.py tests/strategy/buy_and_hold
```

Python 3.13.16 · **111 passed**, including 35 new cases. Q04 separately recorded 81 passes and 6 exclusions. The [repository-wide selection](#offline-test-selection) recorded 196 passes, 16 exclusions and the seven known failures in Q07 and Q11. These counts overlap.

The engines agreed across five synthetic asset tables and three income treatments. All three performance notebooks passed syntax checks and selected cells ran with synthetic inputs. Full historical runs, live acquisition, saved outputs and the separate Q02 attribution study were outside this verification.

## Q04 offline verification

*Phase 1 · AI-assisted verification notes*

The four original Q04 failures in the Phase 0 table below were resolved. The three cache checks now use assertions with temporary data. The [acquisition tests](../../tests/returns_fetcher/test_q04_pipeline.py) and [return benchmarks](../../tests/compute_returns_universal/test_q04_conventions.py) cover both scripts, simulated outages, frequency conversions, missing prices, dividend treatment and synthetic Fama-French dates and units.

From the repository root, after setup, run the same selection in a disposable copy with network access disabled.

```bash
uv run --locked --offline pytest -q --tb=short \
  tests/returns_fetcher tests/universal_yahoo_fetcher tests/compute_returns_universal \
  -k 'not (standardize_real_yahoo_data or standardize_xle or multi_ticker_monthly_returns_real_data or btc_weekly_returns_real_data or btc_legacy_vs_universal_returns)'
```

Python 3.13.16 · **81 passed, 6 deselected, 99 warnings**. The six exclusions are five live acquisition cases and a comparison with stored BTC pickles. The offline suite used synthetic data and mocked responses. It does not establish live provider availability, the completeness of historical caches or the accuracy of saved research datasets. The repository-wide run recorded 158 passes and the same ten outstanding failures in Q01, Q07 and Q11.

## Offline test selection

Phase 0 used a disposable copy of the working tree, a fresh Python 3.13.16 environment and a guard against network calls during testing. Run only in an isolated copy with networking disabled. The filter selects tests and provides no network isolation by itself.

```bash
uv run --locked --offline pytest -q --tb=short \
  -k 'not (standardize_real_yahoo_data or standardize_xle or multi_ticker_monthly_returns_real_data or btc_weekly_returns_real_data or btc_legacy_vs_universal_returns or prepare_core_assets_can_load)'
```

### Historical Phase 0 baseline

Of 141 collected cases, 5 live-data cases and 11 cases loading stored pickles were excluded. Pytest reported **111 passed, 14 failed and 43 warnings**. Three cache checks returned booleans instead of asserting the result. Their reported passes do not establish cache correctness.

| Study | Failures | Observation to investigate |
|---|---:|---|
| Q01 | 3 | Summary output differs from expected statistics labels, including `Volatility (%)`. |
| Q04 | 4 | Missing `data/raw/asset_universe.json` and three mock call signatures. |
| Q07 | 4 | Reported weights summed to 1.0001 against a target of 1. |
| Q11 | 3 | Array-to-scalar conversions raised a TypeError. |

All 253 code cells across 12 notebooks compiled after IPython input transformation. No cells were run. Nine research notebooks load pickles. The saved tables and figures remain historical examples. The environment check does not validate their numerical results.
