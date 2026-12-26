# QuantInsightLab

## 📖 Where to start

*Phase 0 · AI-assisted reading and setup notes*

Suppose I had invested a given amount in the S&P 500. How much would I have today? How much of the increase would be explained by dividends? And what would the final amount represent in terms of purchasing power?

These are three different questions. In QuantInsightLab, I explored them as I was learning about returns, portfolio construction and the estimation of risk. The [research map](docs/research/research_index.md) follows each question from the notes to the implementation and the examples.

I started by implementing what I was learning. As the framework grew, I found it easier to study some questions separately. WealthPathAnalyzer, FinDataPipeline and MVO_Covariance_Estimation grew out of this work. I have kept the experiments together here so I can still follow a question from the first price observation to the final portfolio value.

**Q01–Q11 have completed technical closure.** The [verification summary](docs/research/research_index.md#current-verification) records what I checked and the limits of each result. The [questions I would revisit](docs/research/research_index.md#questions-i-would-revisit) explain where I would pick up the research.

### Q04 · How do we get from prices to returns?

*Phase 1 · AI-assisted reading notes*

A share rises from $100 to $110 and pays a $2 dividend. Did we earn 10% or 12%? Start with the [worked example](docs/compute_returns_universal_guide.md), then follow the [acquisition and caching workflow](docs/universal_fetcher_guide.md). The [offline results](docs/research/research_index.md#q04-offline-verification) explain which calculations were checked.

### Q01 and Q03 · What becomes of the income?

*Phase 2 · AI-assisted reading notes*

I buy ten shares and receive $20 in dividends. If I keep the money in cash, how much will I have at the end of the second month? What changes if I buy more shares? Follow the [three wealth paths and the two buy-and-hold engines](docs/bhn_backtest/wealth_and_buy_and_hold.md). Then compare the [offline verification results](docs/research/research_index.md#q01-and-q03-offline-verification) with the historical examples.

### Q02 · Where did the increase in wealth come from?

If I received $20 in dividends, why did I end up with $22 more than the value of my original shares? Follow the [worked calculations](docs/wealth_attribution_and_return_decomposition.md) from the purchase of ten shares to the final wealth in nominal and real terms. Then consider what happens if the share price falls after reinvestment.

### Q05 · What do I pay for a bond between two coupon dates?

Follow the [Treasury example](notebooks/fixed_income/bond_math_tester.ipynb) from the purchase of the bond to its sale or redemption. Then use the [worked examples on duration and convexity](docs/fixed_income.md) to see how much the price changes when the yield increases.

### Q06 · If I target an 8% return, what do I earn?

Use the [mean-variance walkthrough](notebooks/portfolio/MVO_walkthrough.ipynb) to choose an allocation at the end of 2020. Then follow the [two optimisation engines and the buy-and-hold calculation](docs/mean_variance.md) to see what happened to $100 over the next 56 months.

### Q07 · If I split my money equally, do I split the risk equally?

Start with [two stocks and $100](docs/agnostic_portfolios.md). Then compare five allocations in the [S&P 100 study](notebooks/portfolio/MVO_Robust_Part_1.ipynb). What changes when I assume the same expected return, the same Sharpe ratio or the same Treynor ratio for every stock?

### Q08 · How can I judge a covariance estimate if I cannot observe the true covariance?

The [worked example](docs/covariance_estimation.md) starts with two stocks and two trading days. I then compare estimates against realised covariance and examine the volatility of the portfolios they produce.

### Q09 · How much of May’s return can I explain with April’s factor loadings?

The [worked example](docs/factor_return_estimation.md) follows one stock across the calibration date, then compares the energy and technology studies. When would using May’s factors introduce look-ahead bias?

### Q10 · How long should I keep a factor loading?

The [worked guide](docs/rolling_regression.md) follows Apple’s market beta from one month to the next. In a separate XLK experiment I split the data by calendar month and choose a common penalty across stocks.

### Q11 · If I keep the same target weights, why do I still have to trade?

Follow [two stocks over two months](docs/rolling_backtesting.md), then compare four rebalancing frequencies in the [rolling backtest](notebooks/portfolio/Rolling_Backtester.ipynb). I kept the same stocks to obtain long, comparable histories and accepted the resulting survivorship bias.

### Running the examples

With uv installed, run the following commands from the repository root.

```bash
uv sync --locked
uv pip check
uv run --locked python -c "import src.performance.statistics, src.portfolio.mean_var_utils, src.fixed_income.math"
uv run --locked pytest --collect-only -q
```

The first command creates a local `.venv` with Python 3.13, the research dependencies, pytest and a notebook kernel. The first installation may need internet access. With Python and the packages already cached, use `uv sync --locked --offline`.

Select `.venv/bin/python` in your notebook editor. Start by reading the [technical wealth example](notebooks/performance/WealthJourney_2025_technical.ipynb). Check the paths, data sources and operations in each notebook before running cells. Some examples use older imports or write to disk. Only load pickle files from trusted sources.

The last command lists tests without running them. Some tests request live prices. See the [offline test selection](docs/research/research_index.md#offline-test-selection) for the test filter and isolation precautions.

### Contributions

**Repository review.** I retained the original research questions, educational material and roadmap. AI assistance covered the final offline checks and documentation consolidation. The cross-study verification table and future research summary were AI-generated from the individual reviews.

The original project includes the research notes, code, notebooks and historical tests. During Phase 0, AI assistance was used for the uv configuration, two module import corrections, pytest discovery, verification and documentation. The existing tests were retained. No new financial calculations or tests were added in this phase.

**Phase 1 · AI-assisted corrections and AI-generated regression tests.** The original acquisition design, manual Colab cache workflow and financial conventions were retained. AI assistance covered acquisition safeguards, cache and return corrections, historical test repairs, [pipeline regressions](tests/returns_fetcher/test_q04_pipeline.py), [numerical tests](tests/compute_returns_universal/test_q04_conventions.py), verification and the labeled documentation updates.

**Phase 2 · AI-assisted corrections and AI-generated regression tests.** I developed the historical wealth studies, the two backtesting engines and the original educational examples. AI assistance covered corrections to the calculations, alignment, summaries and notebook inputs, updates to existing tests, the [new regression suite](tests/strategy/buy_and_hold/test_phase2_regressions.py), offline verification and the labeled Phase 2 notes.

**Phase 3 · AI-assisted corrections and AI-generated material.** I developed the original three-strategy comparison, decomposition functions, dividend analytics and notebook investigation. AI assistance covered the corrections, notebook and plotting updates, offline verification and research map. The [methodology guide](docs/wealth_attribution_and_return_decomposition.md), [attribution tests](tests/test_q02_attribution.py) and [dividend metric tests](tests/test_q02_dividend_metrics.py) were AI-generated.

**Phase 4 · AI contributions.** I developed the original bond mathematics, risk measures, simulation and notebook examples. AI assistance covered calculation and notebook corrections, verification and reading links. The [fixed-income guide](docs/fixed_income.md) and [Q05 regression suite](tests/test_q05_fixed_income.py) were AI-generated.

**Phase 5 · AI contributions.** I developed the mean-variance notes, both optimisation engines and the ETF study. AI assistance covered solver checks, numerical precision, backtest and scenario corrections, notebook updates, verification and documentation links. The [Q06 methodology guide](docs/mean_variance.md) and [Q06 regression tests](tests/test_q06_portfolio.py) were AI-generated.

**Phase 6 · AI contributions.** I developed the agnostic priors, the AgnosticOptimizer class, the original four tests and the historical study. AI assistance covered numerical safeguards, constraints, beta alignment, notebook updates, verification and documentation links. The [Q07 worked guide](docs/agnostic_portfolios.md) and [33 additional regression cases](tests/estimators/test_q07_regressions.py) were AI-generated.

**Phase 7 · AI contributions.** I developed the original covariance estimators, realised covariance convention and notebook experiments. AI assistance covered numerical corrections, date alignment, notebook updates, verification and reading links. The [Q08 methodology guide](docs/covariance_estimation.md) and [regression suite](tests/estimators/test_q08_covariance.py) were AI-generated.

**Phase 8 · AI contributions.** I developed the original factor studies, regression framework, notebooks and LASSO test. AI assistance covered monthly alignment, calibration boundaries, regression and diagnostic corrections, notebook updates, revised LASSO assertions, verification and reading links. The [Q09 worked guide](docs/factor_return_estimation.md) and [29 additional regression cases](tests/estimators/test_q09_factors.py) were AI-generated.

**Phase 9 · AI contributions.** I developed the S&P 100 notebook, rolling regression, data preparation scripts and global tuning methodology. AI assistance covered snapshot handling, calendar splits, activity screens, shared regression code, calibration checks, the holdout comparison and verification. The [Q10 guide](docs/rolling_regression.md) and [32 regression cases](tests/estimators/test_q10_validation.py) were AI-generated.

**Phase 10 · AI contributions.** I developed the rolling backtester, allocation rules, optimisers and original tests and chose the fixed universe. AI assistance covered timing, weight drift, turnover, risk diagnostics, input checks and verification. The [worked guide](docs/rolling_backtesting.md), [demonstration notebook](notebooks/portfolio/Rolling_Backtester.ipynb) and [43 additional regression cases](tests/portfolio/test_q11_regressions.py) were AI-generated.

---

## Original project description and roadmap

*Historical text preserved below. The development status, setup instructions and plans reflect the original project. For the current environment see [Running the examples](#running-the-examples). Third-party dataset redistribution rights remain unverified.*

**QuantInsightLab** is a modular, research-grade investment analysis engine designed to help retail investors and learners evaluate asset performance, construct robust portfolios, and make better data-informed investment decisions.

This project is not about predicting markets or building trading signals — it is about understanding **what is happening**, **what has worked**, and **how to think clearly** about portfolio choices.

---

## Purpose

QuantInsightLab exists to:

- Backtest and compare simple investment strategies (buy-and-hold, SAA, etc.)
- Analyze historical returns across asset classes (real and nominal)
- Model and decompose portfolio performance (PLA analysis)
- Evaluate fixed income and equity instruments under real-world conditions
- Provide structured, interpretable tools to derive insights related to risk and returns of a strategy. 

---

## Modular Structure

This project is organized into thematic modules:

| Module         | Description |
|----------------|-------------|
| `performance/` | Historical returns, inflation-adjustment, return decomposition |
| `portfolio/`   | Mean-variance optimization, SAA, future: Black-Litterman |
| `fixed_income/`| US Treasury bond valuation, bond index modeling |
| `equities/`    | Fair value models (CAPM, Fama-French) and fundamentals *(in progress)* |
| `strategy/`    | TAA, macro filters, retirement portfolios, stress testing *(in progress)* |

Each module contains:
- ✅ Python scripts (in `src/`)
- ✅ Theory markdowns (in `modules/`)
- ✅ Example notebooks (in `notebooks/`)
- ✅ Visual outputs (in `data/outputs/`)

---

## 🔄 Roadmap (v0.1 – Infrastructure Phase)

The current goal is to build and publish infrastructure for:

- Backtesting simple buy-and-hold strategies
- Comparing strategy outcomes
- Evaluating portfolio-level performance
- Decomposing returns: capital gains, dividends, reinvestment
- Analyzing inflation’s impact on wealth
- Generating allocation suggestions (growth vs. income goals)
- Running scenarios: Monte Carlo simulations, stress PnL
- Standardizing visual output

---

## 🛠 Project Principles

- 🧠 System-level design: each module builds toward a complete decision-support tool
- 📚 Educational and transparent: everything is explained, not hidden
- ⚙️ Reusable: every function and dataset is structured for reapplication
- ⏱ Disciplined: built using fixed execution cycles and review checkpoints

---

## 📖 How to Use (coming in v0.1.1)

For each module:
- Read the `README.md` inside the folder
- Explore example notebooks
- Use documented `.py` scripts in your own analysis

---

## 🪪 License

MIT License © 2025 Fatima Ezzahra Jabiri

---

_This project is under active development. Contributions and collaborations are welcome once the core infrastructure is finalized._
