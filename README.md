# QuantInsightLab

## 📖 Where to start

*Phase 0 · AI-assisted reading and setup notes*

Suppose I had invested a given amount in the S&P 500. How much would I have today? How much of the increase would be explained by dividends? And what would the final amount represent in terms of purchasing power?

These are three different questions. In QuantInsightLab, I explored them as I was learning about returns, portfolio construction and the estimation of risk. The [research map](docs/research/research_index.md) follows each question from the notes to the implementation and the examples.

The original project description and roadmap below capture what I set out to build. Some ideas remained on the roadmap. Phase 0 verified the shared Python environment and established a baseline for the existing tests. Each study still needs its own review.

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

The last command lists tests without running them. Some tests request live prices. See the [offline test selection](docs/research/research_index.md#offline-test-selection) for the scope and results of the baseline.

### Contributions

The original project includes the research notes, code, notebooks and historical tests. During Phase 0, AI assistance was used for the uv configuration, two module import corrections, pytest discovery, verification and documentation. The existing tests were retained. No new financial calculations or tests were added in this phase.

---

## Original project description and roadmap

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
