# QuantInsightLab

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
