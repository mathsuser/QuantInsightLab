# Mean Variance approach



## Table of Contents
1. [Introduction](#introduction)
2. [Model Assumptions](#model-assumptions)
3. [Optimization Framework](#optimization-framework)
4. [Risk-Free Asset Extension](#introducing-the-risk-free-asset)
5. [Implementation Guide](#model-implementation-guide)
6. [Estimation Issues](#further-discussions)
7. [Diversification](#diversification-benefits-and-breakdown)
8. [Limitations](#limitations-of-the-mean-variance-framework)

## Introduction

The mean-variance framework, introduced by Harry Markowitz in 1952 [^1], laid the mathematical foundation for modern portfolio theory. Despite its simplifying assumptions, it remains a cornerstone for understanding the trade-off between risk and return, and serves as the theoretical basis for many advanced portfolio optimization methods. The framework explains how investors should construct their efficient portfolios (i.e. portfolios that provide the largest possible expected return for given levels of risk) and select the best or optimal portfolio from among all efficient portfolios.

In this framework, the investor's reward is measured by the expected portfolio return and the risk by the variance, or the standard deviation, of the portfolio.

This document outlines the core concepts, assumptions, and mathematical formulation of the mean-variance approach, extending it to include risk-free assets and practical considerations for implementation.

### Basic Definitions

- **Return on an asset:**  
  The return \( R_i \) on an asset \( i \) over a period (e.g., month, year) is typically defined as the percentage change in its value:  
  \[
  R_i = \frac{P_i^{\text{end}} + D_i - P_i^{\text{start}}}{P_i^{\text{start}}}
  \]  
  where \( P_i^{\text{start}} \) and \( P_i^{\text{end}} \) are the asset prices at the start and end of the period, and \( D_i \) is any dividend or cash flow received during that period.

- **Portfolio of assets with weights:**  
  A portfolio is a weighted collection of assets. Let \( w_i \) denote the weight of asset \( i \), defined as:  
  \[
  w_i = \frac{\text{Market Value of asset } i}{\text{Total Market Value of the Portfolio}}.
  \]  
  The portfolio return \( R_p \) is the weighted average of the individual asset returns:  
  \[
  R_p = \sum_{i=1}^n w_i R_i.
  \]

- **Variance of a portfolio:**  
  The portfolio variance \( \sigma_p^2 \) measures the risk of the portfolio and is given by:  
  \[
  \sigma_p^2 = \sum_{i=1}^n \sum_{j=1}^n w_i w_j \sigma_{ij},
  \]  
  where \( \sigma_{ij} = \text{Cov}(R_i, R_j) \) is the covariance between the returns of asset \( i \) and \( j \).

- **Standard deviation of a portfolio:**  
  The standard deviation \( \sigma_p \) is the square root of the portfolio variance:  
  \[
  \sigma_p = \sqrt{\sigma_p^2}.
  \]

- **Covariance matrix:**  
  The covariance matrix \( \Sigma \in \mathbb{R}^{n \times n} \) is a symmetric matrix containing all pairwise covariances \( \sigma_{ij} \) of asset returns.

- **Correlation matrix:**  
  The correlation matrix \( \rho \in \mathbb{R}^{n \times n} \) standardizes the covariance matrix using asset volatilities:  
  \[
  \rho_{ij} = \frac{\sigma_{ij}}{\sigma_i \sigma_j}.
  \]

These definitions form the building blocks of the mean-variance optimization framework. The expected return vector and covariance matrix fully characterize the investment opportunity set under this model.

### Diversification

Investors typically seek to construct a portfolio in such a way to reduce portfolio risk without sacrificing returns. This process is called diversification, and its implementation has been challenging prior to the development of the mean variance framework.

Diversification exploits the fact that not all assets move together. By combining imperfectly correlated assets, overall portfolio risk can be reduced below the weighted average of individual risks.

In particular, two questions must be addressed in order to construct a diversified portfolio:  
(1) How much should be invested in each asset class? For instance, should 40% of the portfolio go to bonds and the remaining 60% to stocks?  
(2) Given the allocation, which specific product within the asset class should the investor select?

A major contribution of the theory of portfolio selection is that using the concepts discussed above, a quantitative measure of the diversification of a portfolio is possible, and it is this measure that can be used to achieve the maximum diversification benefits. In mathematical terms, diversification is captured by the off-diagonal terms of the covariance matrix: the lower the average correlation between assets, the greater the potential for risk reduction.


[^1]: in investment management
   


## Model assumptions

These assumptions, while unrealistic in real markets, allow the portfolio problem to be formulated as a convex optimization problem with an analytical solution. Relaxing them leads to more complex — but often more realistic — models explored in later frameworks.

In order to construct efficient portfolios, the theory makes some basic assumptions about asset selection behavior by the entities. The assumptions are as follows:
- **Assumption 1**: The only two parameters that affect an investor’s decision are the expected return and the variance. (That is, investors make decisions using the twoparameter model formulated by Markowitz.)
- **Assumption 2**: Investors are risk averse. (That is, when faced with two investments with the same expected return but two different risks, investors will prefer the one with the lower risk.)
- **Assumption 3**: All investors seek to achieve the highest expected return at a given level of risk.
- **Assumption 4**: All investors have the same expectations regarding expected return, variance, and covariances for all risky assets. (This is referred to as the homogeneous expectations assumption.)
- **Assumption 5**: All investors have a common one-period investment horizon.


## Model Specification

The goal of the mean variance framework is to construct efficient portfolios from a group of assets. In a portfolio of \( n \) securities, the problem consists of finding the weights vector that minimizes the portfolio risk for a given level of expected return, or maximise the expected return for a given level of risk. Therefore, finding the efficient portfolios reduces to solving a **quadratic optimization problem with linear constraints** and the problem can be formulated in different ways. 


### Optimization Framework
#### Constrained Optimization with Risky Assets Only
Let:
- \( \mathbf{w} \in \mathbb{R}^n \) be the vector of portfolio weights related to \(n\) risky assets,
- \( \boldsymbol{\mu} \in \mathbb{R}^n \) be the vector of expected returns,
- \( \Sigma \in \mathbb{R}^{n \times n} \) be the covariance matrix of asset returns,
- \( \mu_p \in \mathbb{R} \) be the target expected portfolio return.

Then, the **mean-variance optimization problem** can be expressed in three mathematically equivalent — but conceptually distinct — ways. Each formulation highlights a different angle of the risk-return tradeoff.
##### 1. Minimum Variance for a Given Expected Return

\[
\begin{aligned}
\min_{\mathbf{w}} \quad & \mathbf{w}^\top \Sigma \mathbf{w} \\
\text{subject to} \quad & \mathbf{w}^\top \boldsymbol{\mu} = \mu_p \\
                        & \mathbf{w}^\top \mathbf{1} = 1
\end{aligned}
\]

This is the classic Markowitz problem. The goal is to find the portfolio with **minimum risk** that achieves a specified target return \( \mu_p \).
Note that this is a **convex quadratic programming problem**, and under standard assumptions (e.g. \( \Sigma \) is positive definite), it **admits an optimal solution** for each target return. 

---

##### 2. Maximum Return for a Given Level of Risk

\[
\begin{aligned}
\max_{\mathbf{w}} \quad & \mathbf{w}^\top \boldsymbol{\mu} \\
\text{subject to} \quad & \mathbf{w}^\top \Sigma \mathbf{w} = \sigma^2 \\
                        & \mathbf{w}^\top \mathbf{1} = 1
\end{aligned}
\]

Here, we fix the risk level and search for the portfolio that provides the **highest possible return** within that risk budget.

---

##### 3. Maximum Risk-Adjusted Return (Utility Maximization)

\[
\max_{\mathbf{w}} \quad \mathbf{w}^\top \boldsymbol{\mu} - \tau \mathbf{w}^\top \Sigma \mathbf{w} \\
\text{subject to} \quad \mathbf{w}^\top \mathbf{1} = 1
\]

This formulation introduces a **risk aversion parameter** \( \tau \). The objective is to **maximize utility**, defined as expected return minus a penalty for variance. The parameter \( \tau \) tunes how much an investor values return relative to risk:
- High \( \tau \): more risk-averse
- Low \( \tau \): more return-seeking
This formulation is especially useful for numerical implementations, as it transforms the constrained problem into an unconstrained maximization when normalized.

---

##### Summary

- All three formulations describe the same efficient frontier.
- Varying \( \mu_p \), \( \sigma^2 \), or \( \tau \) traces out the full set of optimal portfolios.
- The choice of formulation depends on the investor's objective and constraints.



#### Model Inputs

The model requires only two inputs:

- **Expected return vector** \( \boldsymbol{\mu} \): estimated mean return of each asset.
- **Covariance matrix** \( \Sigma \): estimates the pairwise variances and covariances between asset returns.

> In practice, these inputs are typically estimated from historical return data, though forward-looking estimates can also be used in advanced implementations.

#### Model Outputs

The model produces a family of optimal portfolios known as the **efficient frontier**. These are portfolios that optimally trade off risk and return under different investor objectives.

Depending on the formulation, the model may:
- Minimize portfolio variance for a specified expected return,
- Maximize expected return subject to a risk constraint,
- Or maximize a risk-adjusted utility function for a given risk aversion parameter.

Despite these differences, all three formulations yield points on the same efficient frontier — a smooth, upward-sloping curve in the \( (\sigma_p, \mu_p) \) plane.

Each point corresponds to a unique portfolio that is optimal for some investor preference or constraint. The investor's task is to select one such portfolio according to their risk-return profile.

#### The Optimal Portfolio Choice

Although all portfolios on the efficient frontier are mean-variance optimal, an investor still needs a decision rule to select **one** portfolio.

- **Without a risk-free asset**, the choice depends on the investor’s **risk tolerance** or **utility function**, which is often unknown or hard to estimate.
- **With a risk-free asset**, the **tangency portfolio** (maximum Sharpe ratio) becomes the optimal risky portfolio, and the final allocation depends on the investor's risk aversion (via capital market line).

##### Notable Special Cases:

- **Global Minimum Variance Portfolio (GMVP)**:  
  The portfolio with the lowest possible variance among all combinations of risky assets, regardless of return level. 
  
- **Tangency Portfolio / Max Sharpe Ratio Portfolio**:  
  The unique portfolio on the efficient frontier that maximizes the Sharpe ratio (when a risk-free asset is available). Often used in practice for capital allocation line strategies. The approach to find the tangency portfolio is described below. 

### Introducing the risk-free asset: 

Introducing a **risk-free asset** fundamentally changes the structure of the efficient frontier and simplifies the investor’s decision problem.


### The Optimal Portfolio Choice

Although all portfolios on the efficient frontier are mean-variance optimal, an investor still needs a decision rule to select **one** portfolio.

- **Without a risk-free asset**, the choice depends on the investor’s **risk tolerance** or **utility function**, which is often unknown or hard to estimate.
- **With a risk-free asset**, the **tangency portfolio** (maximum Sharpe ratio) becomes the optimal risky portfolio, and the final allocation depends on the investor's risk aversion (via capital market line).

---

#### Utility Maximization with a Risk-Free Asset

We now extend the mean-variance framework to include a risk-free asset. This fundamentally changes the geometry of the efficient frontier and simplifies the investor's decision problem.

Let:
- $R_f$ be the risk-free rate,  
- $\boldsymbol{\mu} \in \mathbb{R}^n$ the expected return vector of risky assets,  
- $\Sigma \in \mathbb{R}^{n \times n}$ the covariance matrix,  
- $\mathbf{w} \in \mathbb{R}^n$ the weights of risky assets,  
- $w_0 \in \mathbb{R}$ the allocation to the risk-free asset.

The budget constraint becomes:  
$$
w_0 + \mathbf{1}^\top \mathbf{w} = 1
$$

The investor solves the following utility maximization problem:  
$$ 
\max_{w_0, \mathbf{w}} \quad w_0 R_f + \mathbf{w}^\top \boldsymbol{\mu} - \tau \mathbf{w}^\top \Sigma \mathbf{w} \quad \text{subject to} \quad w_0 + \mathbf{1}^\top \mathbf{w} = 1 
$$

Substitute the constraint to eliminate $w_0$:  
$$
= R_f + \mathbf{w}^\top (\boldsymbol{\mu} - R_f \mathbf{1}) - \tau \mathbf{w}^\top \Sigma \mathbf{w}
$$

Take the gradient and set it to zero:  
$$
\boldsymbol{\mu} - R_f \mathbf{1} - 2\tau \Sigma \mathbf{w} = 0 \quad \Rightarrow \quad \mathbf{w}^{(\tau)} = \frac{1}{2\tau} \Sigma^{-1} (\boldsymbol{\mu} - R_f \mathbf{1})
$$

This $\mathbf{w}^{(\tau)}$ does not sum to 1. To interpret it as a proper risky portfolio, define the normalized **tangency portfolio** $\tilde{\mathbf{w}}$ as:  
$$
\tilde{\mathbf{w}} = \frac{\mathbf{w}^{(\tau)}}{\mathbf{1}^\top \mathbf{w}^{(\tau)}} = \frac{\Sigma^{-1} (\boldsymbol{\mu} - R_f \mathbf{1})}{\mathbf{1}^\top \Sigma^{-1} (\boldsymbol{\mu} - R_f \mathbf{1})}
$$

This is independent of $\tau$ and investor preferences. All efficient portfolios can be written as:
$$
\text{Efficient Portfolio} = w_0 \cdot \text{Risk-Free Asset} + (1 - w_0) \cdot \tilde{\mathbf{w}}
$$

This leads to the **one-fund theorem**: once the tangency portfolio is known, all efficient portfolios are convex combinations of it and the risk-free asset.

---

#### Tangency Portfolio via Sharpe Maximization

We can recover the same result by solving a different problem — maximizing the Sharpe ratio:  
$$
\max_{\mathbf{w} \in \mathbb{R}^n, \mathbf{1}^\top \mathbf{w} = 1} \quad \frac{\mathbf{w}^\top (\boldsymbol{\mu} - R_f \mathbf{1})}{\sqrt{\mathbf{w}^\top \Sigma \mathbf{w}}}
$$

We recall that the **Sharpe Ratio** of a portfolio is defined as:

\[
\text{Sharpe Ratio} = \frac{\mu_p - R_f}{\sigma_p}
\]

It measures the **excess return per unit of risk**. The **tangency portfolio** is the unique portfolio of risky assets that **maximizes the Sharpe ratio**.

Although this is a nonlinear fractional program, it can be reformulated using a change of scale since the Sharpe ratio is invariant to the magnitude of portfolio weights. The optimizer therefore lies in the direction of \( \Sigma^{-1} (\mu - R_f \mathbf{1}) \).

This confirms that **mean-variance optimality with a risk-free asset reduces to a single risky portfolio**, independent of the investor's risk aversion $\tau$.

---

#### Capital Market Line Revisited

In contrast to the efficient frontier of risky assets (which is a curve), the CML is a straight line — implying that the addition of a risk-free asset enables linear scaling of risk and return.

Let $\mu_t$, $\sigma_t$ be the expected return and volatility of $\tilde{\mathbf{w}}$. Any portfolio formed by mixing the risk-free asset and the tangency portfolio has:
$$
\mu_p = R_f + (\mu_t - R_f) \cdot \frac{\sigma_p}{\sigma_t}
$$

This is the **Capital Market Line (CML)**. It starts at $(0, R_f)$ and is tangent to the efficient frontier of risky assets at $(\sigma_t, \mu_t)$.

The CML represents the full set of efficient portfolios in the presence of a risk-free asset. Its slope is the **Sharpe ratio** of the tangency portfolio.

In summary: once $\tilde{\mathbf{w}}$ is computed, portfolio choice becomes a capital allocation decision along a straight line — from the risk-free asset to a leveraged position in the tangency portfolio.


#### Optimal Portfolio Allocation

In this setting, **all investors hold the same tangency portfolio of risky assets** (called the **market portfolio** in equilibrium models like CAPM), but combine it with the risk-free asset according to their own **risk tolerance**:

- **Risk-averse investors**: Allocate more to the risk-free asset, less to the tangency portfolio.
- **Risk-tolerant investors**: Allocate more to the tangency portfolio; they may even **lever** it by borrowing at the risk-free rate.


## Model Implementation Guide

This section outlines the high-level steps for implementing the mean-variance optimization framework. For a practical example, see [MVO_walkthrough.ipynb](../../notebooks/portfolio/MVO_walkthrough.ipynb).


**Step 1: Define the Investment Universe**
- Select the set of assets to include in the portfolio (e.g., equities, bonds, commodities, ETFs).
- Exclude assets that do not meet minimum data or liquidity requirements.

**Step 2: Specify the Estimation Window**
- Choose the historical period over which to estimate model inputs (e.g., 5, 10, or 15 years).
- The choice of window affects the stability and relevance of the estimates.

**Step 3: Estimate Model Inputs**
- Estimate the expected return vector for each asset over the chosen window (annualized or per period) using the sample arithmetic mean.
- Estimate the covariance matrix of asset returns over the same window using the sample covariance estimator. 


**Step 4: Formulate the Optimization Problem**
- Decide on the portfolio objective:
    - Global Minimum Variance Portfolio: minimize risk for any return.
    - Efficient Frontier: trace out portfolios with minimum risk for a range of target returns.
    - Tangency Portfolio (Max Sharpe): maximize the Sharpe ratio given a risk-free rate.
- Set any constraints (e.g., weights sum to 1, no shorting, min/max weights).

**Step 5: Solve the Optimization Problem**
- Use a numerical solver (e.g., `scipy.optimize.minimize`) to find the optimal portfolio weights for the chosen objective.
- For each scenario (e.g., different target returns or risk-free rates), record the resulting weights and portfolio metrics.

**Step 6: Analyze and Visualize Results**
- Calculate and report key portfolio statistics: expected return, volatility, Sharpe ratio, and asset weights.
- Plot the efficient frontier, global minimum variance portfolio, tangency portfolio, and capital market line.
- Compare results across different scenarios or estimation windows.

**Step 7: Scenario and Sensitivity Analysis**
- Explore how changes in model inputs (e.g., estimation window, asset universe, risk-free rate) affect optimal portfolios.
- Highlight the sensitivity of the mean-variance solution to small changes in expected returns and covariances.

**Step 8: Backtesting and Out-of-Sample Evaluation **
- Simulate the performance of the optimized portfolios in a subsequent period.
- Compare to benchmark strategies (e.g., equal weight, cap weight, buy-and-hold).

This framework provides a systematic approach to constructing, analyzing, and stress-testing mean-variance optimal portfolios. It is flexible and can be extended to incorporate advanced estimation techniques, constraints, or alternative risk


## Further discussions 

### Inputs estimations
The practical implementation of the mean-variance model is highly sensitive to the quality of its inputs. In real-world settings, neither expected returns nor covariances are known with certainty — they must be estimated from data. Even small errors in return estimates can lead to large swings in the portfolio weights. See Step 6 in [MVO_walkthrough.ipynb](../../notebooks/portfolio/MVO_walkthrough.ipynb)

- **Historical return estimates** suffer from:
    - High variance and low out-of-sample reliability.
    - Sensitivity to the chosen lookback window (e.g., 5-year vs 10-year samples can yield drastically different optimal weights).
    - Structural changes in markets (e.g., regime shifts, crises) that render past data less useful for forecasting.

- **Covariance matrix estimation** is generally more stable but still prone to estimation noise, especially when the number of assets is large relative to the number of observations. Long history of precise data is usually required to produce stable covariance estimations. 


> ℹ️ **Note on estimation conventions**  
>  
> In the basic implementation:  
> - The **sample arithmetic mean** of historical returns is used to estimate expected returns for optimization.  
> - The **sample covariance matrix** of historical returns is used to estimate risk.  
>  
> These inputs are appropriate for **one-period utility-based optimization**, which is based on linear expectations.  
>  
> For **reporting portfolio performance**, especially over multiple periods, we use **annualized geometric returns** (also known as compounded or time-weighted returns).  
>  
> This distinction is essential to avoid confusion between optimization inputs and long-term realized return metrics.


#### Alternatives to Historical Estimation:

- **Factor models**: Estimate returns and covariances based on exposure to systematic risk factors (e.g., market, value, momentum). These models reduce dimensionality and are often more robust in practice.
- **Shrinkage estimators**: Combine historical estimates with a structured target (e.g., identity matrix, constant correlation) to reduce estimation error.
- **Bayesian or Black-Litterman approaches**: Incorporate subjective views or market equilibrium assumptions in a disciplined way.

For a detailed exploration of these techniques and how they improve robustness, see [mean_var_advanced.md](./mean_var_advanced.md)
##### Summary of Key Implications

- The efficient frontier with a risk-free asset is **linear**, not curved.
- The **tangency portfolio** is the **only risky portfolio** investors need to hold.
- Investors differ only in **how much they invest in the tangency portfolio vs the risk-free asset**.
- The slope of the CML equals the **Sharpe ratio of the tangency portfolio**.
- The concept enables a clean separation between:
  - **Portfolio selection** (identifying the tangency portfolio),
  - **Capital allocation** (deciding how much risk to take via leverage or cash).



### Diversification Benefits and Breakdown

- Diversification reduces portfolio variance by combining imperfectly correlated assets, eliminating **idiosyncratic risk**.
- However, **systematic risk** (e.g., equity market crash, macroeconomic shocks) cannot be diversified away.
- During crises, correlations between assets often increase, causing diversification to **fail when needed most**.
- Practical takeaway: Diversification is necessary but not sufficient — stress testing, scenario analysis, and tail risk management are also important.

---

### Limitations of the Mean-Variance Framework

While elegant, the mean-variance model assumes away many real-world complexities. It remains best used as a conceptual benchmark or as a first-pass optimization framework, rather than a prescriptive tool for unconstrained portfolio construction.

Despite its foundational status, the model has several limitations:

1. **Normality assumption**:  
   Returns are assumed to be normally distributed — ignoring skewness, kurtosis, and fat tails present in real markets.

2. **Risk measured only by variance**:  
   Variance penalizes upside and downside volatility equally, which may not align with investor preferences.

3. **Single-period model**:  
   The model does not account for dynamic rebalancing, multi-period horizons, or interim cash flows.

4. **Homogeneous expectations**:  
   All investors are assumed to agree on return and risk estimates, which is unrealistic.

5. **No transaction costs or taxes**:  
   Real-world frictions are ignored, which can severely distort optimal allocations in practice.

### Strategic Role in Portfolio Design

Despite its assumptions, the mean-variance framework continues to play a foundational role in strategic asset allocation, risk budgeting, and as a basis for more advanced techniques like Black-Litterman and robust optimization.

Understanding this model equips investors and analysts with a structured way to think about trade-offs — a skill that remains critical in both theoretical and applied finance.


---

## 🛠 Functions Summary

| Function                  | Purpose                                                |
|---------------------------|--------------------------------------------------------|
| `minimize_vol()`          | Compute weights for minimum volatility at target return|
| `msr()`                   | Compute weights for maximum Sharpe ratio portfolio     |
| `msr_timevarying_rf()`    | MSR with time-varying or excess returns                |
| `gmv()`                   | Global Minimum Volatility portfolio weights            |
| `optimal_weights()`       | Full minimum-variance boundary, including the lower branch                     |
| `apply_mean_var()`        | Apply mean-variance optimization over rolling windows  |
| `plot_ef()`               | Plot efficient frontier and key portfolios             |                           
| `buy_and_hold()`          | Buy-and-hold backtest and performance summary          |
| `calibrate_params()`      | Estimate returns/covariance for a window               |
| `calculate_inputs()`      | Rolling mean-variance input generator                  |
| `extract_expected_returns_df()` | Extract expected returns from rolling inputs     |
| `run_scenarios()`         | Batch scenario backtesting and summary                 |

---

## 🔗 Code Location

- `src/portfolio/mean_var_utils.py`
- (Depends on) `src/portfolio/core.py`, `src/performance/statistics.py`
- [Generalized optimizer](../../src/portfolio/MVO.py) and [worked comparison of both engines](../../docs/mean_variance.md)
