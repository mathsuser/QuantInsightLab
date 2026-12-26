# Agnostic Priors in Mean-Variance Optimization

## Introduction

In many real-world settings, estimating expected returns is either unreliable or undesirable. Agnostic priors offer a way to construct portfolios using only risk information, based on minimal assumptions about returns.

These methods result in optimizers that are:
- Robust to return estimation errors,
- Mathematically clean,
- Still grounded in modern portfolio theory.

This document summarizes three common agnostic priors, their mathematical implications, and practical limitations.


---

## 1. Overview

In classical mean-variance optimization (MVO), expected returns are notoriously difficult to estimate. Agnostic priors attempt to sidestep this difficulty by introducing simple, neutral assumptions that reduce or eliminate the need for direct expected return estimation. These methods result in optimizers that are:
- Robust to return estimation errors,
- Mathematically clean,
- Still grounded in modern portfolio theory.

This document summarizes three common agnostic priors, their mathematical implications, and practical limitations.

---

## 2. General MVO Formulation

The standard MVO problem maximizes the Sharpe ratio:

\[
\max_{w} \frac{w^T (\mu - r_f \mathbf{1})}{\sqrt{w^T \Sigma w}}
\]

where:
- \( w \): vector of portfolio weights 
- \( \mu \): vector of expected returns
- \( r_f \): risk-free rate
- \( \Sigma \): covariance matrix of asset returns

---

## 3. Case 1: Equal Expected Returns Prior

### Assumption:
- \( \mu_i = \mu \) for all risky assets.
- No information about differences in expected returns.

### Optimization Simplification:

Assuming that the portfolio is fully invested in the risky assets, i.e. \(\sum_i w_i  = 1\), the Sharpe ratio numerator becomes constant:

\[
(\mu - r_f) \cdot \sum_i w_i = (\mu - r_f)
\]

Thus, the problem reduces to:

\[
\min_{w} w^T \Sigma w
\]

### Solution:

Assuming that \( \Sigma \) is positive definite,  the solution is **Global Minimum Variance (GMV)** portfolio, given by:

\[
w^* = \frac{\Sigma^{-1} \mathbf{1}}{\mathbf{1}^T \Sigma^{-1} \mathbf{1}}
\]

### Limitations:
- Ignores any belief about relative return potential across assets.
- Fully driven by covariance structure.
- Can lead to concentrated positions if \( \Sigma \) is poorly estimated.

---

## 4. Case 2: Equal Sharpe Ratio Prior

### Assumption:
- All assets have the same Sharpe ratio:
  
\[
\frac{\mu_i - r_f}{\sigma_i} = SR \quad \forall i
\]

### Optimization Simplification:

Substituting into MVO problem yields:

\[
\max_w \frac{\sum_i w_i \sigma_i}{\sqrt{w^T \Sigma w}}
\]

This is the **Diversification Ratio (DR)**:

\[
DR(w) = \frac{\sum_i w_i \sigma_i}{\sqrt{w^T \Sigma w}}
\]

### Limitations:
- Assumes proportionality between expected returns and volatilities.
- Still fully risk-based, no active views on returns.

---

## 5. Case 3: Equal Treynor Ratio Prior (CAPM structure)

### Assumption:
- All assets have the same Treynor ratio:

\[
\frac{\mu_i - r_f}{\beta_i} = \theta \quad \forall i
\]

- Equivalent to assuming CAPM holds exactly:

\[
\mu_i = r_f + \beta_i (\mu_m - r_f)
\]

### Optimization Simplification:

The MVO problem reduces to:

\[
\max_w \frac{w^T \beta}{\sqrt{w^T \Sigma w}}
\]

This becomes a **Beta-to-Risk Ratio maximization** problem.

### Limitations:
- Assumes CAPM is valid.
- Requires beta estimation.
- Sensitive to market definition.

---

## 6. Summary Table

| Agnostic Prior | Optimization Objective | Inputs Required |
|----------------|------------------------|-------------------|
| Equal Expected Returns | Minimize \( w^T \Sigma w \) (GMV) | Covariance \( \Sigma \) |
| Equal Sharpe Ratios | Maximize Diversification Ratio | Volatilities & \( \Sigma \) |
| Equal Treynor Ratios | Maximize \( \frac{w^T \beta}{\sqrt{w^T \Sigma w}} \) | Betas & \( \Sigma \) |

---

## 7. Key Definitions

### Diversification Ratio (DR)

\[
DR(w) = \frac{\sum_i w_i \sigma_i}{\sqrt{w^T \Sigma w}}
\]

- Measures risk reduction due to diversification.
- DR = 1 if assets are perfectly correlated.

### Treynor Ratio

For asset \( i \):

\[
\text{Treynor}_i = \frac{\mu_i - r_f}{\beta_i}
\]

- Measures excess return per unit of systematic risk.

### Sharpe Ratio

For asset \( i \):

\[
\text{Sharpe}_i = \frac{\mu_i - r_f}{\sigma_i}
\]

- Measures excess return per unit of total risk.

---

## 8. Why Use Agnostic Priors?

- Avoids unstable expected return estimation.
- Produces more robust optimizers.
- Useful when beliefs about returns are weak or unavailable.
- Still fully exploits information in the covariance structure.

---

## 9. Next Steps & Future Enhancements

The list below records the original research plans. The [worked example and current conventions](../../docs/agnostic_portfolios.md) cover the monthly risk-free series, common weight bounds, numerical checks and the historical comparison. Greater stability remains a research question.

- **Support for Time-Varying Risk-Free Rate:**  
  Extend the framework and documentation to handle a time series of risk-free rates, allowing for more realistic excess return and Sharpe/Treynor ratio calculations.

- **Flexible Constraints:**  
  Allow for user-specified constraints such as minimum/maximum weights, sector/region exposures, or short-selling, and document how to implement these in the optimization routines.

- **Robustness Checks & Numerical Stability:**  
  Add checks for positive-definiteness of the covariance matrix, and handle cases where volatilities or betas are zero or missing.

- **Worked Examples:**  
  Provide code snippets and practical examples showing how to use the `AgnosticOptimizer` with real data, including input preparation and interpretation of results.

- **Advanced Risk Models:**  
  Enable the use of shrinkage estimators, factor models, or robust covariance estimators for improved risk estimation.

- **Scenario & Sensitivity Analysis:**  
  Incorporate tools to analyze how changes in estimation window, asset universe, or model assumptions affect portfolio outcomes.

- **References & Further Reading:**  
  Add references to academic papers and practitioner guides for users interested in the theoretical foundations and practical applications of agnostic priors.

---

## Conclusion

Agnostic priors simplify portfolio construction by removing the most error-prone input: expected returns. While they forgo alpha targeting, they produce more stable and interpretable allocations — especially when combined with robust covariance estimators.

These models serve both as:
- **Baselines** for testing enhanced strategies,
- **Fallbacks** when forecasts are too noisy to trust.

📘 In the next sections of this module, we reintroduce expected return modeling using economically grounded **factor models**, starting with [factor_models.md](./factor_models.md).