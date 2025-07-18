# Covariance Estimation Techniques in Portfolio Optimization

## 🌍 Overview
Covariance estimation lies at the heart of portfolio optimization. This document provides a structured overview of key estimation techniques — from the classical sample estimator to advanced statistical and factor-based models — and ends with extensions to time-varying volatility frameworks.

---

## 1. Classical Sample Covariance Matrix

Given a matrix of asset returns \( R \in \mathbb{R}^{T \times N} \), the unbiased sample covariance estimator is:

\[
\Sigma = \frac{1}{T - 1}(R - \bar{R})^\top(R - \bar{R})
\]

Where:
- \( R \): return matrix with \( T \) observations and \( N \) assets
- \( \bar{R} \in \mathbb{R}^N \): vector of sample means

**Limitations**:
- Unstable when \( T \ll N \)
- Highly sensitive to outliers
- Does not impose structure

---

## 2. Factor Model Covariance

Assume returns follow a linear factor model:

\[
R_i = \alpha_i + \sum_{k=1}^K \beta_{ik} F_k + \varepsilon_i
\]

With:
- \( \beta_{ik} \): loading of asset \( i \) on factor \( k \)
- \( F_k \): systematic factor returns
- \( \varepsilon_i \): idiosyncratic noise (zero mean, uncorrelated across assets)

Then:

\[
\Sigma = B \Omega B^\top + D
\]

Where:
- \( B \in \mathbb{R}^{N \times K} \): matrix of factor loadings
- \( \Omega \in \mathbb{R}^{K \times K} \): covariance of factor returns
- \( D \in \mathbb{R}^{N \times N} \): diagonal matrix of residual variances

✅ Robust for large \( N \), reduces dimensionality.

---

## 3. PCA-Based Covariance (Statistical Factor Model)

PCA decomposes return variation using orthogonal latent components.

Let \( R \) be demeaned returns. Then:

\[
R = F L^\top + E
\]

- \( F \): principal component scores (\( T \times K \))
- \( L \): loadings matrix (\( N \times K \))

Covariance estimate:

\[
\Sigma = L \, \text{diag}(\text{Var}(F)) \, L^\top + D
\]

With residual variance:

\[
D = \text{diag}(\Sigma_{\text{sample}}) - \text{diag}(L \, \text{diag}(\text{Var}(F)) \, L^\top)
\]

✅ Useful when factors are unknown  
⚠️ Lacks economic interpretation

---

## 4. Constant Correlation Estimator (Elton-Gruber)

Assume constant correlation \( \bar{\rho} \) across all assets.

\[
\bar{\rho} = \frac{2}{N(N-1)} \sum_{i<j} \rho_{ij}
\]

Then covariance:

\[
\Sigma_{ij} =
\begin{cases}
\sigma_i^2 & \text{if } i = j \\
\bar{\rho} \cdot \sigma_i \cdot \sigma_j & \text{if } i \ne j
\end{cases}
\]

✅ Reduces noise  
⚠️ May oversimplify structure

---

## 5. Scaled Identity Covariance

Assume equal variances and no correlation:

\[
\sigma^2 = \frac{1}{N} \sum_i \sigma_i^2, \quad \Sigma = \sigma^2 I_N
\]

✅ Useful as shrinkage target  
⚠️ Discards all structure

---

## 6. Shrinkage Estimator

Blend sample covariance with a structured target:

\[
\Sigma_{\text{shrunk}} = \lambda \Sigma_{\text{target}} + (1 - \lambda) \Sigma_{\text{sample}}
\]

- \( \lambda \in [0,1] \): shrinkage intensity  
- \( \Sigma_{\text{target}} \): identity, constant correlation, factor model...

✅ Improves out-of-sample performance  
⚠️ Requires tuning \( \lambda \)

---

## 7. Time-Varying Covariance Models

Markets exhibit volatility clustering — we need dynamic estimators.

### 7.1 Rolling Window Estimator

\[
\Sigma_t = \frac{1}{W - 1} \sum_{s = t - W + 1}^{t} (R_s - \bar{R})(R_s - \bar{R})^\top
\]

- Window size \( W \)
- Captures local behavior  
⚠️ Sensitive to window length

### 7.2 EWMA (Exponentially Weighted Moving Average)

\[
\Sigma_t = (1 - \lambda) \sum_{s = 1}^{t} \lambda^{t - s} (R_s - \bar{R})(R_s - \bar{R})^\top
\]

- \( \lambda \in (0,1) \): decay factor  
- Higher \( \lambda \): slower decay  
✅ Reacts to recent shocks

### 7.3 GARCH-Type Models

Univariate GARCH(1,1):

\[
\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2
\]

Multivariate extension: **DCC-GARCH** for dynamic correlations.

✅ Captures volatility regimes  
⚠️ Complex to estimate

---

## 8. Summary Table

| Estimator                 | Type         | Pros                              | Cons                            |
|--------------------------|--------------|-----------------------------------|---------------------------------|
| Sample Covariance        | Full         | Simple, unbiased                  | Noisy, unstable when \( T \ll N \) |
| Factor Model             | Structured   | Robust, interpretable             | Requires factor inputs          |
| PCA                      | Statistical  | Dimensionality reduction          | Hard to interpret               |
| Constant Correlation     | Structured   | Shrinks noise                     | Unrealistic assumption          |
| Scaled Identity          | Baseline     | Stable, neutral                   | Ignores all structure           |
| Shrinkage Estimator      | Hybrid       | Robust, flexible                  | Requires tuning                 |
| Rolling Window           | Dynamic      | Local volatility capture          | Sensitive to window             |
| EWMA                     | Dynamic      | Reacts to new data                | Choice of \( \lambda \) critical |
| GARCH / DCC-GARCH        | Dynamic      | Captures regime shifts            | Hard to estimate and validate   |

---

## 📌 Next Steps

- Empirically test these estimators on your asset universe
- Link to [factor_models.md](./factor_models.md) for economic structure
- Integrate results into [mean_var_advanced.md](./mean_var_advanced.md)
- Future module: GARCH backtesting and forecasting

