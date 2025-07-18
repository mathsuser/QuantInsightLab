# Factor Models in Portfolio Optimization


## From Agnostic Priors to Return Modeling

In the previous sections, we explored how agnostic priors allow us to sidestep unstable return forecasts by focusing solely on risk-based portfolio construction. While this leads to more robust optimizers, it does not answer a fundamental question:

> *What actually drives expected returns?*

This section introduces **factor models** as a principled way to answer that question. Factor models link asset returns to observable or latent sources of systematic risk — such as macroeconomic variables, fundamental characteristics, or statistical patterns. By modeling returns through these factors, we move from neutral, uninformative assumptions to structured, economically interpretable forecasts.

Moreover, factor models form the foundation for improving **both** expected return and covariance estimation. They allow us to reduce dimensionality, increase forecast stability, and integrate prior beliefs — paving the way for robust optimization and forward-looking portfolio construction.

This document lays the theoretical and practical groundwork for integrating factor models into the mean-variance framework. The next step will be to incorporate them into enhanced estimators.

---

## 1. Motivation: From Covariance Instability to Factor Structure

In high-dimensional portfolio optimization problems — where the number of assets is large compared to the length of the available return history — estimating a reliable covariance matrix becomes mathematically and statistically fragile.

This is the **curse of dimensionality**: the sample covariance matrix is a poor estimator when the number of observations is not significantly greater than the number of assets.

🔍 **Random Matrix Theory (RMT)** provides further insight. It suggests that in empirical asset return data:
- A significant portion of the covariance structure is **dominated by noise**.
- The **true information lies in a small number of principal components**.
- Most eigenvalues of the empirical covariance matrix follow the **Marčenko–Pastur distribution**, characteristic of random noise.

These findings motivate **factor models**, which approximate returns and covariances using a low-dimensional latent structure. Instead of modeling each asset's return individually, we model their exposure to a handful of **systematic risk drivers**.

---

## 2. Introduction: From Risk to Factors

In well-functioning capital markets, investors expect to be compensated for bearing risk. While the Capital Asset Pricing Model (CAPM) proposes that market risk alone determines expected returns, this is often too simplistic. Real-world asset returns are influenced by multiple sources of systematic risk: interest rate movements, macroeconomic shifts, industry cycles, and more.

Factor models generalize this by decomposing return variation into components explained by multiple "factors." These can be macroeconomic variables, firm fundamentals, or latent statistical patterns. The core idea behind factor models is that **the expected excess return** of any asset can be expressed as a function of its exposure to a set of systematic risk factors:

\[
E(R_i - R_f) = g(F_1, F_2, \dots, F_K)
\]

Where:
- \( R_i \) is the return of asset \( i \), and \( R_f \) is the risk-free rate
- \( F_k \) are the systematic factors affecting all assets to varying degrees
- \( g(\cdot) \) is an unknown function capturing the asset's dependence on these risk drivers

This expression is agnostic to the specific form of \( g \). It simply asserts that systematic risk — not idiosyncratic fluctuations — drives expected returns.

In practical applications, \( g \) is often assumed to be **linear**, leading to the popular affine specification:

\[
E(R_i - R_f) = \sum_{k=1}^K \beta_{ik} E(F_i - R_f)
\]

Here:
- \( \beta_{ik} \) is the sensitivity (or exposure) of asset \( i \) to factor \( k \)
- \( F_k \) is the factor \( k \)

This linear form underpins models like Arbitrage Pricing Theory (APT).

> 🔎 **Classification of Risk Factors**  
> Risk factors can be broadly divided into two categories:  
> - **Systematic (non-diversifiable) risk factors**: These affect all assets to some degree and cannot be eliminated through diversification. Examples include inflation, interest rates, and broad market risk.  
> - **Unsystematic (diversifiable) risk factors**: These are asset- or firm-specific and can be diversified away in a well-constructed portfolio. Factor models focus only on systematic risk — the portion of return variation that commands a risk premium in equilibrium.

---

## 3. Arbitrage Pricing Theory (APT): The Foundation

### 3.1 APT Assumptions

The Arbitrage Pricing Theory (APT), proposed by Stephen Ross, is a linear asset pricing model grounded in no-arbitrage logic. It is more flexible than CAPM. The core assumptions include:

- **Assumption 1**: Investors are risk-averse and require compensation for systematic risk.  
- **Assumption 2**: Capital markets are frictionless (no transaction costs, taxes, or restrictions).  
- **Assumption 3**: No arbitrage opportunities exist (efficient markets).  
- **Assumption 4**: Asset returns are linearly driven by a finite set of common risk factors.  
- **Assumption 5**: Idiosyncratic (firm-specific) risk is uncorrelated across assets and diversifiable.

Under these assumptions, the excess return of asset \( i \) is described by: 

\[
R_i - R_f = \alpha_i + \sum_{k=1}^K \beta_{ik} F_k + \epsilon_i
\]
When the number of assets \(N\) go to infinity, we obtain in the in the
mean-squared sense: 
\[
E(R_i - R_f) = \sum_{k=1}^K \beta_{ik}(E(F_i - R_f)).
\]



### 3.2 APT vs. CAPM

| Feature                 | CAPM                                | APT                                  |
|------------------------|--------------------------------------|--------------------------------------|
| Model Type             | Equilibrium                          | No-arbitrage                         |
| Number of Factors      | One (market)                         | Many (unspecified)                   |
| Key Assumption         | Market portfolio is mean-variance efficient | Returns driven by multiple common factors |
| Investor Behavior      | Optimizing utility                   | No specific utility form needed      |
| Time Horizon           | One-period                           | One-period (also assumed)            |

---

## 4. Types of Factor Models

### 4.1 Macroeconomic Factor Models
These models use macro indicators as explanatory variables for asset returns. Common factors include:
- Interest rate levels and changes
- Inflation surprises
- Industrial production
- Exchange rates
- GDP growth

Asset returns are regressed on these variables using time-series models. These models often involve subjective selection of macro proxies and can be sensitive to data frequency and lag structure.

### 4.2 Fundamental Factor Models
These models rely on firm-specific characteristics that are persistent and economically interpretable. Examples:
- Size (market capitalization)
- Book-to-market ratio (value)
- Earnings yield
- Leverage
- Momentum

Widely used in equity portfolio management, these models are estimated via cross-sectional regressions and underpin many commercial risk models (e.g., Barra, Axioma).

### 4.3 Statistical Factor Models
When no economic guidance is available, latent factors can be extracted using statistical techniques like:
- Principal Component Analysis (PCA)
- Independent Component Analysis (ICA)
- Maximum likelihood factor analysis

These models prioritize explanatory power and dimensionality reduction over interpretability. They're particularly useful in high-dimensional universes with limited economic labeling.

---

## 5. Mathematical Formulation of the APT Model

The Arbitrage Pricing Theory (APT) posits that excess returns on assets can be decomposed into two components: a systematic (factor-driven) component and an idiosyncratic (asset-specific) component.

\[
R_i - R_f = \alpha_i + \sum_{k=1}^K \beta_{ik} F_k + \epsilon_i
\]

Where:
- \( R_i \): return of asset \( i \)
- \( R_f \): risk-free rate
- \( \alpha_i \): intercept term (assumed to be zero under APT in the absence of arbitrage)
- \( \beta_{ik} \): sensitivity of asset \( i \) to factor \( k \)
- \( F_k \): realization of factor \( k \)
- \( \epsilon_i \): idiosyncratic shock (zero mean, uncorrelated with other assets and with factors)

### 5.1 Covariance Structure of Asset Returns

In the vector form, the asset return vector \( R \in \mathbb{R}^n \) is modeled as:

\[
R = \alpha + B F + \epsilon
\]

Where:
- \( B \in \mathbb{R}^{n \times K} \) is the matrix of factor loadings
\[
B = 
\begin{bmatrix}
\beta_{11} & \beta_{12} & \cdots & \beta_{1K} \\
\beta_{21} & \beta_{22} & \cdots & \beta_{2K} \\
\vdots     & \vdots     & \ddots & \vdots     \\
\beta_{n1} & \beta_{n2} & \cdots & \beta_{nK}
\end{bmatrix}
\]  
- \( F \in \mathbb{R}^K \) is the factor vector  
- \( \epsilon \in \mathbb{R}^n \) is the vector of residuals  
- \( \alpha \in \mathbb{R}^n \) is often assumed to be zero under APT

The expression \(E(F_k) – R_f\) is the excess return of the k-th systematic risk factor over the risk-free rate, and as such it can be thought of as the “price” (or risk premium) for the k-th systematic risk factor.

The **unconditional covariance matrix** of asset returns is:

\[
\Sigma = \text{Cov}(R) = B \cdot \text{Cov}(F) \cdot B^\top + D
\]

Where:
- \( \text{Cov}(F) = \Omega \in \mathbb{R}^{K \times K} \): covariance matrix of the factors
\[
\Omega = 
\begin{bmatrix}
\sigma_{F_1}^2 & \cdots & \text{Cov}(F_1, F_K) \\
\vdots         & \ddots & \vdots               \\
\text{Cov}(F_K, F_1) & \cdots & \sigma_{F_K}^2
\end{bmatrix}
\]  
- \( D = \text{diag}(\sigma_1^2, \ldots, \sigma_n^2) \): diagonal matrix of idiosyncratic variances

This decomposition has two key advantages:
- It isolates **systematic risk** (low-rank structure \( B \Omega B^\top \))
- It ensures **stability and parsimony** in covariance estimation (especially when \( n \gg T \))

### 5.2 Key Assumptions of the APT Framework

The following statistical assumptions are necessary:

1. **Factor Process**:
   \[
   \mathbb{E}[F_k] = \lambda_k, \quad \text{Cov}(F) = \Omega
   \]
   The factor vector \( F \) is assumed to follow a **covariance-stationary** process:
   - Constant mean (possibly zero)
   - Constant variance-covariance matrix \( \Omega \)

2. **Residuals**:
   \[
   \mathbb{E}[\epsilon_i] = 0, \quad \text{Cov}(\epsilon) = D
   \]
   - Residuals are assumed to be **white noise**: zero mean, serially uncorrelated, finite variance
   - \( \mathbb{E}[\epsilon_i \epsilon_j] = 0 \) for \( i \neq j \) (no cross-sectional correlation)
   - \( \mathbb{E}[\epsilon_i F_k] = 0 \) (residuals are uncorrelated with factors)

3. **No Arbitrage Condition** (Ross, 1976):

In large economies (as \( n \to \infty \)), the arbitrage pricing condition implies that:

\[
\lim_{n \to \infty} \frac{1}{n} \sum_{i=1}^n \left[ (R_i - R_f) - \sum_{k=1}^K \beta_{ik}(\(E(F_k) – R_f\)) \right]^2 = 0
\]

This means the pricing error vanishes asymptotically. In other words, the systematic part alone explains expected excess returns as \( n \to \infty \).

---

### 5.3 Conditional vs. Unconditional Moments

Factor models allow us to write:

**Conditional mean**:
\[
\mathbb{E}[R_i \mid F] = \alpha_i + \sum_{k=1}^K \beta_{ik} F_k
\]

**Unconditional mean**:
\[
\mathbb{E}[R_i] = \alpha_i + \sum_{k=1}^K \beta_{ik} \lambda_k
\]

Where \( \lambda_k = \mathbb{E}[F_k] \) is the **factor risk premium**. APT focuses on the unconditional mean, which is required for portfolio optimization.

---

### 5.4 Implications for Estimating \( \mu \) and \( \Sigma \)

To implement factor-based portfolio optimization, we must estimate:

- \( \beta_{ik} \): factor loadings via time-series regression
- \( \lambda_k \): factor risk premia via cross-sectional regression or averaging
- \( \Omega \): factor covariance matrix
- \( \sigma_i^2 \): idiosyncratic variances (diagonal elements of \( D \))

This results in:

- \( \mu = B \cdot \lambda \)
- \( \Sigma = B \cdot \Omega \cdot B^\top + D \)

Estimation techniques include:
- **Multivariate OLS regression** (joint estimation)
- **Time-series regressions** (asset-by-asset)
- **Bayesian shrinkage or robust regressions** (for noisy samples)

These will be explored in the next section on **factor-based estimators**.


## 6. Estimation Techniques *(To Be Completed)*

- Estimating \( \beta \) via rolling regressions  
- Forecasting \( \lambda_k \) via historical premia or views  
- Using factor-based expected returns in MVO  

---

## 7. Link to Fama-French Models

📘 For detailed implementation of the Fama-French equity models, including factor construction and critique, see [fama_french_models.md](./fama_french_models.md).

---

## 8. Next Steps

- **Complete Estimation Techniques Section:**  
  Flesh out Section 6 with detailed methods for:
  - Estimating factor loadings (\( \beta \)) via rolling or expanding window regressions.
  - Forecasting factor risk premia (\( \lambda_k \)) using historical averages, shrinkage, or incorporating investor views.
  - Computing factor-based expected returns and covariances for use in MVO.
  - Compare results with agnostic priors and classical sample mean optimization

- **Add Worked Examples:**  
  Provide code snippets and step-by-step examples showing:
  - How to estimate betas and factor risk premia from real data.
  - How to construct factor-implied mean and covariance matrices.
  - How to use these estimates in portfolio optimization.

- **Interpretation & Practical Guidance:**  
  Add guidance on:
  - Interpreting factor model outputs in the context of portfolio construction.
  - When to use factor models vs. sample mean/covariance or agnostic priors.

- **Numerical Stability & Robustness:**  
  Discuss:
  - Handling multicollinearity, small sample sizes, and noisy estimates.
  - Use of shrinkage, Bayesian, or robust regression techniques.

- **Validation & Backtesting:**  
  Add sections on:
  - Out-of-sample validation of factor models.
  - Backtesting portfolios constructed using factor-based estimates.

- **References & Further Reading:**  
  Include a curated list of academic papers and practitioner guides on factor models, APT, and their application in portfolio optimization.

- **Link to Implementation:**  
  Reference the relevant code modules and notebooks that implement these estimation and optimization steps.

- **Summary Table or Flowchart:**  
  Add a visual summary of the workflow from factor estimation to portfolio construction for clarity.