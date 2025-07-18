# Fama-French Factor Modeling for Energy Stocks

## 1. Introduction

This section focuses on the Fama-French factor models, a widely-used family of linear risk factor models that generalize the Capital Asset Pricing Model (CAPM). While the CAPM posits a single source of systematic risk (the market excess return), the Fama-French models extend this framework by incorporating additional empirically-motivated factors that capture **size**, **value**, **profitability**, and **investment effects**.

The Fama-French models serve as both theoretical and empirical tools for explaining asset returns, estimating factor exposures, and improving portfolio construction under the Arbitrage Pricing Theory (APT) framework. They represent a specific instantiation of the more general linear factor model introduced earlier in this module.

In what follows, we apply the Fama-French models to a universe of U.S. energy sector stocks. Our objective is to estimate their factor loadings via regression, interpret the results in light of sector-specific characteristics, and use these estimates to derive forward-looking expected returns and covariances. These inputs will then be used in a mean-variance optimization (MVO) setting to assess the impact of factor-based modeling on portfolio construction.

---

## 2. Theoretical Background

The Fama-French factor models are empirical extensions of the Capital Asset Pricing Model (CAPM), grounded in the Arbitrage Pricing Theory (APT) framework. They aim to explain the cross-section of expected equity returns using multiple systematic risk factors that proxy for broad economic forces. These models are based on both theoretical assumptions and empirical regularities observed in historical data.

### 2.1 Assumptions of the Fama-French Framework

The model is built upon the following assumptions:

1. **Linear factor structure**: Asset returns are linearly related to a set of common risk factors.
2. **No arbitrage**: Asset prices reflect all available information; no riskless profit is possible.
3. **Efficient markets**: Investors act rationally, and prices adjust quickly to new information.
4. **Risk premia**: Only systematic risks (common factors) are priced; idiosyncratic risks are diversified away in large portfolios.
5. **Time-invariant betas**: Factor loadings are assumed constant over the estimation period.
6. **Firms are sorted based on observable characteristics** (e.g., size, value) to construct factors.

These assumptions mirror those in the general linear factor model but are more explicitly tailored to equity markets and cross-sectional return prediction.

### 2.2 Model Specification

#### Fama-French 3-Factor Model (FF3)

\[
R_i - R_f = \alpha_i + \beta_{MKT,i}(R_M - R_f) + \beta_{SMB,i} \cdot SMB + \beta_{HML,i} \cdot HML + \epsilon_i
\]

#### Fama-French 5-Factor Model (FF5)

\[
R_i - R_f = \alpha_i + \beta_{MKT,i}(R_M - R_f) + \beta_{SMB,i} \cdot SMB + \beta_{HML,i} \cdot HML + \beta_{RMW,i} \cdot RMW + \beta_{CMA,i} \cdot CMA + \epsilon_i
\]

Each beta coefficient represents the sensitivity of the asset to a specific factor.

### 2.3 Factor Definitions and Economic Interpretations

- **Market Risk Premium (MKT)**:  
  \[
  R_M - R_f
  \]  
  Captures compensation for bearing systematic market risk (CAPM's single factor).

- **SMB (Small Minus Big)**:  
  Long small-cap stocks, short large-cap stocks.  
  Interprets the size premium — small firms tend to earn higher returns due to higher risk, lower liquidity, or limited coverage.

- **HML (High Minus Low)**:  
  Long high book-to-market (value) stocks, short low B/M (growth) stocks.  
  Captures the value premium — value stocks tend to outperform growth stocks, possibly due to risk, distress, or behavioral mispricing.

- **RMW (Robust Minus Weak)**:  
  Long firms with high profitability, short firms with weak profitability.  
  Firms with robust earnings generate persistently higher returns, suggesting profitability is a priced risk factor.

- **CMA (Conservative Minus Aggressive)**:  
  Long firms with low asset growth, short firms with high growth.  
  Conservative investors in firms that reinvest cautiously are compensated for patience; rapid growth may reflect overinvestment or agency issues.

### 2.4 Scope and Limitations

The Fama-French models are linear asset pricing models specifically constructed for **equity markets**. Their factors are derived from firm characteristics observable in public equity data — such as market capitalization, book-to-market ratios, profitability, and investment intensity — and hence are **not applicable to other asset classes** like:

- Fixed income (bonds)
- Commodities
- Derivatives
- Real estate (REITs may partially fit if treated as equities)

**Key limitations:**
- The models assume constant factor exposures over time.
- They capture average cross-sectional return patterns, not time-series dynamics.
- They do not accommodate nonlinear effects or regime shifts.
- While sector-specific applications (like energy) are valid, the factor relevance and loadings may differ significantly across industries.

In summary, Fama-French factors are valid and effective primarily within **public equity markets**, and any extrapolation beyond that should be treated with caution or replaced with


### 2.5 Factor Construction and Sources

- Factor time series are sourced from [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
- Constructed using CRSP/Compustat data with broad market universes.

---

## 3. Walkthrough: Implementation and Validation

### 3.1 Data Preparation

- **Universe:** U.S. energy sector stocks
- **Returns:** Monthly, excess returns computed over the risk-free rate
- **Factors:** Fama-French 3F and 5F, aligned to asset returns
- **Train/Test Split:** Define calibration and validation periods

### 3.2 Model Fitting

- **Fit FF3 and FF5 models** to each stock using OLS regression:
  - Estimate betas, alpha, residual variance, and in-sample fit (R², MSE)
- **Example code:**
    ```python
    from sklearn.linear_model import LinearRegression
    model = LinearRegression().fit(X_train, y_train)
    betas = model.coef_
    alpha = model.intercept_
    ```

### 3.3 Out-of-Sample Validation

- **Hold-out test set:** Evaluate model stability and robustness
- **Metrics:** Out-of-sample R², MSE, MAE, tracking error
- **Result:**  
  - In-sample fit is strong, but out-of-sample R² is often negative (as expected for these models)
  - FF models are explanatory, not predictive

### 3.4 Model Diagnostics

- **Residual analysis:** Linearity, homoscedasticity, normality, independence, multicollinearity
- **Tools:** Durbin-Watson, Breusch-Pagan, White test, Jarque-Bera, Shapiro-Wilk, VIF, Cook’s distance
- **Interpretation:**  
  - Most assets satisfy model assumptions
  - Diagnostics help ensure robustness for portfolio input generation

### 3.5 Integration with Mean-Variance Optimization (MVO)

- **Inputs for MVO:**
  - **Expected returns:**  
    \( \mu_i = \sum_k \beta_{ik} \lambda_k \), where \( \lambda_k \) is the mean of factor \( k \)
  - **Covariance matrix:**  
    \( \Sigma = B \cdot \Sigma_F \cdot B^\top + D \), where \( B \) is the beta matrix, \( \Sigma_F \) is the factor covariance, and \( D \) is the diagonal matrix of residual variances

- **Suitability:**  
  - FF models provide interpretable, statistically consistent inputs for MVO
  - Outputs should be interpreted as risk premia, not forecasts

---

## 4. Conclusion: Explainability and Suitability for MVO

The Fama-French factor models (FF3 and FF5) provide a transparent, interpretable framework for understanding the drivers of cross-sectional stock returns. Our diagnostic analysis shows:

- **In-sample fit** is generally strong, with statistically significant factor exposures for many assets.
- **Out-of-sample predictive power** is limited, as expected for these models, with negative \( R^2 \) for most assets in the test set.
- **Model assumptions** (linearity, homoscedasticity, normality, independence, and multicollinearity) are largely satisfied for most assets, with diagnostics available for further review.
- **Residual diagnostics** and **influence analysis** help ensure that results are not driven by outliers or model misspecification.

**Interpretability:**  
The model coefficients (betas) have clear economic meaning, representing sensitivities to systematic risk factors. This transparency is a key advantage for risk management and portfolio construction.

**Suitability for MVO:**  
Despite weak time-series prediction, the Fama-French models are well-suited for generating expected returns and covariances for mean-variance optimization. Their explanatory power and statistical consistency make them a robust foundation for portfolio input estimation, provided that diagnostics are regularly checked and model limitations are acknowledged.

> **In summary:**  
> The Fama-French factor models are explainable and appropriate for use in MVO frameworks, as long as their outputs are interpreted as risk premia estimates and not as forecasts of future returns.

---

## References

- Fama, E.F., and French, K.R. (1993). *Common Risk Factors in the Returns on Stocks and Bonds*. Journal of Financial Economics.
- Fama, E.F., and French, K.R. (2015). *A Five-Factor Asset Pricing Model*. Journal of Financial Economics.
- Kenneth French Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html