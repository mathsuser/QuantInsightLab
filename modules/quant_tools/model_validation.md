## 📊 Linear Regression Diagnostic Cheatsheet

This section outlines the standard **diagnostic checks** for validating linear regression assumptions in the context of Fama-French factor regressions. These checks are essential to assess whether the model's outputs (coefficients, R-squared, residuals) are statistically reliable.

---

### **1. Objective**

Confirm the validity of the OLS assumptions:
- Linearity
- Independence of errors
- Homoscedasticity
- Normality of residuals
- No multicollinearity

---

### **2. Diagnostic Checks**

#### **a. Linearity**
- **Visual**: Residuals vs Fitted Plot
- **Goal**: No pattern (cloud shape), centered around zero

#### **b. Independence (No autocorrelation)**
- **Test**: Durbin-Watson statistic (target ~2.0)
- **Visual**: Autocorrelation Function (ACF) of residuals

#### **c. Homoscedasticity (Constant variance)**
- **Tests**:
  - **Breusch-Pagan** (het_breuschpagan)
  - **White** test (het_white)
- **Visual**: Residuals vs Fitted plot — look for constant spread

Assess whether the variance of residuals remains constant across all levels of the independent variables — a key assumption of classical linear regression.

#### 📌 Breusch-Pagan Test (`het_breuschpagan`)
- **Null Hypothesis \( H_0 \)**: Residuals are homoskedastic (constant variance).
- **Alternative Hypothesis \( H_1 \)**: Residuals are heteroskedastic (variance linearly depends on regressors).
- **Interpretation**: A low p-value (typically < 0.05) indicates evidence of heteroskedasticity.

#### 📌 White Test (`het_white`)
- **Null Hypothesis \( H_0 \)**: Residuals are homoskedastic.
- **Alternative Hypothesis \( H_1 \)**: Residuals are heteroskedastic (general form).
- **Interpretation**: Also based on the p-value. Unlike Breusch-Pagan, it does not assume linear dependence and includes quadratic and cross-product terms of regressors, making it more general.

> Both tests are used to validate the constant variance assumption of OLS. A rejection of \( H_0 \) suggests model misspecification or the need for robust standard errors.



#### **d. Normality of Residuals**
- **Visuals**:
  - Histogram of residuals
  - QQ plot
- **Tests**:
  - Jarque-Bera
  - Shapiro-Wilk

#### **e. Multicollinearity**
- **Metric**: Variance Inflation Factor (VIF)
- **Rule of thumb**: VIF > 10 indicates strong collinearity

---

### **3. Suggested Automation**

Wrap the diagnostics in a function `validate_linear_model(asset, train_factors, train_er)` that:
- Fits OLS
- Plots: Residuals vs Fitted, ACF, Histogram, QQ plot
- Computes: Durbin-Watson, Breusch-Pagan, White test, JB and Shapiro tests
- Outputs VIFs

Loop over all assets and save plots to disk or visualize in Colab.

---

### **4. Visualization Outputs**

For each asset-factor model:
- 📈 Residuals vs Fitted (linearity & heteroskedasticity)
- 📉 ACF plot (autocorrelation)
- 📊 Histogram + QQ plot (normality)
- 📋 VIF table (collinearity)

Export:
- All plots to folder `/figures/diagnostics/`
- One summary `.csv` per asset with p-values and VIFs

---


### 5. Additional Linear Model Diagnostics

Beyond classical OLS assumptions, the following diagnostics provide deeper insights into model validity and potential refinements:

#### 📌 1. Correlation Analysis
- **Purpose**: Understand the strength and direction of relationships between the dependent variable and independent variables.
- **Tool**: Pearson correlation matrix or pair plots.
- **Caution**: High correlations among predictors suggest potential multicollinearity, which can inflate standard errors.

#### 📌 2. Adjusted \( R^2 \)
- **Formula**:  
  \[
  R^2_{\text{adj}} = 1 - \left( \frac{(1 - R^2)(n - 1)}{n - p - 1} \right)
  \]
  where \( n \) is the number of observations, \( p \) is the number of predictors.
- **Purpose**: Penalizes the addition of uninformative predictors, providing a more honest measure of fit.
- **Interpretation**: If \( R^2_{\text{adj}} < R^2 \), some predictors may be redundant.

#### 📌 3. Outlier and Influence Analysis
- **Purpose**: Detect influential observations that may disproportionately affect the model.
- **Tools**:
  - **Standardized Residuals**: Large absolute values suggest outliers.
  - **Leverage (Hat Values)**: Measures the influence of predictor values.
  - **Cook’s Distance**: Combines residuals and leverage to identify influential points.
- **Action**: Investigate or exclude if they unduly distort results.

#### 📌 4. Stationarity of Residuals
- **Purpose**: Test whether residuals have constant mean and variance over time — crucial for time series applications.
- **Tool**: Augmented Dickey-Fuller (ADF) test.
- **Interpretation**: A non-stationary residual series suggests model misspecification or omitted variable bias.

#### 📌 5. Seasonality
- **Purpose**: Detect repeating patterns in residuals that are not captured by the model.
- **Tool**: Time series plots, autocorrelation function (ACF), spectral density plots.
- **Action**: Include seasonal dummies or lagged variables to improve model fit.

#### 📌 6. Statistical Significance of Coefficients
- **Purpose**: Determine whether predictors have meaningful contributions.
- **Tool**: t-tests and corresponding p-values from regression summary.
- **Interpretation**:
  - \( p < 0.05 \): Coefficient is statistically significant.
  - High p-values suggest the predictor may be removed or is unstable.


Use these checks to select stable, interpretable models. Validation is essential before trusting model-derived inputs for portfolio construction.
