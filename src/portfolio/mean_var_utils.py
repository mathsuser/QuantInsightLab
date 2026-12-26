"""
mean_var_utils.py


Mean-Variance Optimization module:
- Builds efficient frontier and MSR/GMV portfolios
- Performs backtesting using sliding window strategies
- Contains optimization routines and calibration utilities


Depends on: statistics.py for risk metrics;  core.py for portfolio calculations.

Future roadmap:
- Allow dynamic constraints (e.g., sector, ESG)
- Includes scenario generators for dynamic allocation


Used for: MVO-based backtests, scenario testing, and benchmark portfolio construction.

Author: Fatima-Ezzahra Jabiri
Date: 2025-06-04
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
import src.performance.statistics as stats
import src.portfolio.core as core



# --- Mean Variance Portfolio Optimization ---


def minimize_vol(target_return, er, cov):
    """
    Returns the optimal weights that achieve the target return
    given a set of expected returns and a covariance matrix
    """
    core._check_mvo_inputs(cov, er, target_return)
    if er.min() == er.max():
        return gmv(cov)
    n = er.shape[0]
    init_guess = np.repeat(1/n, n)
    bounds = ((0.0, 1.0),) * n # an N-tuple of 2-tuples!
    # construct the constraints
    weights_sum_to_1 = {'type': 'eq',
                        'fun': lambda weights: np.sum(weights) - 1
    }
    return_is_target = {'type': 'eq',
                        'args': (er,),
                        'fun': lambda weights, er: target_return - core.portfolio_return(weights,er)
    }
    weights = minimize(core.portfolio_vol, init_guess,
                       args=(cov,), method='SLSQP',
                       options={'disp': False, 'ftol': 1e-11, 'maxiter': 1000},
                       constraints=(weights_sum_to_1,return_is_target),
                       bounds=bounds)
    return core._check_solution(weights, bounds, er, target_return)

def msr(riskfree_rate, er, cov):
    """
    Returns the weights of the portfolio that gives you the maximum Sharpe ratio.

    Parameters:
        riskfree_rate (float): Risk-free rate per holding period (e.g., monthly if using monthly returns).
        er (pd.Series or np.ndarray): Expected returns vector per holding period (not annualized).
        cov (pd.DataFrame or np.ndarray): Covariance matrix of returns per holding period.

    Note:
        All inputs (riskfree_rate, er, cov) must be at the same frequency as your holding period (e.g., monthly, yearly).
        For annualized optimization, annualize all inputs before calling this function.

    Returns:
        np.ndarray: Optimal portfolio weights that maximize the Sharpe ratio.
    """
    n = er.shape[0]
    init_guess = np.repeat(1/n, n)
    bounds = ((0.0, 1.0),) * n # an N-tuple of 2-tuples!
    # construct the constraints
    weights_sum_to_1 = {'type': 'eq',
                        'fun': lambda weights: np.sum(weights) - 1
    }
    core._check_mvo_inputs(cov, er, rf=riskfree_rate)
    def neg_sharpe(weights, riskfree_rate, er, cov):
        """
        Returns the negative of the sharpe ratio
        of the given portfolio
        """
        r = core.portfolio_return(weights, er)
        vol = core.portfolio_vol(weights, cov)
        return -(r - riskfree_rate)/vol
    
    weights = minimize(neg_sharpe, init_guess,
                       args=(riskfree_rate, er, cov), method='SLSQP',
                       options={'disp': False, 'ftol': 1e-11, 'maxiter': 1000},
                       constraints=(weights_sum_to_1,),
                       bounds=bounds)
    return core._check_solution(weights, bounds)


# Time varying risk free rate 

def msr_timevarying_rf(er_excess, cov):
    """
    Computes the Maximum Sharpe Ratio (MSR) portfolio weights under long-only constraints,
    using excess returns (i.e., asset returns minus risk-free rate) and the covariance matrix.

    Parameters:
        er_excess (np.ndarray or pd.Series): Vector of expected excess returns for each asset.
        cov (np.ndarray or pd.DataFrame): Covariance matrix of asset excess returns.

    Returns:
        np.ndarray: Optimal portfolio weights (sum to 1, all weights >= 0).

    Notes:
        - This optimizer assumes the risk-free rate may be time-varying and that the input
          expected returns are already excess returns.
        - The optimization is performed under long-only constraints (no short selling).
    """

    core._check_mvo_inputs(cov, er_excess)
    n = er_excess.shape[0]
    init_guess = np.repeat(1/n, n)
    bounds = ((0.0, 1.0),) * n
    weights_sum_to_1 = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    def neg_sharpe(w, er_excess, cov):
        r = core.portfolio_return(w, er_excess)
        vol = core.portfolio_vol(w, cov)
        return -r / vol
    result = minimize(neg_sharpe, init_guess, args=(er_excess, cov), method='SLSQP',
                      options={'ftol': 1e-11, 'maxiter': 1000},
                      constraints=(weights_sum_to_1,), bounds=bounds)
    return core._check_solution(result, bounds)

def gmv(cov):
    """
    Returns the weights of the Global Minimum Volatility portfolio
    given a covariance matrix
    """
    core._check_mvo_inputs(cov)
    n = cov.shape[0]
    # Scale the inverse-volatility objective without changing its maximum.
    return msr(0, np.ones(n), cov / np.max(np.diag(cov)))

def optimal_weights(n_points, er, cov):
    """
    Returns a list of weights that represent a grid of n_points on the full minimum-variance boundary
    """
    target_rs = np.linspace(er.min(), er.max(), n_points)
    weights = [minimize_vol(target_return, er, cov) for target_return in target_rs]
    return weights

def apply_mean_var(rf, inputs_df):
    """
    Returns two DataFrames:
    - stats_df: per-period portfolio metrics
    - weights_df: per-period asset weights
    """
    stats_records = []
    weights_records = []
    period_labels = []

    for _, row in inputs_df.iterrows():
        rets = row['Expected Returns']
        cov = row['Covariance Matrix']
        period_label = f"{row['Start Date']} to {row['End Date']}"
        
        # Optimal weights
        w_msr = pd.Series(msr(rf, rets, cov), index=rets.index)
        weights_records.append(w_msr)
        period_labels.append(period_label)

        # Performance metrics
        r_msr = core.portfolio_return(w_msr, rets)
        vol_msr = core.portfolio_vol(w_msr, cov)
        sharpe_msr = (r_msr - rf) / vol_msr

        stats_records.append({
            "Period": period_label,
            "Portfolio Return": r_msr,
            "Portfolio Volatility": vol_msr,
            "Sharpe Ratio": sharpe_msr
        })

    stats_df = pd.DataFrame(stats_records).set_index("Period")
    weights_df = pd.DataFrame(weights_records, index=period_labels)

    return stats_df, weights_df



### --- Plotting Functions ---

def plot_ef(n_points, er, cov, style='.-', legend=False, show_cml=False, riskfree_rate=0, show_ew=False, show_gmv=False):
    """
    Plots the multi-asset efficient frontier
    """
    weights = optimal_weights(n_points, er, cov)
    rets = [core.portfolio_return(w, er) for w in weights]
    vols = [core.portfolio_vol(w, cov) for w in weights]
    ef = pd.DataFrame({
        "Returns": rets, 
        "Volatility": vols
    })
    # Keep the full boundary and include the exact GMV turning point on both branches.
    minimum = gmv(cov)
    turning = pd.DataFrame({"Returns": [core.portfolio_return(minimum, er)],
                            "Volatility": [core.portfolio_vol(minimum, cov)]})
    threshold = turning.iloc[0]["Returns"]
    upper = pd.concat([turning, ef[ef.Returns > threshold]])
    lower = pd.concat([ef[ef.Returns < threshold], turning])
    ax = upper.plot.line(x="Volatility", y="Returns", style=style, label="Efficient frontier", legend=legend)
    ax.plot(lower.Volatility, lower.Returns, "--", color="grey", label="Inefficient branch")
    if legend:
        ax.legend()
    if show_cml:
        ax.set_xlim(left = 0)
        # get MSR
        w_msr = msr(riskfree_rate, er, cov)
        r_msr = core.portfolio_return(w_msr, er)
        vol_msr = core.portfolio_vol(w_msr, cov)
        # add CML
        cml_x = [0, vol_msr]
        cml_y = [riskfree_rate, r_msr]
        ax.plot(cml_x, cml_y, color='green', marker='o', linestyle='dashed', linewidth=2, markersize=10)
    if show_ew:
        n = er.shape[0]
        w_ew = np.repeat(1/n, n)
        r_ew = core.portfolio_return(w_ew, er)
        vol_ew = core.portfolio_vol(w_ew, cov)
        # add EW
        ax.plot([vol_ew], [r_ew], color='goldenrod', marker='o', markersize=10)
    if show_gmv:
        w_gmv = gmv(cov)
        r_gmv = core.portfolio_return(w_gmv, er)
        vol_gmv = core.portfolio_vol(w_gmv, cov)
        # add EW
        ax.plot([vol_gmv], [r_gmv], color='midnightblue', marker='o', markersize=10)
        
        return ax
    

#--- Buy and hold backtesting --- 

def weight_ew(r, cap_weights=None, max_cw_mult=None, microcap_threshold=None, **kwargs):
    """
    Returns the weights of the EW portfolio based on the asset returns "r" as a DataFrame
    If supplied a set of capweights and a capweight tether, it is applied and reweighted 
    """
    n = len(r.columns)
    ew = pd.Series(1/n, index=r.columns)
    if cap_weights is not None:
        cw = cap_weights.loc[r.index[0]] # starting cap weight
        ## exclude microcaps
        if microcap_threshold is not None and microcap_threshold > 0:
            microcap = cw < microcap_threshold
            ew[microcap] = 0
            ew = ew/ew.sum()
        #limit weight to a multiple of capweight
        if max_cw_mult is not None and max_cw_mult > 0:
            ew = np.minimum(ew, cw*max_cw_mult)
            ew = ew/ew.sum() #reweight
    return ew

def weight_cw(r, cap_weights, **kwargs):
    """
    Returns the weights of the CW portfolio based on the time series of capweights
    """
    w = cap_weights.loc[r.index[1]]
    return w/w.sum()

def backtest_ws(r, estimation_window=60, weighting=weight_ew, verbose=False, **kwargs):
    """
    Backtests a given weighting scheme, given some parameters:
    r : asset returns to use to build the portfolio
    estimation_window: the window to use to estimate parameters
    weighting: the weighting scheme to use, must be a function that takes "r", and a variable number of keyword-value arguments
    """
    n_periods = r.shape[0]
    # return windows
    windows = [(start, start+estimation_window) for start in range(n_periods-estimation_window)]
    weights = [weighting(r.iloc[win[0]:win[1]], **kwargs) for win in windows]
    # convert List of weights to DataFrame
    weights = pd.DataFrame(weights, index=r.iloc[estimation_window:].index, columns=r.columns)
    returns = (weights * r).sum(axis="columns",  min_count=1) #mincount is to generate NAs if all inputs are NAs
    return returns


def buy_and_hold(returns_df, weights, start_date, end_date, initial_wealth=1.0, return_all=False):
    """
    Backtest a buy-and-hold portfolio and optionally return performance metrics.

    Parameters:
        returns_df (pd.DataFrame): Monthly return series (T x N).
        weights (pd.Series or np.ndarray): Portfolio weights (aligned with columns).
        start_date, end_date (str or Timestamp): Backtest window.
        initial_wealth (float): Starting capital.
        return_all (bool): If True, return wealth path, CAGR, final weights.

    Returns:
        pd.Series or dict: Wealth path or dict with wealth, CAGR, final weights.
    """
    # 1. Slice period
    rets = returns_df.loc[start_date:end_date]

    # 2. Convert weights to Series, align order
    if isinstance(weights, np.ndarray):
        weights = pd.Series(weights, index=rets.columns)
    else:
        weights = weights.loc[rets.columns]

    if isinstance(rets.index, pd.DatetimeIndex) and not np.all(np.diff(rets.index.to_period("M").asi8) == 1):
        raise ValueError("CAGR requires consecutive monthly observations")
    if (rets.empty or not rets.columns.is_unique or not weights.index.equals(rets.columns)
            or not rets.index.is_monotonic_increasing or not rets.index.is_unique
            or not np.isfinite(rets.values).all() or (rets < -1).any().any()
            or not np.isfinite(weights).all() or (weights < 0).any()
            or abs(weights.sum() - 1) > 1e-8 or not np.isfinite(initial_wealth) or initial_wealth <= 0):
        raise ValueError("Expected chronological monthly returns and fully invested long-only weights")

    # Buy each sleeve once. Relative values drift as returns accumulate.
    asset_wealth = (1 + rets).cumprod() * weights * initial_wealth
    wealth = asset_wealth.sum(axis=1)
    if not return_all:
        return wealth

    # 5. CAGR
    n_years = len(rets) / 12
    cagr = (wealth.iloc[-1] / initial_wealth) ** (1 / n_years) - 1

    # 6. Final asset weights
    if wealth.iloc[-1] <= 0:
        raise ValueError("No remaining wealth to allocate")
    final_weights = asset_wealth.iloc[-1] / wealth.iloc[-1]

    return {
        "Wealth Path": wealth,
        "Final Wealth": wealth.iloc[-1],
        "CAGR": cagr,
        "Final Weights": final_weights
    }




# --- Helpers ---
def calibrate_params(
    rets_df, 
    start_date=None, 
    end_date=None, 
    use_arithmetic_mean=True, 
    annualize=True, 
    periods_per_year=12
):
    """
    Calculates expected returns and covariance over a given period.
    
    Parameters:
    - rets_df: DataFrame of returns (monthly, columns=assets)
    - start_date, end_date: calibration window (optional)
    - use_arithmetic_mean: if True, use arithmetic mean; else use CAGR (geometric mean)
    - annualize: if True, annualize returns and cov; else keep at data frequency
    - periods_per_year: 12 for monthly, 1 for annual, 252 for daily, etc.
    
    Returns:
    - df_rets: sliced and cleaned returns DataFrame
    - rets: expected returns vector (Series)
    - cov: covariance matrix (DataFrame)
    """
    df_rets = rets_df[start_date:end_date]
    n_before = len(df_rets)
    df_rets = df_rets.dropna()
    n_after = len(df_rets)
    if n_after < n_before:
        print(f"Warning: Dropped {n_before - n_after} rows with NaNs in calibration window.")
    if df_rets.empty:
        raise ValueError("No data available for the specified period after dropping NaNs.")

    if use_arithmetic_mean:
        rets = df_rets.mean()
        if annualize:
            rets = rets * periods_per_year
    else:
        # Use geometric mean (CAGR) - apply to each asset column
        rets = df_rets.apply(lambda col: stats.calculate_cagr(col, periods_per_year=periods_per_year))
        if not annualize:
            # Convert annualized CAGR to period (e.g., monthly) CAGR
            rets = (1 + rets) ** (1 / periods_per_year) - 1

    cov = df_rets.cov()
    if annualize:
        cov = cov * periods_per_year

    return df_rets, rets, cov



def calculate_inputs(rets_df, time_periods):
    """ 
    Calculates the mean-variance inputs (expected return vector and covariance matrix) 
    over rolling time windows defined in `time_periods`.
    """
    records = []

    for _, row in time_periods.iterrows():
        start = row['Start Date']
        end = row['End Date']

        _, rets, cov = calibrate_params(rets_df, start, end)
        record = {
            'Start Date': start,
            'End Date': end,
            'Expected Returns': rets,     # Series
            'Covariance Matrix': cov      # DataFrame
        }
        records.append(record)

    return pd.DataFrame(records)


def extract_expected_returns_df(inputs_df):
    """
    Extracts and organizes expected returns from the output of `calculate_inputs()` 
    into a DataFrame: one row per period, one column per asset.
    """
    rows = []
    index = []

    for _, row in inputs_df.iterrows():
        rets = row['Expected Returns']
        period_label = f"{row['Start Date']} to {row['End Date']}"
        rows.append(rets)
        index.append(period_label)

    rets_df = pd.DataFrame(rows, index=index)
    rets_df.index.name = "Period"
    return rets_df



def run_scenarios(rets_df, scenario_config, initial_wealth=1.0):
    """
    Runs multiple backtest scenarios given a list of (label, weights, start_date, end_date) tuples.

    Returns:
        results_df: performance summary
        wealth_dict: {label: pd.Series of wealth path}
    """
    summary_records = []
    wealth_paths = {}

    for label, weights, start, end in scenario_config:
        result = buy_and_hold(rets_df, weights, start, end, initial_wealth=initial_wealth, return_all=True)

        summary_records.append({
            "Scenario": label,
            "Start": start,
            "End": end,
            "CAGR": result["CAGR"],
            "Final Wealth": result["Wealth Path"].iloc[-1]
        })
        wealth_paths[label] = result["Wealth Path"]

    return pd.DataFrame(summary_records), wealth_paths